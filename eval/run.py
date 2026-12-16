"""Run baselines and the system on evaluation authors, then score with held-out judges (M0/M1).

Conditions:
  human    the real held-out text (upper bound; costs nothing)
  draft    an "AI draft" written from the held-out text's content summary (baseline 1)
  fewshot  5 random examples of the author + the draft -> rewrite (Wang et al. setup, baseline 3)
  system   the voice pipeline rewriting the draft (system_para / system_doc / system_both pin a mode;
           a "+tag" suffix labels a variant, e.g. system_doc+pro run with VOICE_MODEL_GENERATE=deepseek-v4-pro)

    uv run python -m eval.run --dataset ccat50 --n-authors 5 --per-author 1 --conditions human,draft,fewshot,system

Outputs are cached in eval/results/runs/<dataset>.jsonl, so reruns only do missing work.
API cost scales with authors x texts; start small.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from eval.datasets import Author, load_wang, split_dev_test

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
PERSONS = ROOT / "data" / "persons"
GENRE = {"ccat50": "article", "blog": "blog", "enron": "other", "reddit": "other"}

DRAFT_SYSTEM = "You are a helpful writing assistant."
DRAFT_PROMPT = """Write a {kind} of about {n} words that covers this content. Write it as a finished \
piece, in paragraphs, with no title or preamble.

Content:
{summary}"""

FEWSHOT_SYSTEM = "You imitate the writing style of specific authors."
FEWSHOT_PROMPT = """Here are writing samples by one author:

{samples}

Rewrite the text below so it reads as if this author wrote it. Keep all of its content. Output only \
the rewritten text.

<text>
{draft}
</text>"""


DETAILS: list[dict] = []  # per-candidate diagnostics of system runs, for reranker tuning


def _paras(text: str) -> str:
    """Wang et al. texts use single newlines between paragraphs."""
    return "\n\n".join(p.strip() for p in text.split("\n") if p.strip())


def _cap(a: Author, max_words: int) -> Author:
    kept, total = [], 0
    for t in a.profile_texts:
        if total >= max_words:
            break
        kept.append(t)
        total += len(t.split())
    c = Author(a.id, a.dataset, kept, a.heldout, a.reserve)
    c.cap = max_words  # names the person store apart from the uncapped one
    return c


_PERSON_LOCKS: dict[str, threading.Lock] = {}
_PERSON_LOCKS_GUARD = threading.Lock()


def make_person(author: Author) -> str:
    """Build (once) a person store from the author's profile texts. Safe across worker threads."""
    key = f"{author.dataset}_{author.id}_{getattr(author, 'cap', None)}"
    with _PERSON_LOCKS_GUARD:
        lock = _PERSON_LOCKS.setdefault(key, threading.Lock())
    with lock:
        return _make_person(author)


def _make_person(author: Author) -> str:
    from voice.ingest.clean import mark_spans
    from voice.ingest.loaders import load_text
    from voice.ingest.segment import chunk_document
    from voice.profile.build import build_profile
    from voice.retrieve.index import build_index
    from voice.store import PersonStore

    from voice.collage.bank import build_bank

    person = f"{author.dataset}_{author.id}" + (f"_w{author.cap}" if getattr(author, "cap", None) else "")
    store = PersonStore(person)
    if store.profile_path.exists() and store.emb_path("style").exists():
        if not store.emb_path("bank_text").exists():  # stores built before collage mode
            build_bank(person, store.load_documents())
        return person
    docs = []
    for i, t in enumerate(author.profile_texts):
        d = load_text(_paras(t), doc_id=f"{i:04d}", fmt="txt")
        blocks = [b.model_copy(update={"kind": "paragraph"}) if b.kind == "heading" else b for b in d.blocks]
        d = d.model_copy(update={"blocks": blocks, "genre": GENRE.get(author.dataset, "other")})
        docs.append(mark_spans(d))
    store.save_documents(docs)
    store.save_profile(build_profile(person, docs))
    store.save_chunks([c for d in docs for c in chunk_document(d)])
    build_index(person)
    build_bank(person, docs)
    return person


def generate(cond: str, author: Author, idx: int, llm, cache: dict) -> str:
    h = author.heldout[idx]
    key_draft = (author.dataset, author.id, idx, "draft")
    if cond == "human":
        return h.text
    if cond == "draft":
        n = len(h.text.split())
        kind = "news article" if author.dataset == "ccat50" else "blog post"
        return llm.text(DRAFT_SYSTEM, DRAFT_PROMPT.format(kind=kind, n=n, summary=h.summary), step="generate")
    draft = cache.get(key_draft) or generate("draft", author, idx, llm, cache)
    cache[key_draft] = draft
    if cond.split("+", 1)[0] == "fewshot":
        rng = random.Random(f"{author.id}/{idx}")  # stable across processes (str hash is salted)
        samples = rng.sample(author.profile_texts, min(5, len(author.profile_texts)))
        block = "\n\n".join(f"<sample>\n{t}\n</sample>" for t in samples)
        return llm.text(FEWSHOT_SYSTEM, FEWSHOT_PROMPT.format(samples=block, draft=draft), step="generate")
    if cond.startswith("system"):
        from voice.generate.compose import rewrite_document
        from voice.ingest.loaders import load_text

        person = make_person(author)
        doc = load_text(_paras(draft), doc_id="draft", fmt="txt")
        blocks = [b.model_copy(update={"kind": "paragraph"}) if b.kind == "heading" else b for b in doc.blocks]
        # "system" = settings default (collage since 2026-12-15; the original M1 runs were para mode); system_<mode> pins a mode.
        # A "+tag" suffix only labels the run (e.g. system_doc+pro run with VOICE_MODEL_GENERATE set).
        base = cond.split("+", 1)[0]
        mode = base.split("_", 1)[1] if "_" in base else None
        res = rewrite_document(person, doc.model_copy(update={"blocks": blocks}), llm=llm, mode=mode)
        DETAILS.append({"dataset": author.dataset, "author": author.id, "idx": idx, "condition": cond,
                        "units": [{"unit": u.unit, "candidates": u.candidates, "style": u.style,
                                   "meaning": u.meaning, "scores": u.scores, "chosen_idx": u.chosen_idx,
                                   "passed": u.passed} for u in res.paragraphs]})
        return res.text
    raise ValueError(cond)


class Coherence(BaseModel):
    score: int = Field(description="1 = disjointed or contradictory, 3 = readable with rough joins, "
                                   "5 = reads as one coherent, natural piece.")


COHERENCE_SYSTEM = ("You judge how coherent a text reads: do the sentences follow from each other, are "
                    "there abrupt jumps, non sequiturs or contradictions? Ignore style and topic.")


def score(items: list[dict], authors: dict[str, Author], thresholds: dict, llm=None) -> list[dict]:
    from eval.judges import luar_embed
    from voice.collage.bank import ReuseIndex
    from voice.score.meaning import nli_scores

    refs = [[h.text for i, h in enumerate(authors[it["author"]].heldout) if i != it["idx"]][:8] for it in items]
    R = luar_embed(refs)
    Q = luar_embed([[it["text"]] for it in items])
    for it, r, q in zip(items, R, Q):
        it["luar"] = float(q @ r)
        it["luar_pass"] = it["luar"] >= thresholds["luar"]["threshold"]
    for it in items:
        if it["condition"] != "draft" and it["condition"] != "human" and it.get("draft"):
            f, b = nli_scores(it["draft"], [it["text"]])[0]
            it["nli"] = min(f, b)
    # How much of each text is the author's own profile writing (4-gram runs).
    reuse_idx = {aid: ReuseIndex(a.profile_texts) for aid, a in authors.items()}
    for it in items:
        it["reuse"] = reuse_idx[it["author"]].reuse_rate(it["text"])
    if llm is not None:
        def rate(it):
            try:
                it["coherence"] = llm.structured(COHERENCE_SYSTEM, f"<text>\n{it['text']}\n</text>", Coherence).score
            except Exception as e:
                print(f"!! coherence: {e}", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(rate, items))
    return items


def summarize(items: list[dict]) -> dict:
    out = {}
    for cond in sorted({i["condition"] for i in items}):
        xs = [i for i in items if i["condition"] == cond]
        out[cond] = {
            "n": len(xs),
            "luar_pass_rate": float(np.mean([i["luar_pass"] for i in xs])),
            "luar_mean": float(np.mean([i["luar"] for i in xs])),
        }
        out[cond]["reuse_mean"] = float(np.mean([i.get("reuse", 0.0) for i in xs]))
        co = [i["coherence"] for i in xs if "coherence" in i]
        if co:
            out[cond]["coherence_mean"] = float(np.mean(co))
        nl = [i["nli"] for i in xs if "nli" in i]
        if nl:
            out[cond]["nli_mean"] = float(np.mean(nl))
            out[cond]["meaning_pass_rate"] = float(np.mean([v >= 0.5 for v in nl]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ccat50")
    ap.add_argument("--n-authors", type=int, default=5)
    ap.add_argument("--per-author", type=int, default=1)
    ap.add_argument("--conditions", default="human,draft,fewshot,system")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--workers", type=int, default=4, help="items processed in parallel (API-bound)")
    ap.add_argument("--profile-words", type=int, default=0,
                    help="cap each author's profile at about this many words (results kept apart as cond@wN)")
    ap.add_argument("--coherence", action="store_true", help="also rate each output's coherence (1-5) with the LLM")
    args = ap.parse_args()

    os.environ["VOICE_HOME"] = str(PERSONS)
    from voice.config import get_settings

    get_settings.cache_clear()
    conds = args.conditions.split(",")
    cal_path = RESULTS / f"calibration_{args.dataset}.json"
    if not cal_path.exists():
        raise SystemExit(f"Run `python -m eval.calibrate --dataset {args.dataset}` first.")
    thresholds = json.loads(cal_path.read_text())

    all_authors = load_wang(args.dataset, n_authors=None)
    dev, test = split_dev_test(all_authors)
    pool = {"dev": dev, "test": test, "all": all_authors}[args.split][: args.n_authors]
    if args.profile_words:
        pool = [_cap(a, args.profile_words) for a in pool]
    authors = {a.id: a for a in pool}
    tag = f"@w{args.profile_words}" if args.profile_words else ""

    def ckey(cond: str) -> str:  # drafts and human texts do not depend on the profile
        return cond if cond in ("draft", "human") else cond + tag

    runs = RESULTS / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cache_path = runs / f"{args.dataset}.jsonl"
    cache: dict = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            cache[(r["dataset"], r["author"], r["idx"], r["condition"])] = r["text"]

    llm = None
    if any(c != "human" for c in conds):
        from voice.generate.llm import get_llm

        llm = get_llm()
    work = [(a, idx) for a in pool for idx in range(min(args.per_author, len(a.heldout)))]
    lock = threading.Lock()

    def run_item(item, f):
        a, idx = item
        for cond in conds:  # sequential per item: fewshot/system need the draft first
            key = (a.dataset, a.id, idx, ckey(cond))
            with lock:
                have = key in cache
            if have:
                continue
            try:
                text = generate(cond, a, idx, llm, cache)
            except Exception as e:  # one bad item must not sink a long run
                print(f"!! {key}: {type(e).__name__}: {e}", flush=True)
                continue
            with lock:
                cache[key] = text
                f.write(json.dumps({"dataset": a.dataset, "author": a.id, "idx": idx,
                                    "condition": ckey(cond), "text": text}) + "\n")
                f.flush()
                while DETAILS:
                    with (runs / f"{args.dataset}_details.jsonl").open("a") as fd:
                        fd.write(json.dumps(DETAILS.pop()) + "\n")
                done = sum(1 for k in cache if k[0] == a.dataset)
            print(f"done {cond} {a.id}/{idx} ({done} cached)", flush=True)

    with cache_path.open("a") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(lambda it: run_item(it, f), work))
    items = [{"author": a.id, "idx": idx, "condition": ckey(cond), "text": cache[(a.dataset, a.id, idx, ckey(cond))],
              "draft": cache.get((a.dataset, a.id, idx, "draft"))}
             for a, idx in work for cond in conds if (a.dataset, a.id, idx, ckey(cond)) in cache]
    items = score(items, authors, thresholds, llm if args.coherence else None)
    summary = summarize(items)
    if llm is not None:
        summary["api"] = {"calls": llm.usage.calls, "cost_usd_est": round(llm.usage.cost(), 3)}
    out = RESULTS / f"run_{args.dataset}_{args.split}_{args.n_authors}x{args.per_author}{tag}.json"
    out.write_text(json.dumps({"summary": summary, "items": items}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
