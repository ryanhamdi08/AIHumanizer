"""Simulated trainer evaluation (PLAN.md §5, milestone M2b).

Question: do targeted trainer answers improve rewrites more than the same amount of ordinary extra
writing? For each evaluation author, the profile is capped at a small corpus (default 3k words), and
three person stores are built:

  base      the capped profile only
  targeted  + ~20 simulated trainer answers. The trainer's own gap finder and prompt planner choose
            the slots; each slot is "answered" with the author's real writing from a reserve pool
            (kept apart from the held-out texts): a sentence that shows the missing purpose, the
            opening or closing sentences of a reserve post, or a free paragraph. Rephrase slots also
            get a neutral version written by the LLM, giving a neutral -> personal pair.
  random    + random reserve sentences of the same total word count (no targeting, no pairs)

Every condition rewrites the same AI drafts, which are scored with LUAR against the author's
held-out texts. M2b passes if targeted beats base by >= 5 points of LUAR pass rate and targeted >= random.

Real elicited writing is less natural than these real sentences, so this is an optimistic test of
the targeting, not of the user's answers.

    uv run python -m eval.simulate_trainer --dataset blog --n-authors 10 --per-author 2 --mode doc
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from eval.datasets import Author, load_wang, split_dev_test
from eval.run import GENRE, PERSONS, RESULTS, _paras
from eval.run import generate as generate_baseline

CONDITIONS = ("base", "targeted", "random")

NEUTRAL_SYSTEM = """Rewrite the text plainly: same content, flat neutral wording, no personality, no \
slang, no rhetorical devices. Output only the rewritten text."""


def _docs_from_texts(texts: list[str], genre: str):
    from voice.ingest.clean import mark_spans
    from voice.ingest.loaders import load_text

    docs = []
    for i, t in enumerate(texts):
        d = load_text(_paras(t), doc_id=f"{i:04d}", fmt="txt")
        blocks = [b.model_copy(update={"kind": "paragraph"}) if b.kind == "heading" else b for b in d.blocks]
        docs.append(mark_spans(d.model_copy(update={"blocks": blocks, "genre": genre})))
    return docs


def _elicited(i: int, text: str, role: str):
    from voice.ingest.clean import find_spans
    from voice.schema import Block, Document

    blocks = [Block(kind="paragraph", text=p.strip(), role=role, spans=find_spans(p.strip()))
              for p in text.split("\n\n") if p.strip()]
    return Document(id=f"elicited-sim-{i:02d}", title="simulated trainer answer", genre="essay",
                    source="elicited", timestamp=datetime(2026, 1, 1), blocks=blocks)


class ReservePool:
    """The author's reserve texts, as sentences, handed out without reuse."""

    def __init__(self, texts: list[str], seed: int):
        from voice.trainer.purposes import sentences

        self.rng = random.Random(seed)
        self.posts = [[s for s in sentences(p)] for t in texts for p in _paras(t).split("\n\n")]
        self.posts = [p for p in self.posts if p]
        self.texts = [_paras(t) for t in texts]
        self.used: set[str] = set()

    def _take(self, s: str) -> str:
        self.used.add(s)
        return s

    def purpose(self, name: str, n_sent: int = 2) -> str | None:
        from voice.trainer.purposes import purposes_in

        hits = [(pi, si) for pi, p in enumerate(self.posts) for si, s in enumerate(p)
                if s not in self.used and name in purposes_in(s)]
        if not hits:
            return None
        pi, si = self.rng.choice(hits)
        return " ".join(self._take(s) for s in self.posts[pi][si : si + n_sent])

    def opening(self) -> str | None:
        free = [t for t in self.texts if t.split("\n\n")[0] not in self.used]
        if not free:
            return None
        t = self.rng.choice(free)
        first = t.split("\n\n")[0]
        self.used.add(first)
        from voice.trainer.purposes import sentences

        return " ".join(sentences(first)[:2])

    def closing(self) -> str | None:
        from voice.trainer.purposes import sentences

        free = [t for t in self.texts if t.split("\n\n")[-1] not in self.used and len(t.split("\n\n")) > 1]
        if not free:
            return None
        last = self.rng.choice(free).split("\n\n")[-1]
        self.used.add(last)
        return " ".join(sentences(last)[-2:])

    def any_sentences(self, n_sent: int = 2) -> str | None:
        free = [(pi, si) for pi, p in enumerate(self.posts) for si, s in enumerate(p) if s not in self.used]
        if not free:
            return None
        pi, si = self.rng.choice(free)
        return " ".join(self._take(s) for s in self.posts[pi][si : si + n_sent])

    def paragraph(self, max_words: int = 150) -> str | None:
        free = [p for p in self.posts if not any(s in self.used for s in p)]
        if not free:
            return None
        p = self.rng.choice(free)
        out, n = [], 0
        for s in p:
            if out and n + len(s.split()) > max_words:
                break
            out.append(self._take(s))
            n += len(s.split())
        return " ".join(out)


def simulate_answers(author: Author, base_docs, profile, llm, n_prompts: int, seed: int):
    """Returns (elicited documents, parallel pairs, words) for the targeted condition."""
    from voice.schema import ParallelPair
    from voice.trainer.gaps import find_gaps
    from voice.trainer.prompts import _role, plan_slots

    pool = ReservePool(author.reserve, seed)
    slots = plan_slots(find_gaps(base_docs, profile), n_prompts, seed=seed)
    docs, pairs, words = [], [], 0
    for i, (kind, target) in enumerate(slots):
        if kind == "pick":  # no preference signal to simulate; ask a rephrase instead
            kind = "rephrase"
        if kind == "structure":
            ans = pool.opening() if target == "intro" else pool.closing()
        elif kind == "free":
            ans = pool.paragraph()
        elif kind in ("purpose", "bridge"):
            ans = pool.purpose(target)
        else:  # rephrase
            ans = pool.purpose(target, n_sent=1) or pool.any_sentences(1)
        ans = ans or pool.any_sentences()
        if not ans:
            break
        if kind == "rephrase" and llm is not None:
            neutral = llm.text(NEUTRAL_SYSTEM, ans, step="neutralize").strip()
            pairs.append(ParallelPair(neutral=neutral, personal=ans, purpose=target, prompt_type="rephrase"))
        docs.append(_elicited(i, ans, _role(kind, target)))
        words += len(ans.split())
    return docs, pairs, words


def random_answers(author: Author, words: int, seed: int):
    pool = ReservePool(author.reserve, seed + 1000)
    docs, total, i = [], 0, 0
    while total < words:
        ans = pool.any_sentences(2)
        if not ans:
            break
        docs.append(_elicited(i, ans, "body"))
        total += len(ans.split())
        i += 1
    return docs


def build_person(name: str, docs, pairs) -> str:
    from voice.ingest.segment import chunk_document
    from voice.profile.build import build_profile
    from voice.retrieve.index import build_index
    from voice.store import PersonStore

    store = PersonStore(name)
    store.save_documents(docs)
    store.save_profile(build_profile(name, docs))
    chunks = [c for d in docs for c in chunk_document(d) if d.source == "imported" or c.n_words >= 40]
    store.save_chunks(chunks)
    if store.pairs_path.exists():
        store.pairs_path.unlink()
    for p in pairs:
        store.add_pair(p)
    build_index(name)
    return name


def prepare_author(author: Author, llm, n_prompts: int, seed: int, info_path: Path) -> dict:
    """Build the three person stores for one author (once; cached by name)."""
    from voice.profile.build import build_profile
    from voice.store import PersonStore

    names = {c: f"sim_{author.dataset}_{author.id}_{c}" for c in CONDITIONS}
    info_file = info_path / f"{author.dataset}_{author.id}.json"
    if info_file.exists() and all(PersonStore(n).emb_path("style").exists() for n in names.values()):
        return json.loads(info_file.read_text())
    genre = GENRE.get(author.dataset, "other")
    base_docs = _docs_from_texts(author.profile_texts, genre)
    base_profile = build_profile(names["base"], base_docs)
    elicited, pairs, words = simulate_answers(author, base_docs, base_profile, llm, n_prompts, seed)
    rand = random_answers(author, words, seed)
    build_person(names["base"], base_docs, [])
    build_person(names["targeted"], base_docs + elicited, pairs)
    build_person(names["random"], base_docs + rand, [])
    info = {"names": names, "profile_words": author.profile_words, "elicited_words": words,
            "n_elicited": len(elicited), "n_pairs": len(pairs),
            "random_words": sum(d.n_words for d in rand)}
    info_file.write_text(json.dumps(info))
    return info


def cap_profile(a: Author, max_words: int) -> Author:
    kept, total = [], 0
    for t in a.profile_texts:
        if total >= max_words:
            break
        kept.append(t)
        total += len(t.split())
    return Author(a.id, a.dataset, kept, a.heldout, a.reserve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="blog")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--n-authors", type=int, default=10)
    ap.add_argument("--per-author", type=int, default=2)
    ap.add_argument("--profile-words", type=int, default=3000)
    ap.add_argument("--prompts", type=int, default=20)
    ap.add_argument("--mode", default="para")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="label for a rerun; kept apart in the cache and output name")
    args = ap.parse_args()

    os.environ["VOICE_HOME"] = str(PERSONS)
    from voice.config import get_settings

    get_settings.cache_clear()
    from voice.generate.compose import rewrite_document
    from voice.generate.llm import get_llm
    from voice.ingest.loaders import load_text

    thresholds = json.loads((RESULTS / f"calibration_{args.dataset}.json").read_text())
    # Split first (same split as eval.run), then cap each author's profile.
    dev, test = split_dev_test(load_wang(args.dataset, n_authors=None))
    pool = [cap_profile(a, args.profile_words) for a in (dev if args.split == "dev" else test)[: args.n_authors]]

    # Drafts are shared with eval.run (read its cache; write new drafts to our own cache).
    runs = RESULTS / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    for p in (runs / f"{args.dataset}.jsonl", runs / f"sim_{args.dataset}.jsonl"):
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                cache[(r["dataset"], r["author"], r["idx"], r["condition"])] = r["text"]
    info_path = RESULTS / "sim_info"
    info_path.mkdir(exist_ok=True)

    llm = get_llm()
    lock = threading.Lock()
    results: dict[str, list[dict]] = {}

    with (runs / f"sim_{args.dataset}.jsonl").open("a") as f:
        def put(key, text):
            with lock:
                cache[key] = text
                f.write(json.dumps({"dataset": key[0], "author": key[1], "idx": key[2], "condition": key[3],
                                    "text": text}) + "\n")
                f.flush()

        def run_author(a: Author):
            try:
                info = prepare_author(a, llm, args.prompts, seed=int(a.id) % 65536 if a.id.isdigit() else 0,
                                      info_path=info_path)
                out = []
                for idx in range(min(args.per_author, len(a.heldout))):
                    dkey = (a.dataset, a.id, idx, "draft")
                    if dkey not in cache:
                        put(dkey, generate_baseline("draft", a, idx, llm, cache))
                    draft = cache[dkey]
                    for cond in CONDITIONS:
                        key = (a.dataset, a.id, idx, f"sim{args.profile_words}_{args.mode}_{cond}" + (f"+{args.tag}" if args.tag else ""))
                        if key not in cache:
                            doc = load_text(_paras(draft), doc_id="draft", fmt="txt")
                            blocks = [b.model_copy(update={"kind": "paragraph"}) if b.kind == "heading" else b
                                      for b in doc.blocks]
                            res = rewrite_document(info["names"][cond], doc.model_copy(update={"blocks": blocks}),
                                                   llm=llm, mode=args.mode)
                            put(key, res.text)
                        out.append({"author": a.id, "idx": idx, "condition": cond, "text": cache[key],
                                    "draft": draft, **{k: v for k, v in info.items() if k != "names"}})
                print(f"done author {a.id}", flush=True)
                results[a.id] = out
            except Exception as e:
                print(f"!! author {a.id}: {type(e).__name__}: {e}", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run_author, pool))
    items = [it for a in pool for it in results.get(a.id, [])]

    from eval.judges import luar_embed

    refs = [[h.text for i, h in enumerate(next(a for a in pool if a.id == it["author"]).heldout)
             if i != it["idx"]][:8] for it in items]
    R, Q = luar_embed(refs), luar_embed([[it["text"]] for it in items])
    for it, r, q in zip(items, R, Q):
        it["luar"] = float(q @ r)
        it["luar_pass"] = it["luar"] >= thresholds["luar"]["threshold"]

    summary = {}
    for cond in CONDITIONS:
        xs = [i for i in items if i["condition"] == cond]
        summary[cond] = {"n": len(xs), "luar_pass_rate": float(np.mean([i["luar_pass"] for i in xs])),
                         "luar_mean": float(np.mean([i["luar"] for i in xs]))}
    by = {(i["author"], i["idx"], i["condition"]): i["luar"] for i in items}
    keys = {(i["author"], i["idx"]) for i in items}
    for other in ("base", "random"):
        d = [by[k + ("targeted",)] - by[k + (other,)] for k in keys]
        summary[f"targeted_minus_{other}"] = {"mean": float(np.mean(d)), "wins": int(sum(x > 0 for x in d)),
                                              "n": len(d)}
    summary["elicited_words_mean"] = float(np.mean([i["elicited_words"] for i in items]))
    summary["api_cost_usd_est"] = round(llm.usage.cost(), 3)
    out = RESULTS / f"sim_trainer_{args.dataset}_{args.split}_{args.n_authors}x{args.per_author}_{args.mode}{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps({"args": vars(args), "summary": summary, "items": items}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
