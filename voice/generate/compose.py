"""Orchestrate a rewrite (§4): neutralize → generate N candidates → meaning gate (with one repair)
→ style rerank → assemble with untouched non-paragraph blocks.

Modes (VOICE_MODE or --mode):
  para  one paragraph at a time, exemplar paragraphs in the prompt (the M1 design)
  doc   one section (run of paragraphs between headings) at a time, whole sample documents in the
        prompt; the model may re-paragraph like the person would
  both  doc candidates plus the para result as one more candidate; the gate and reranker choose"""

from __future__ import annotations

import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from voice.config import get_settings
from voice.generate.llm import LLM, cached_system, get_llm
from voice.generate.neutralize import DocumentPlan, PlanParagraph, neutralize
from voice.generate.prompts import (
    REPAIR,
    LITE_SYSTEM,
    document_exemplar_block,
    lite_section_request,
    exemplar_block,
    paragraph_request,
    repair_request,
    section_request,
    stable_system,
)
from voice.models import embed_semantic, embed_style
from voice.profile.build import render_profile_sheet
from voice.retrieve.index import style_centroid
from voice.retrieve.select import Retriever
from voice.schema import Document
from voice.score import meaning
from voice.score.style import StyleScorer, combine
from voice.store import PersonStore


@dataclass
class ParagraphResult:
    index: int
    original: str
    chosen: str
    candidates: list[str]
    style: list[dict]
    meaning: list[list[str]]  # failure reasons per candidate (empty = passed)
    scores: list[float]
    chosen_idx: int
    passed: bool
    repaired: bool = False
    unit: str = "paragraph"
    reuse: float | None = None  # collage mode: share of the text that is the person's own words
    provenance: list[dict] = field(default_factory=list)  # collage mode: source of each sentence


@dataclass
class RewriteResult:
    text: str
    paragraphs: list[ParagraphResult] = field(default_factory=list)
    plan: DocumentPlan | None = None
    usage: dict = field(default_factory=dict)
    mode: str = "para"

    def sources_markdown(self) -> str:
        """Collage mode: every sentence with where it came from."""
        rows = [r for p in self.paragraphs for r in p.provenance]
        if not rows:
            return "No sentence sources (sources are recorded in collage mode only).\n"
        own = sum(r["kind"] != "new" for r in rows)
        lines = [f"# Sources\n\n{own}/{len(rows)} sentences built from your own writing.\n"]
        for p in self.paragraphs:
            last = None
            for r in p.provenance:
                if last is not None and r["para"] != last:
                    lines.append("")
                last = r["para"]
                if r["kind"] == "new":
                    lines.append(f"- {r['text']}  \n  *[new]*")
                else:
                    lines.append(f"- {r['text']}  \n  *[{r['kind']}, {r['overlap']:.0%} same words; from "
                                 f"\"{r['doc_title']}\", paragraph {r['doc_para']}: \"{r['source_text']}\"]*")
            lines.append("")
        return "\n".join(lines)

    def report(self) -> str:
        lines = []
        for p in self.paragraphs:
            status = "ok" if p.passed else "MEANING CHECK FAILED (kept best-scoring candidate; review)"
            lines.append(f"[{p.unit} {p.index}] {status}{' (repaired)' if p.repaired else ''}; "
                         f"chose candidate {p.chosen_idx + 1}/{len(p.candidates)}")
            s = p.style[p.chosen_idx]
            lines.append(f"     style cos {s['style_cos']:.3f} | fw JSD {s['fw_jsd']:.3f} | "
                         f"punct gap {s['punct_gap']:.2f} | copy span {s['copy_span']}")
            if p.reuse is not None:
                n_src = {k: sum(r["kind"] == k for r in p.provenance) for k in ("verbatim", "adapted", "new")}
                lines.append(f"     own words {p.reuse:.0%} | sentences: {n_src['verbatim']} verbatim, "
                             f"{n_src['adapted']} adapted, {n_src['new']} new")
            for reason in p.meaning[p.chosen_idx]:
                lines.append(f"     ! {reason}")
        u = self.usage
        if u:
            lines.append(f"API: {u['calls']} calls, {u['input_tokens']:,} in / {u['output_tokens']:,} out tokens, "
                         f"{u['cache_read_tokens']:,} cache-read; ~${u['cost']:.3f}; {u['seconds']:.0f}s in API calls")
        return "\n".join(lines)


def _sections(doc: Document) -> list[list[int]]:
    """Runs of consecutive paragraph blocks, as indices into doc.paragraphs. Headings, lists, quotes
    and other blocks split runs and stay untouched."""
    runs: list[list[int]] = []
    pi, open_run = 0, False
    for b in doc.blocks:
        if b.kind == "paragraph":
            if not open_run:
                runs.append([])
                open_run = True
            runs[-1].append(pi)
            pi += 1
        else:
            open_run = False
    return runs


def _split_long(runs: list[list[int]], words: list[int], max_words: int) -> list[list[int]]:
    """Split runs longer than max_words into consecutive pieces of roughly equal size."""
    out = []
    for run in runs:
        total = sum(words[i] for i in run)
        if total <= max_words or len(run) == 1:
            out.append(run)
            continue
        k = -(-total // max_words)  # number of pieces
        target = total / k
        piece, acc = [], 0
        for i in run:
            if piece and acc + words[i] / 2 > target:
                out.append(piece)
                piece, acc = [], 0
            piece.append(i)
            acc += words[i]
        if piece:
            out.append(piece)
    return out


def _merged_plan(pps: list[PlanParagraph]) -> PlanParagraph:
    claims, seen = [], set()
    for pp in pps:
        for c in pp.claims:
            cid = c.id if c.id not in seen else f"{c.id}_{pp.index}"
            seen.add(cid)
            claims.append(c.model_copy(update={"id": cid}))
    keep = list(dict.fromkeys(k for pp in pps for k in pp.must_keep))
    return PlanParagraph(index=pps[0].index, role="body", claims=claims,
                         neutral_text="\n\n".join(pp.neutral_text for pp in pps), must_keep=keep)


def _style_emb_long(texts: list[str]) -> np.ndarray:
    """Style embedding of multi-paragraph text: mean of paragraph embeddings (the model truncates)."""
    pieces, owner = [], []
    for i, t in enumerate(texts):
        ps = [p for p in t.split("\n\n") if p.strip()] or [t]
        pieces += ps
        owner += [i] * len(ps)
    e = embed_style(pieces)
    owner_a = np.array(owner)
    out = np.stack([e[owner_a == i].mean(axis=0) for i in range(len(texts))])
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def _clean_output(text: str) -> str:
    """Drop wrappers models sometimes add despite instructions."""
    t = text.strip()
    t = re.sub(r"^```\w*\n|\n```$", "", t).strip()
    t = re.sub(r"^<[a-z_]+>\s*|\s*</[a-z_]+>$", "", t).strip()
    return t


def rewrite_document(person: str, doc: Document, n_candidates: int | None = None,
                     llm: LLM | None = None, mode: str | None = None) -> RewriteResult:
    s = get_settings()
    n = n_candidates or s.n_candidates
    mode = mode or s.mode
    if mode not in ("para", "doc", "both", "collage"):
        raise ValueError(f"mode must be para, doc, both or collage, not {mode!r}")
    store = PersonStore(person)
    if mode == "collage" and not store.emb_path("bank_text").exists():
        print(f"No sentence bank for '{person}' yet (run `voice index {person}`); using doc mode instead.")
        mode = "doc"
    profile = store.load_profile()
    retriever = Retriever.load(store)
    centroid = style_centroid(store)
    scorer = StyleScorer(profile, store.load_chunks(), centroid, s.max_copy_span)
    pairs = store.load_pairs()
    llm = llm or get_llm()

    plan = neutralize(llm, doc)
    paras = doc.paragraphs
    sheet = render_profile_sheet(profile)
    doc_sem = embed_semantic([" ".join(p.text for p in paras)])[0]

    # Exemplar sets are fixed for the whole document so the system prompt prefix is identical across
    # calls and gets prompt-cached. Each variant sees a different sample of the person's rewrite pairs.
    def variant_pairs(v: int) -> list:
        return random.Random(v).sample(pairs, min(5, len(pairs))) if pairs else []

    para_stable = stable_system(sheet, "paragraph")
    para_sets: dict[tuple[int, str], str] = {}
    doc_stable = stable_system(sheet, "text")
    doc_sets: dict[int, str] = {}
    if mode in ("para", "both"):
        for v in range(n):
            for role in ("intro", "body", "conclusion"):
                ex = retriever.select(role, query_semantic=doc_sem, k=s.n_exemplars, seed=v)
                para_sets[(v, role)] = exemplar_block(ex, variant_pairs(v))
    if mode in ("doc", "both", "collage"):  # collage: for sections where too few own sentences fit
        for v in range(n):
            docs = retriever.select_documents(query_semantic=doc_sem, k=s.n_exemplar_docs, seed=v,
                                              policy=s.exemplar_select,
                                              max_words_each=1500 if s.exemplar_select == "random" else 700)
            doc_sets[v] = document_exemplar_block(docs, variant_pairs(v))

    def doc_section(run_plan, original: str, previous: str | None, para_results=()) -> tuple[ParagraphResult, int]:
        """One section in doc mode: n candidates from whole sample documents, meaning gate, repair.
        Also returns the number of candidates before any repair."""
        lite = s.prompt == "lite"
        if lite:
            request = lite_section_request(original, previous)
        else:
            request = section_request(run_plan, len(original.split()), previous, plan.genre)

        def gen(v: int, request=request, lite=lite) -> str:
            system = cached_system(LITE_SYSTEM if lite else doc_stable) + cached_system(doc_sets[v])
            return _clean_output(llm.text(system, request, step="generate", variant=v))

        with ThreadPoolExecutor(max_workers=n) as ex:
            candidates = list(ex.map(gen, range(n)))
        if para_results:  # "both": the paragraph-by-paragraph rewrite competes as one more candidate
            candidates.append("\n\n".join(r.chosen for r in para_results))

        merged = _merged_plan(run_plan)
        m = meaning.evaluate(llm, merged, original, candidates)
        res = _gate_and_rank(scorer, original, candidates, m, s.max_copy_span, long=True)
        if not res.passed:
            bm = m[res.chosen_idx]
            fixed = _clean_output(llm.text(cached_system(doc_stable, REPAIR),
                                           repair_request(res.chosen, bm.missing_claims, bm.missing_strings,
                                                          bm.added),
                                           step="generate"))
            m2 = m + meaning.evaluate(llm, merged, original, [fixed])
            res2 = _gate_and_rank(scorer, original, candidates + [fixed], m2, s.max_copy_span, long=True)
            if res2.passed:
                res2.repaired = res2.chosen_idx == len(candidates)
                res = res2
        return res, len(candidates)

    if mode == "collage":
        from voice.collage.compose import collage_sections

        runs = _split_long(_sections(doc), [len(p.text.split()) for p in paras], s.max_section_words)
        units, section_out = collage_sections(llm, person, profile, scorer, doc, plan, runs, n,
                                              s.collage_options_per_claim)
        for u in units:  # too few of the person's sentences fit: doc mode beats restating the plan
            own = [r for r in u.provenance if r["kind"] != "new"]
            if u.provenance and len(own) / len(u.provenance) < s.collage_min_own:
                run = runs[u.index]
                prev = units[u.index - 1].chosen if u.index > 0 else None
                res, _ = doc_section([plan.paragraphs[i] for i in run], u.original, prev)
                res.index, res.unit = u.index, "section (doc mode: too few own sentences fit)"
                units[u.index] = res
                section_out[run[0]] = res.chosen
        return _finish(doc, section_out, units, plan, llm, mode)

    units: list[ParagraphResult] = []
    section_out: dict[int, str] = {}  # first paragraph index of a run -> rewritten run text
    previous: str | None = None
    runs = _sections(doc)
    if mode != "para":
        runs = _split_long(runs, [len(p.text.split()) for p in paras], s.max_section_words)
    for si, run in enumerate(runs):
        run_paras = [paras[i] for i in run]
        run_plan = [plan.paragraphs[i] for i in run]
        original = "\n\n".join(p.text for p in run_paras)
        para_results: list[ParagraphResult] = []

        if mode in ("para", "both"):
            prev = previous
            for i, para, pp in zip(run, run_paras, run_plan):
                nxt = plan.paragraphs[i + 1].neutral_text if i + 1 < len(plan.paragraphs) else None
                res = _rewrite_paragraph(llm, scorer, para_stable, para_sets, pp, para.text, prev, nxt, n,
                                         s.max_copy_span)
                res.index = i
                para_results.append(res)
                prev = res.chosen
            if mode == "para":
                units += para_results
                section_out[run[0]] = "\n\n".join(r.chosen for r in para_results)
                previous = para_results[-1].chosen
                continue

        res, n_cands = doc_section(run_plan, original, previous, para_results)
        res.index = si
        res.unit = "section"
        if para_results and res.chosen_idx == n_cands - 1 and not res.repaired:
            res.unit = "section (paragraph mode won)"
        units.append(res)
        section_out[run[0]] = res.chosen
        previous = res.chosen

    return _finish(doc, section_out, units, plan, llm, mode)


def _finish(doc: Document, section_out: dict[int, str], units: list, plan, llm, mode: str) -> RewriteResult:
    # Reassemble: rewritten runs in place; headings, lists, quotes, references untouched.
    out_blocks, pi = [], 0
    for b in doc.blocks:
        if b.kind == "paragraph":
            if pi in section_out:
                out_blocks.append(section_out[pi])
            pi += 1
        elif b.kind == "heading":
            # level 0 = header lines and unstyled titles: keep as plain lines
            out_blocks.append(b.text if b.level == 0 else "#" * b.level + " " + b.text)
        elif b.kind == "list":
            out_blocks.append("- " + b.text)
        elif b.kind == "quote":
            out_blocks.append("> " + b.text)
        else:
            out_blocks.append(b.text)
    u = llm.usage
    usage = {"calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cache_read_tokens": u.cache_read_tokens, "cost": u.cost(), "seconds": u.seconds}
    return RewriteResult(text="\n\n".join(out_blocks), paragraphs=units, plan=plan, usage=usage, mode=mode)


def _rewrite_paragraph(llm: LLM, scorer: StyleScorer, stable: str, sets: dict, pp: PlanParagraph,
                       original: str, previous: str | None, next_neutral: str | None, n: int,
                       max_copy_span: int) -> ParagraphResult:
    request = paragraph_request(pp, len(original.split()), previous, next_neutral)

    def gen(v: int) -> str:
        system = cached_system(stable) + cached_system(sets[(v, pp.role)])
        return _clean_output(llm.text(system, request, step="generate", variant=v))

    with ThreadPoolExecutor(max_workers=n) as ex:
        candidates = list(ex.map(gen, range(n)))
    m = meaning.evaluate(llm, pp, original, candidates)
    res = _gate_and_rank(scorer, original, candidates, m, max_copy_span)
    if not res.passed:  # one repair attempt on the best failing candidate
        bm = m[res.chosen_idx]
        fixed = _clean_output(llm.text(cached_system(stable, REPAIR),
                                       repair_request(res.chosen, bm.missing_claims, bm.missing_strings, bm.added),
                                       step="generate"))
        m2 = m + meaning.evaluate(llm, pp, original, [fixed])
        res2 = _gate_and_rank(scorer, original, candidates + [fixed], m2, max_copy_span)
        if res2.passed:
            res2.repaired = res2.chosen_idx == len(candidates)
            res = res2
    return res


def _gate_and_rank(scorer: StyleScorer, original: str, candidates: list[str],
                   m: list[meaning.MeaningResult], max_copy_span: int, long: bool = False) -> ParagraphResult:
    emb = _style_emb_long(candidates) if long else embed_style(candidates)
    st = scorer.score(candidates, emb)
    scores = combine(st, max_copy_span)
    passed = [i for i, r in enumerate(m) if r.passed]
    pool = passed or list(range(len(candidates)))
    if not passed:  # nothing passed: prefer the candidate closest to passing on meaning
        pool = sorted(pool, key=lambda i: (len(m[i].reasons()), -m[i].nli))[:1]
    best = max(pool, key=lambda i: scores[i])
    return ParagraphResult(
        index=-1, original=original, chosen=candidates[best], candidates=candidates,
        style=[x.as_dict() for x in st], meaning=[r.reasons() for r in m], scores=scores,
        chosen_idx=best, passed=bool(passed),
    )
