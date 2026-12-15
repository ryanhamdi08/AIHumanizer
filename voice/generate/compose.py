"""Orchestrate a rewrite (§4): neutralize → per paragraph: retrieve, generate N candidates,
meaning gate (with one repair), style rerank → assemble with untouched non-paragraph blocks."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from voice.config import get_settings
from voice.generate.llm import LLM, cached_system, get_llm
from voice.generate.neutralize import DocumentPlan, neutralize
from voice.generate.prompts import (
    REPAIR,
    exemplar_block,
    paragraph_request,
    repair_request,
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


@dataclass
class RewriteResult:
    text: str
    paragraphs: list[ParagraphResult] = field(default_factory=list)
    plan: DocumentPlan | None = None
    usage: dict = field(default_factory=dict)

    def report(self) -> str:
        lines = []
        for p in self.paragraphs:
            status = "ok" if p.passed else "MEANING CHECK FAILED (kept best-scoring candidate; review)"
            lines.append(f"[{p.index}] {status}{' (repaired)' if p.repaired else ''}; "
                         f"chose candidate {p.chosen_idx + 1}/{len(p.candidates)}")
            s = p.style[p.chosen_idx]
            lines.append(f"     style cos {s['style_cos']:.3f} | fw JSD {s['fw_jsd']:.3f} | "
                         f"punct gap {s['punct_gap']:.2f} | copy span {s['copy_span']}")
            for reason in p.meaning[p.chosen_idx]:
                lines.append(f"     ! {reason}")
        u = self.usage
        if u:
            lines.append(f"API: {u['calls']} calls, {u['input_tokens']:,} in / {u['output_tokens']:,} out tokens, "
                         f"{u['cache_read_tokens']:,} cache-read; ~${u['cost']:.3f}; {u['seconds']:.0f}s in API calls")
        return "\n".join(lines)


def rewrite_document(person: str, doc: Document, n_candidates: int | None = None,
                     llm: LLM | None = None) -> RewriteResult:
    s = get_settings()
    n = n_candidates or s.n_candidates
    store = PersonStore(person)
    profile = store.load_profile()
    retriever = Retriever.load(store)
    centroid = style_centroid(store)
    scorer = StyleScorer(profile, store.load_chunks(), centroid, s.max_copy_span)
    pairs = store.load_pairs()
    llm = llm or get_llm()

    plan = neutralize(llm, doc)
    paras = doc.paragraphs
    stable = stable_system(render_profile_sheet(profile))

    # Exemplar sets per (variant, role), fixed for the whole document so the system prompt
    # prefix is identical across paragraphs and gets prompt-cached.
    doc_sem = embed_semantic([" ".join(p.text for p in paras)])[0]
    exemplar_sets: dict[tuple[int, str], str] = {}
    for v in range(n):
        for role in ("intro", "body", "conclusion"):
            ex = retriever.select(role, query_semantic=doc_sem, k=s.n_exemplars, seed=v)
            # Each variant sees a different sample of the person's rewrite pairs (trainer + edits).
            vp = random.Random(v).sample(pairs, min(5, len(pairs))) if pairs else []
            exemplar_sets[(v, role)] = exemplar_block(ex, vp)

    results: list[ParagraphResult] = []
    previous: str | None = None
    for i, (para, pp) in enumerate(zip(paras, plan.paragraphs)):
        next_neutral = plan.paragraphs[i + 1].neutral_text if i + 1 < len(plan.paragraphs) else None
        request = paragraph_request(pp, len(para.text.split()), previous, next_neutral)

        def gen(v: int, request=request, pp=pp) -> str:
            system = cached_system(stable) + cached_system(exemplar_sets[(v, pp.role)])
            return llm.text(system, request, step="generate", variant=v)

        with ThreadPoolExecutor(max_workers=n) as ex:
            candidates = list(ex.map(gen, range(n)))

        m = meaning.evaluate(llm, pp, para.text, candidates)
        res = _gate_and_rank(scorer, para.text, candidates, m, s.max_copy_span)
        if not res.passed:  # one repair attempt on the best failing candidate
            bm = m[res.chosen_idx]
            fixed = llm.text(cached_system(stable, REPAIR),
                             repair_request(res.chosen, bm.missing_claims, bm.missing_strings),
                             step="generate")
            m2 = m + meaning.evaluate(llm, pp, para.text, [fixed])
            res2 = _gate_and_rank(scorer, para.text, candidates + [fixed], m2, s.max_copy_span)
            if res2.passed:
                res2.repaired = res2.chosen_idx == len(candidates)
                res = res2
        res.index = i
        results.append(res)
        previous = res.chosen

    # Reassemble: rewritten paragraphs in place; headings, lists, quotes, references untouched.
    out_blocks, pi = [], 0
    for b in doc.blocks:
        if b.kind == "paragraph":
            out_blocks.append(results[pi].chosen)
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
    return RewriteResult(text="\n\n".join(out_blocks), paragraphs=results, plan=plan, usage=usage)


def _gate_and_rank(scorer: StyleScorer, original: str, candidates: list[str],
                   m: list[meaning.MeaningResult], max_copy_span: int) -> ParagraphResult:
    emb = embed_style(candidates)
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
