"""Collage mode: rebuild each section of a draft out of the person's own sentences.

For every claim of a section we retrieve sentences the person wrote that could carry it (by
content and by shape). The LLM then assembles the section from them: verbatim where a sentence
already fits, otherwise adapted by swapping only topic words, and new only where nothing fits.
Code (not the LLM) then measures how much of the result is the person's own words and traces
every output sentence back to its source. The meaning gate and repair are the same as in the
other modes.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

from pydantic import BaseModel, Field

from voice.collage.bank import BankSentence, ReuseIndex, load_bank, toks
from voice.collage.retrieve import Options
from voice.generate.llm import LLM, LLMError, cached_system
from voice.generate.neutralize import DocumentPlan
from voice.generate.prompts import REPAIR, repair_request, stable_system
from voice.profile.build import habitual_phrases, render_profile_sheet
from voice.schema import Document, StyleProfile
from voice.score import meaning
from voice.score.style import StyleScorer
from voice.store import PersonStore

COLLAGE_SYSTEM = """You build texts out of one person's own sentences, like a collage. Their \
sentences are the material; you adapt them so that together they say what a draft says.

For each content point, in order:
1. Choose ONE of its numbered source sentences (S...) that can carry the point. Prefer one whose \
shape fits: a contrast for a contrast, an example for an example, an opening sentence for an opening, \
a closing one for a closing.
2. Rewrite that source sentence to say the point, changing as few words as possible. Keep its opening \
words, connectives, hedges, structure and punctuation; swap only topic words (names, nouns, numbers, \
specifics). Keep at least half of the source's words. If it already says the point, copy it exactly.
3. Drop any fact, opinion, name or example from the source that the point does not contain.

A point may take two sentences (two objects with the same point number). Use each source at most \
once. Set source to null only when none of the options can be adapted; then write a short sentence \
in this person's manner, using their habit phrases. Every must-keep string must appear verbatim."""


class Piece(BaseModel):
    point: int = Field(description="Number of the content point this sentence expresses.")
    source: str | None = Field(default=None, description="Id of the source sentence adapted (e.g. S12); null if none.")
    sentence: str = Field(description="The adapted sentence.")


class CollageOut(BaseModel):
    sentences: list[Piece]


def _request(claims_by_para: list[tuple[str, list[tuple[str, list[int]]]]], bank: list[BankSentence],
             must_keep: list[str], phrases: list[str], previous: str | None, original_words: int) -> str:
    parts = []
    if previous:
        tail = " ".join(previous.split()[-80:])
        parts.append(f"<previous_section_ending>\n...{tail}\n</previous_section_ending>")
    lines = []
    k = 0
    for role, claims in claims_by_para:
        lines.append(f"Draft paragraph ({role}):")
        for claim, opts in claims:
            k += 1
            lines.append(f"  Point {k}: {claim}")
            for i in opts:
                b = bank[i]
                lines.append(f"    [{b.id}] ({b.pos} sentence of a {b.role} paragraph) {b.text}")
    parts.append("<points_and_source_sentences>\n" + "\n".join(lines) + "\n</points_and_source_sentences>")
    if phrases:
        parts.append("Transition and habit phrases this person uses: " + "; ".join(f'"{p}"' for p in phrases))
    keep = "\n".join(f"- {m}" for m in must_keep) or "(none)"
    lo, hi = int(original_words * 0.85), int(original_words * 1.15) + 10
    parts.append(f"Must-keep strings (verbatim):\n{keep}\n\nLength: about {lo}-{hi} words in total.")
    parts.append("Return one object per output sentence, in order. Source ids refer to the numbered "
                 "sentences above.")
    return "\n\n".join(parts)


def _join(out: CollageOut, para_of_point: dict[int, int]) -> str:
    """Sentences grouped back into the draft's paragraphs (by the paragraph of their point)."""
    paras: dict[int, list[str]] = {}
    for p in out.sentences:
        if p.sentence.strip():
            paras.setdefault(para_of_point.get(p.point, max(para_of_point.values(), default=0)), []).append(
                p.sentence.strip())
    return "\n\n".join(" ".join(v) for _, v in sorted(paras.items()))


_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def _overlap(src: str, out: str) -> float:
    a, b = toks(src), toks(out)
    if not b:
        return 0.0
    m = sum(x.size for x in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return m / len(b)


def provenance(text: str, bank: list[BankSentence], index: ReuseIndex, hints: dict[str, str] | None = None) -> list[dict]:
    """Trace each sentence of `text` to the bank sentence it shares most words with."""
    by_id = {b.id: i for i, b in enumerate(bank)}
    hints = hints or {}
    out = []
    for para_i, para in enumerate(p for p in text.split("\n\n") if p.strip()):
        for sent in _SENT.split(para.strip()):
            cand = index.sources(sent)
            hint = hints.get(sent.strip())
            if hint in by_id:
                cand.add(by_id[hint])
            best, best_r = None, 0.0
            for i in cand:
                r = _overlap(bank[i].text, sent)
                if r > best_r:
                    best, best_r = i, r
            same = best is not None and toks(bank[best].text) == toks(sent)
            kind = "verbatim" if same else "adapted" if best_r >= 0.5 else "new"
            row = {"para": para_i, "text": sent, "kind": kind, "overlap": round(best_r, 2)}
            if best is not None and kind != "new":
                b = bank[best]
                row |= {"source": b.id, "doc_title": b.doc_title, "doc_para": b.para + 1, "source_text": b.text}
            out.append(row)
    return out


def collage_sections(llm: LLM, person: str, profile: StyleProfile, scorer: StyleScorer, doc: Document,
                     plan: DocumentPlan, runs: list[list[int]], n: int, k_options: int):
    """Returns (units, section_out) like the other modes, units carrying provenance and reuse."""
    from voice.generate.compose import ParagraphResult, _clean_output, _merged_plan, _style_emb_long

    store = PersonStore(person)
    bank, T, S = load_bank(store)
    if not bank or T is None or S is None:
        raise ValueError(f"No fragment bank for '{person}'. Run `voice profile {person}` to build it.")
    options = Options(bank, T, S)
    index = ReuseIndex([b.text for b in bank])
    phrases = [g for g, _ in habitual_phrases(profile, 20)]
    repair_stable = stable_system(render_profile_sheet(profile), "text")
    paras = doc.paragraphs

    units, section_out, previous = [], {}, None
    for si, run in enumerate(runs):
        run_plan = [plan.paragraphs[i] for i in run]
        original = "\n\n".join(paras[i].text for i in run)
        must_keep = sorted({m for pp in run_plan for m in pp.must_keep})

        def build(v: int, run_plan=run_plan, original=original, must_keep=must_keep, previous=previous):
            claims_by_para, para_of_point, k = [], {}, 0
            for pi, pp in enumerate(run_plan):
                texts = [c.text for c in pp.claims]
                opts = options.for_claims(texts, pp.role, k=k_options, seed=v)
                claims_by_para.append((pp.role, list(zip(texts, opts))))
                for _ in texts:
                    k += 1
                    para_of_point[k] = pi
            req = _request(claims_by_para, bank, must_keep, phrases, previous, len(original.split()))
            cap = 2000 + 6 * len(original.split())  # generous for the JSON; ends a degenerate loop early
            out = llm.structured(cached_system(COLLAGE_SYSTEM), req, CollageOut, step="generate", variant=v,
                                 max_tokens=cap)
            claims = [c for _, cs in claims_by_para for c, _ in cs]
            bad = _off_points(out, claims)
            if bad:  # one targeted redo of the points whose sentences changed the meaning
                out = _redo(llm, req, out, bad, claims, v)
            hints = {p.sentence.strip(): p.source for p in out.sentences if p.source}
            return out, claims, para_of_point, hints

        def safe_build(v: int):
            try:
                return build(v)
            except LLMError as e:  # e.g. a variant that loops until max_tokens: drop it, keep the rest
                return e

        with ThreadPoolExecutor(max_workers=n) as ex:
            tried = list(ex.map(safe_build, range(n)))
        built = [b for b in tried if not isinstance(b, Exception)]
        if not built:
            raise tried[0]
        outs = [b[0] for b in built]
        claims, para_of_point = built[0][1], built[0][2]
        candidates = [_join(o, para_of_point) for o in outs]
        hints = [b[3] for b in built]
        mosaic = _mosaic(outs, claims, index)
        if mosaic is not None:
            candidates.append(_join(mosaic, para_of_point))
            hints.append({p.sentence.strip(): p.source for o in outs for p in o.sentences if p.source})

        merged = _merged_plan(run_plan)
        m = meaning.evaluate(llm, merged, original, candidates)
        res = _rank(scorer, index, original, candidates, m, _style_emb_long, ParagraphResult)
        if not res.passed:
            bm = m[res.chosen_idx]
            fixed = _clean_output(llm.text(
                cached_system(repair_stable, REPAIR),
                repair_request(res.chosen, bm.missing_claims, bm.missing_strings, bm.added)
                + "\n\nChange as few words as possible: most of this text is the person's own sentences.",
                step="generate"))
            m2 = m + meaning.evaluate(llm, merged, original, [fixed])
            res2 = _rank(scorer, index, original, candidates + [fixed], m2, _style_emb_long, ParagraphResult)
            if res2.passed:
                res2.repaired = res2.chosen_idx == len(candidates)
                res = res2
                hints.append({})
        res.index = si
        res.unit = "section (collage)"
        res.provenance = provenance(res.chosen, bank, index, hints[res.chosen_idx] if res.chosen_idx < len(hints) else {})
        units.append(res)
        section_out[run[0]] = res.chosen
        previous = res.chosen
    return units, section_out


def _off_points(out: CollageOut, claims: list[str], threshold: float = 0.5) -> dict[int, str]:
    """Points whose sentences do not match their claim in both directions (local NLI)."""
    from voice.score.meaning import nli_scores

    by_point: dict[int, list[str]] = {}
    for p in out.sentences:
        by_point.setdefault(p.point, []).append(p.sentence.strip())
    bad = {}
    for k, claim in enumerate(claims, 1):
        said = " ".join(by_point.get(k, []))
        if not said:
            bad[k] = "the point is missing"
            continue
        f, b = nli_scores(claim, [said])[0]
        if f < threshold:
            bad[k] = "the sentence adds something the point does not say (often content left over from the source)"
        elif b < threshold:
            bad[k] = "the sentence leaves out part of the point"
    return bad


def _point_texts(out: CollageOut) -> dict[int, str]:
    by_point: dict[int, list[str]] = {}
    for p in out.sentences:
        if p.sentence.strip():
            by_point.setdefault(p.point, []).append(p.sentence.strip())
    return {k: " ".join(v) for k, v in by_point.items()}


def _mosaic(outs: list[CollageOut], claims: list[str], index: ReuseIndex, threshold: float = 0.5,
            floor: float = 0.3) -> CollageOut | None:
    """One more candidate, assembled point by point from the others (no extra LLM call).

    Every candidate answers the same numbered points, so for each point we take the version
    that says the point in both directions (local NLI) with the most of the person's own words.
    A point no version says well enough falls back to the plain claim, which is safe for
    meaning. Returns None when there is nothing to choose between."""
    from voice.score.meaning import nli_scores

    if len(outs) < 2 or not claims:
        return None
    texts = [_point_texts(o) for o in outs]
    pieces: list[Piece] = []
    for k, claim in enumerate(claims, 1):
        opts = [(vi, t[k]) for vi, t in enumerate(texts) if t.get(k)]
        if not opts:
            pieces.append(Piece(point=k, source=None, sentence=claim))
            continue
        fb = nli_scores(claim, [t for _, t in opts])
        scored = [(min(f, b), index.reuse_rate(t), vi, t) for (vi, t), (f, b) in zip(opts, fb)]
        good = [x for x in scored if x[0] >= threshold]
        best = max(good, key=lambda x: (x[1], x[0])) if good else max(scored, key=lambda x: x[0])
        if best[0] < floor:
            pieces.append(Piece(point=k, source=None, sentence=claim))
            continue
        pieces.extend(p for p in outs[best[2]].sentences if p.point == k)
    return CollageOut(sentences=pieces)


def _redo(llm: LLM, req: str, out: CollageOut, bad: dict[int, str], claims: list[str], v: int) -> CollageOut:
    tried = "\n".join(f"Point {p.point} ({p.source or 'new'}): {p.sentence}" for p in out.sentences if p.point in bad)
    issues = "\n".join(f"Point {k}: {why}. The point: {claims[k - 1]}" for k, why in sorted(bad.items()))
    fix_req = (f"{req}\n\n<first_attempt_for_these_points>\n{tried}\n</first_attempt_for_these_points>\n\n"
               f"These points do not say what they should:\n{issues}\n\nRedo only these points: adapt the source "
               "more carefully or choose another source; if none can say exactly the point, set source to null "
               "and write it plainly in this person's manner. Return objects for these points only.")
    try:
        fix = llm.structured(cached_system(COLLAGE_SYSTEM), fix_req, CollageOut, step="generate", variant=v,
                             max_tokens=6000)
    except Exception:
        return out
    redone = {p.point for p in fix.sentences}
    keep = [p for p in out.sentences if p.point not in redone]
    merged = sorted(keep + [p for p in fix.sentences if p.point in bad], key=lambda p: p.point)  # stable
    return CollageOut(sentences=merged)


def _rank(scorer, index: ReuseIndex, original, candidates, m, emb_fn, result_cls):
    st = scorer.score(candidates, emb_fn(candidates))
    reuse = [index.reuse_rate(c) for c in candidates]
    scores = [r + 0.5 * s.style_cos for r, s in zip(reuse, st)]
    passed = [i for i, r in enumerate(m) if r.passed]
    pool = passed or sorted(range(len(candidates)), key=lambda i: (len(m[i].reasons()), -m[i].nli))[:1]
    best = max(pool, key=lambda i: scores[i])
    res = result_cls(index=-1, original=original, chosen=candidates[best], candidates=candidates,
                     style=[x.as_dict() for x in st], meaning=[r.reasons() for r in m], scores=scores,
                     chosen_idx=best, passed=bool(passed))
    res.reuse = reuse[best]
    return res
