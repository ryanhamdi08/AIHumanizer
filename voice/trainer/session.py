"""Interactive trainer session (PLAN.md §5.3-5.4).

Answers are stored three ways:
- every written answer becomes a small `source="elicited"` document (weighted 0.5 in the profile);
- rephrase answers also become ParallelPairs (plain -> yours), which the rewriter shows the model;
- pick answers become PreferencePairs (for reranker tuning and DPO later).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from voice.ingest.clean import find_spans
from voice.schema import Block, Document, ParallelPair, PreferencePair
from voice.store import PersonStore
from voice.trainer.gaps import Gap, find_gaps
from voice.trainer.prompts import TrainerPrompt, fill_prompts, plan_slots


@dataclass
class SessionResult:
    answered: int = 0
    skipped: int = 0
    pairs: int = 0
    preferences: int = 0
    words: int = 0
    gaps_before: list[Gap] = field(default_factory=list)
    gaps_after: list[Gap] = field(default_factory=list)


def read_answer(ask: Callable[[str], str], allow_pick: bool = False) -> str | None:
    """Multi-line answer ending with an empty line. Returns None to quit, "" to skip."""
    lines: list[str] = []
    while True:
        line = ask("> " if not lines else "  ")
        cmd = line.strip().lower()
        if not lines and cmd in ("q", "quit"):
            return None
        if not lines and cmd in ("s", "skip"):
            return ""
        if allow_pick and not lines and cmd in ("a", "b"):
            return cmd
        if not line.strip():
            if lines:
                return "\n".join(lines).strip()
            continue
        lines.append(line.rstrip())


def _show(p: TrainerPrompt, i: int, n: int, say: Callable[[str], None]) -> None:
    say(f"\n[{i}/{n}] {p.instruction}")
    if p.neutral:
        say(f"    \"{p.neutral}\"")
    if p.context:
        say("    " + p.context.replace("Point B:", "\n    Point B:"))
    if p.type == "pick":
        say(f"    a) {p.option_a}\n    b) {p.option_b}")


def run_session(person: str, n: int = 8, llm=None, ask: Callable[[str], str] = input,
                say: Callable[[str], None] = print, rebuild_after: bool = True, seed: int | None = None) -> SessionResult:
    store = PersonStore(person)
    hold = store.holdout_ids()
    docs = [d for d in store.load_documents() if d.id not in hold]
    if not docs:
        raise ValueError(f"No documents for '{person}'. Import some writing first (`voice ingest`).")
    try:
        profile = store.load_profile()
    except FileNotFoundError:
        profile = None
    res = SessionResult(gaps_before=find_gaps(docs, profile))

    say("What your profile is missing, most useful first:")
    for g in res.gaps_before[:6]:
        say(f"  - {g.describe()}")
    if not res.gaps_before:
        say("  (no obvious gaps; these prompts will still add useful examples)")

    seed = seed if seed is not None else int(time.time())
    slots = plan_slots(res.gaps_before, n, seed=seed)
    chunks = store.load_chunks()
    excerpts = [c.text for c in random.Random(seed).sample(chunks, min(6, len(chunks)))] if chunks else []
    say("\nPreparing prompts..." if llm is not None else "")
    prompts = fill_prompts(slots, excerpts, llm)

    say("Answer in your normal voice, without polishing. Finish an answer with an empty line.\n"
        "Type 's' to skip a prompt, 'q' to stop.")
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    new_docs: list[Document] = []
    for i, p in enumerate(prompts, 1):
        _show(p, i, len(prompts), say)
        ans = read_answer(ask, allow_pick=p.type == "pick")
        if ans is None:
            break
        if not ans:
            res.skipped += 1
            continue
        if p.type == "pick":
            first = ans.split()[0].strip(").:,").lower() if ans.split() else ""
            if first in ("a", "b"):  # "a", "B", or "a) because ..." all work; the note is kept
                chosen, rejected = (p.option_a, p.option_b) if first == "a" else (p.option_b, p.option_a)
                note = ans[len(ans.split()[0]):].strip()
                store.add_preference(PreferencePair(chosen=chosen, rejected=rejected,
                                                    context=p.instruction + (f"\nNote: {note}" if note else "")))
                res.preferences += 1
                res.answered += 1
            else:
                res.skipped += 1
            continue
        res.answered += 1
        res.words += len(ans.split())
        if p.type == "rephrase":
            store.add_pair(ParallelPair(neutral=p.neutral, personal=ans, purpose=p.target, prompt_type="rephrase"))
            res.pairs += 1
        blocks = [Block(kind="paragraph", text=para.strip(), role=p.role, spans=find_spans(para.strip()))
                  for para in ans.split("\n\n") if para.strip()]
        doc = Document(id=f"elicited-{stamp}-{i:02d}", title=f"trainer: {p.type} ({p.target})",
                       genre="essay", source="elicited", timestamp=datetime.now(), blocks=blocks)
        store.add_documents([doc])  # saved immediately, so stopping early loses nothing
        new_docs.append(doc)

    if rebuild_after and (new_docs or res.preferences):
        say("\nUpdating your profile...")
        from voice.profile.rebuild import rebuild

        r = rebuild(person, index=store.emb_path("style").exists())
        hold = store.holdout_ids()
        docs = [d for d in store.load_documents() if d.id not in hold]
        res.gaps_after = find_gaps(docs, r.profile)
    return res


def summary_lines(res: SessionResult) -> list[str]:
    lines = [f"Answered {res.answered}, skipped {res.skipped}: {res.words} words, "
             f"{res.pairs} rephrase pair(s), {res.preferences} preference(s) saved."]
    if res.gaps_after:
        before = {(g.kind, g.name): g for g in res.gaps_before}
        after = {(g.kind, g.name): g for g in res.gaps_after}
        closed = [g for k, g in before.items() if k not in after]
        improved = [(before[k], after[k]) for k in before if k in after and after[k].have > before[k].have]
        for g in closed:
            lines.append(f"  ✓ {g.label}: gap closed")
        for b, a in improved:
            lines.append(f"  ↑ {b.label}: {b.have} → {a.have} example(s)")
        if after:
            lines.append(f"{len(after)} gap(s) left. Run `voice train` again any time.")
    return lines
