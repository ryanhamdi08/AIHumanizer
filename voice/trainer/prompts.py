"""Trainer prompts (PLAN.md §5.3): six types, aimed at the person's gaps and their own topics."""

from __future__ import annotations

import random
from typing import Literal

from pydantic import BaseModel, Field

from voice.trainer.gaps import Gap
from voice.trainer.purposes import BY_NAME

PromptType = Literal["rephrase", "purpose", "bridge", "structure", "pick", "free"]


class TrainerPrompt(BaseModel):
    type: PromptType
    target: str  # purpose name, "intro"/"conclusion", or "free_writing"
    instruction: str
    neutral: str = ""  # rephrase: the plain sentence(s) to put in your own words
    context: str = ""  # bridge: the two points to connect
    option_a: str = ""  # pick
    option_b: str = ""
    role: Literal["intro", "body", "conclusion"] = "body"


# --- planning which prompts to ask ------------------------------------------------------

TRANSITION_PURPOSES = {"contrast", "cause_result", "rebuttal"}


def plan_slots(gaps: list[Gap], n: int, seed: int = 0) -> list[tuple[PromptType, str]]:
    """Choose (type, target) for each prompt. Gaps first, by priority; rephrase prompts fill the rest,
    since neutral -> personal pairs are the most useful data for the rewriter."""
    rng = random.Random(seed)
    slots: list[tuple[PromptType, str]] = []
    volume = [g for g in gaps if g.kind == "volume"]
    for i, g in enumerate(gap for gap in gaps if gap.kind != "volume"):
        if len(slots) >= n - (1 if volume else 0):
            break
        if g.kind == "structure":
            slots.append(("structure", g.name))
        elif g.name in TRANSITION_PURPOSES and i % 2 == 0:
            slots.append(("bridge", g.name))
        else:
            slots.append(("rephrase" if i % 2 == 0 else "purpose", g.name))
    filler = ["hedge", "example", "contrast", "concession", "cause_result", "conclusion", "booster"]
    while len(slots) < n - (1 if volume else 0):
        kind: PromptType = "pick" if len(slots) == n // 2 and not any(t == "pick" for t, _ in slots) else "rephrase"
        slots.append((kind, rng.choice(filler)))
    if volume and len(slots) < n:
        slots.append(("free", "free_writing"))
    return slots[:n]


# --- filling them with text -------------------------------------------------------------


class _Filled(BaseModel):
    slot: int
    instruction: str = Field(description="What to ask the writer, one or two sentences, addressed as 'you'.")
    neutral: str = Field("", description="rephrase only: 1-2 plain, flat sentences on the topic that perform "
                                         "the target move, written with no personality.")
    context: str = Field("", description="bridge only: 'Point A: ... Point B: ...' — two consecutive points "
                                         "in an argument that need a linking sentence.")
    option_a: str = Field("", description="pick only: version A of a 2-sentence passage.")
    option_b: str = Field("", description="pick only: version B, same content, clearly different style.")


class _Batch(BaseModel):
    prompts: list[_Filled]


FILL_SYSTEM = """You write short writing prompts that help a system learn how one person writes. \
Each prompt asks the person to write 1-4 sentences in their own natural voice. Keep prompts about the \
topics this person actually writes about (inferred from the excerpts), varied across prompts, and \
quick to answer. Never ask for personal or sensitive information. Return JSON."""

TYPE_GUIDE = {
    "rephrase": "Give a plain neutral sentence in `neutral` that performs the move; the instruction asks them "
                "to rewrite it the way they would say it.",
    "purpose": "Ask them to write 1-3 sentences that perform the move on a specific topic.",
    "bridge": "Put two consecutive argument points in `context`; ask for the one or two sentences linking them "
              "in a way that performs the move.",
    "structure": "Ask for the first two sentences (intro) or the last two sentences (conclusion) of a short "
                 "piece arguing a specific position.",
    "pick": "Give two versions of the same 2-sentence passage in option_a and option_b that differ in style "
            "(e.g. one formal with long sentences, one plain and direct); ask which sounds more like them, "
            "answering a or b (optionally followed by a short note).",
    "free": "Ask for 150-300 words on a specific topic they care about, written quickly and naturally.",
}


def fill_prompts(slots: list[tuple[PromptType, str]], excerpts: list[str], llm=None) -> list[TrainerPrompt]:
    if llm is None:
        return [_template(t, target, i) for i, (t, target) in enumerate(slots)]
    lines = []
    for i, (t, target) in enumerate(slots):
        move = BY_NAME[target].label if target in BY_NAME else {"intro": "opening a piece", "conclusion":
               "ending a piece", "free_writing": "everyday writing"}.get(target, target)
        lines.append(f"slot {i}: type={t}; move={move}. {TYPE_GUIDE[t]}")
    ex = "\n\n".join(f"<excerpt>{e[:400]}</excerpt>" for e in excerpts[:6])
    user = f"Excerpts of this person's writing (for topics only):\n{ex}\n\nWrite one prompt per slot:\n" + "\n".join(lines)
    try:
        batch = llm.structured(FILL_SYSTEM, user, _Batch, step="neutralize")
    except Exception:  # any API failure: fall back to templates rather than abort the session
        return [_template(t, target, i) for i, (t, target) in enumerate(slots)]
    by_slot = {f.slot: f for f in batch.prompts}
    out = []
    for i, (t, target) in enumerate(slots):
        f = by_slot.get(i)
        if f is None or not f.instruction.strip() or (t == "rephrase" and not f.neutral.strip()) or \
                (t == "pick" and not (f.option_a.strip() and f.option_b.strip())):
            out.append(_template(t, target, i))
            continue
        out.append(TrainerPrompt(type=t, target=target, instruction=f.instruction.strip(), neutral=f.neutral.strip(),
                                 context=f.context.strip(), option_a=f.option_a.strip(), option_b=f.option_b.strip(),
                                 role=_role(t, target)))
    return out


def _role(t: PromptType, target: str) -> Literal["intro", "body", "conclusion"]:
    if t == "structure" and target in ("intro", "conclusion"):
        return target  # type: ignore[return-value]
    return "conclusion" if target == "conclusion" else "body"


# Offline templates (no API): generic topics, one per prompt.
TOPICS = ["remote work", "social media and attention", "how college should be graded", "living in a city",
          "learning a new skill", "phones in classrooms", "public transportation", "studying abroad"]
NEUTRAL = {
    "counterargument": "Some people argue that {t} does more harm than good.",
    "concession": "It is true that {t} has some real benefits.",
    "rebuttal": "That objection about {t} does not hold up, because it ignores the main issue.",
    "example": "One example of this is how {t} changed daily routines for many people.",
    "evidence_intro": "According to several studies, {t} affects people in measurable ways.",
    "conclusion": "Overall, {t} is worth thinking about more carefully.",
    "hedge": "{T} might be less important than people assume.",
    "booster": "{T} is clearly one of the biggest changes of the last decade.",
    "contrast": "{T} helps some people, but it makes things harder for others.",
    "cause_result": "Because of {t}, many people have changed how they spend their time.",
    "rhetorical_question": "It is worth asking whether {t} is actually an improvement.",
    "personal_voice": "I have noticed {t} affecting my own habits.",
}


def _template(t: PromptType, target: str, i: int) -> TrainerPrompt:
    topic = TOPICS[i % len(TOPICS)]
    fmt = {"t": topic, "T": topic[0].upper() + topic[1:]}
    move = BY_NAME[target].label if target in BY_NAME else target
    if t == "rephrase":
        neutral = NEUTRAL.get(target, NEUTRAL["hedge"]).format(**fmt)
        return TrainerPrompt(type=t, target=target, neutral=neutral, role=_role(t, target),
                             instruction="Rewrite this the way you would actually say it:")
    if t == "purpose":
        return TrainerPrompt(type=t, target=target, role=_role(t, target),
                             instruction=f"In 1-3 sentences about {topic}, try {move}, the way you naturally would.")
    if t == "bridge":
        return TrainerPrompt(type=t, target=target, role="body",
                             context=f"Point A: {fmt['T']} saves people time. Point B: it also makes it harder to switch off.",
                             instruction="Write the sentence or two that would link these two points in your writing.")
    if t == "structure":
        which = "first two sentences" if target == "intro" else "last two sentences"
        return TrainerPrompt(type=t, target=target, role=_role(t, target),
                             instruction=f"Write the {which} of a short piece arguing that {topic} needs to change.")
    if t == "pick":
        return TrainerPrompt(
            type=t, target=target, instruction="Which of these sounds more like you? (a/b)",
            option_a=f"There are several considerations regarding {topic} that merit careful attention. "
                     "Chief among them is the question of who ultimately benefits.",
            option_b=f"{fmt['T']} raises a simple question. Who actually gets something out of it?")
    return TrainerPrompt(type="free", target="free_writing", role="body",
                         instruction=f"Write 150-300 words about {topic}, quickly and naturally, the way you'd "
                                     "write it for yourself. Don't polish it.")
