"""Evaluation datasets (PLAN.md §6).

Wang et al. (2025) splits: https://github.com/jaaack-wang/llms-implicit-writing-styles-imitation
Download `dataset_prepare` from that README into eval/data/wang/ (research use; no data license stated).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).parent / "data"
WANG = DATA / "wang" / "dataset_prepare"
WANG_NAMES = {"ccat50": "CCAT50", "blog": "blog", "enron": "enron", "reddit": "reddit"}


@dataclass
class HeldOut:
    text: str
    summary: str


@dataclass
class Author:
    id: str
    dataset: str
    profile_texts: list[str]  # writing the system may learn from
    heldout: list[HeldOut]  # never shown to the system
    reserve: list[str] = field(default_factory=list)  # for trainer simulation (M2b)

    @property
    def profile_words(self) -> int:
        return sum(len(t.split()) for t in self.profile_texts)


def load_wang(name: str, n_authors: int | None = None, min_words: int = 150, max_profile_words: int | None = None,
              seed: int = 0) -> list[Author]:
    """Authors from a Wang et al. dataset. Train split -> profile texts; test split -> held-out
    texts with their content summaries. Only texts with at least `min_words` words are kept
    (long-form focus)."""
    import pandas as pd

    stem = WANG_NAMES[name.lower()]
    tr = pd.read_csv(WANG / f"{stem}_train.csv")
    te = pd.read_csv(WANG / f"{stem}_test.csv")
    for df in (tr, te):
        df["text"] = df["text"].astype(str).str.strip()
        df["words"] = df["text"].str.split().str.len()
    tr = tr[tr.words >= min_words]
    te = te[te.words >= min_words]
    rng = random.Random(seed)
    ids = sorted(set(tr.author.astype(str)) & set(te.author.astype(str)))
    rng.shuffle(ids)
    authors = []
    for a in ids:
        prof = tr[tr.author.astype(str) == a].text.tolist()
        rng.shuffle(prof)
        reserve = prof[: max(1, len(prof) // 10)]
        prof = prof[len(reserve):]
        if max_profile_words:
            kept, total = [], 0
            for t in prof:
                if total >= max_profile_words:
                    break
                kept.append(t)
                total += len(t.split())
            prof = kept
        rows = te[te.author.astype(str) == a]
        held = [HeldOut(r.text, str(r.summary)) for r in rows.itertuples()]
        if len(prof) >= 3 and len(held) >= 4:
            authors.append(Author(a, name, prof, held, reserve))
        if n_authors and len(authors) >= n_authors:
            break
    return authors


def split_dev_test(authors: list[Author], dev_fraction: float = 0.3, seed: int = 0):
    rng = random.Random(seed)
    a = authors[:]
    rng.shuffle(a)
    k = int(len(a) * dev_fraction)
    return a[:k], a[k:]
