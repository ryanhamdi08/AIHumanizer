"""Calibrate judge thresholds on real writing (M0).

For each author: reference = an episode of their profile texts; same-author queries = their held-out
texts; different-author queries = other authors' held-out texts. The equal-error-rate threshold is
the bar an output must clear to count as an "AV pass".

    uv run python -m eval.calibrate --dataset ccat50 --n-authors 30
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from eval.datasets import load_wang
from eval.judges import auc, eer_threshold, luar_embed, profile_feature_scores, style_distance_embed

RESULTS = Path(__file__).parent / "results"


def reference_texts(author, exclude: int, k: int = 8) -> list[str]:
    """Held-out texts other than the query: unseen by the system (SeenRef rule)."""
    return [h.text for i, h in enumerate(author.heldout) if i != exclude][:k]


def calibrate(dataset: str, n_authors: int, n_queries: int = 4, seed: int = 0) -> dict:
    rng = random.Random(seed)
    authors = load_wang(dataset, n_authors=n_authors, seed=seed)
    # Query i of author a is compared with a's other held-out texts (same) and with another
    # author's held-out texts (different). Reference for "different" excludes nothing.
    queries = [(ai, hi, h.text) for ai, a in enumerate(authors) for hi, h in enumerate(a.heldout[:n_queries])]
    same_refs = [reference_texts(authors[ai], hi) for ai, hi, _ in queries]
    other_refs = [reference_texts(a, -1) for a in authors]

    out = {"dataset": dataset, "n_authors": len(authors), "n_queries": len(queries)}
    q_text = [t for *_, t in queries]
    emb = {
        "luar": (luar_embed(same_refs), luar_embed(other_refs), luar_embed([[t] for t in q_text])),
    }
    def centroid(texts):
        e = style_distance_embed(texts).mean(axis=0)
        return e / np.linalg.norm(e)
    emb["styledistance"] = (np.stack([centroid(r) for r in same_refs]),
                            np.stack([centroid(r) for r in other_refs]),
                            style_distance_embed(q_text))

    for name, (RS, RO, Q) in emb.items():
        same, diff = [], []
        for qi, (ai, _, _) in enumerate(queries):
            same.append(float(Q[qi] @ RS[qi]))
            others = [j for j in range(len(authors)) if j != ai]
            for j in rng.sample(others, min(5, len(others))):
                diff.append(float(Q[qi] @ RO[j]))
        same, diff = np.array(same), np.array(diff)
        t, eer = eer_threshold(same, diff)
        out[name] = {"threshold": t, "eer": eer, "auc": auc(same, diff),
                     "same_mean": float(same.mean()), "diff_mean": float(diff.mean())}
    # Reranker feature terms: profile from all of each author's profile texts.
    feats = {}
    for ai, a in enumerate(authors):
        feats[ai] = profile_feature_scores(a.profile_texts, q_text)
    for term in feats[0]:
        same, diff = [], []
        for qi, (ai, _, _) in enumerate(queries):
            same.append(feats[ai][term][qi])
            others = [j for j in range(len(authors)) if j != ai]
            for j in rng.sample(others, min(5, len(others))):
                diff.append(feats[j][term][qi])
        out[f"feature:{term}"] = {"auc": auc(np.array(same), np.array(diff))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ccat50")
    ap.add_argument("--n-authors", type=int, default=30)
    args = ap.parse_args()
    res = calibrate(args.dataset, args.n_authors)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"calibration_{args.dataset}.json"
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
