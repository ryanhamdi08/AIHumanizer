"""Check and tune the style reranker against LUAR on dev authors (PLAN.md §6, M2 weight tuning).

Reads the per-candidate diagnostics that eval.run saves for system conditions
(eval/results/runs/<dataset>_details.jsonl), scores every whole-text candidate with LUAR against the
author's held-out texts, and reports:

  - oracle: mean LUAR of the best candidate per unit (the ceiling for any reranker)
  - random: mean LUAR of a random candidate
  - current: mean LUAR of the candidate the current weights chose (among meaning-passing ones)
  - learned: pairwise logistic regression on z-normalized terms, leave-one-author-out

Caveat: tuning on LUAR uses the evaluation judge as a training signal. Use dev authors only, keep
the learned weights small and interpretable, and confirm on test authors.

    uv run python -m eval.tune_reranker --dataset blog
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.datasets import load_wang, split_dev_test

RESULTS = Path(__file__).parent / "results"
TERMS = ["style_cos", "ngram_coverage", "posnoise_jsd", "punct_gap", "fw_jsd", "ttr_gap", "sent_sd_gap",
         "sent_len_gap"]


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return np.where(sd > 1e-9, (x - x.mean(axis=0)) / np.where(sd > 1e-9, sd, 1), 0.0)


def load_units(dataset: str, conditions: set[str] | None):
    path = RESULTS / "runs" / f"{dataset}_details.jsonl"
    units = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if conditions and r["condition"] not in conditions:
            continue
        # Whole-text units only: one section covering the whole post.
        if len(r["units"]) != 1 or not r["units"][0]["unit"].startswith("section"):
            continue
        u = r["units"][0]
        units.append({"author": r["author"], "idx": r["idx"], "condition": r["condition"], **u})
    return units


def fit_pairwise(X_list, y_list, l2: float = 1.0) -> np.ndarray:
    """Logistic regression on within-unit pairwise differences (no intercept)."""
    diffs, labels = [], []
    for X, y in zip(X_list, y_list):
        for i in range(len(y)):
            for j in range(len(y)):
                if i != j and abs(y[i] - y[j]) > 0.01:
                    diffs.append(X[i] - X[j])
                    labels.append(1.0 if y[i] > y[j] else 0.0)
    if not diffs:
        return np.zeros(len(TERMS))
    D, L = np.array(diffs), np.array(labels)
    w = np.zeros(D.shape[1])
    for _ in range(500):  # plain gradient descent; tiny problem
        p = 1 / (1 + np.exp(-D @ w))
        grad = D.T @ (p - L) / len(L) + l2 * w / len(L)
        w -= 0.5 * grad
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="blog")
    ap.add_argument("--conditions", default="", help="comma-separated; default all system conditions")
    args = ap.parse_args()
    conds = set(args.conditions.split(",")) if args.conditions else None

    units = load_units(args.dataset, conds)
    if not units:
        raise SystemExit("No whole-text units found. Run eval.run with system_doc or system_both first.")
    dev, _ = split_dev_test(load_wang(args.dataset, n_authors=None))
    authors = {a.id: a for a in dev}
    units = [u for u in units if u["author"] in authors]  # dev only

    from eval.judges import luar_embed

    cal = json.loads((RESULTS / f"calibration_{args.dataset}.json").read_text())
    thr = cal["luar"]["threshold"]
    refs = [[h.text for i, h in enumerate(authors[u["author"]].heldout) if i != u["idx"]][:8] for u in units]
    R = luar_embed(refs)
    flat = [c for u in units for c in u["candidates"]]
    Q = luar_embed([[c] for c in flat])
    k = 0
    for u, r in zip(units, R):
        n = len(u["candidates"])
        u["luar"] = (Q[k : k + n] @ r).tolist()
        k += n

    # Rescore candidates with the current scorer, so new terms can be evaluated on saved candidates.
    import os

    from eval.run import PERSONS

    os.environ["VOICE_HOME"] = str(PERSONS)
    from voice.config import get_settings

    get_settings.cache_clear()
    from voice.generate.compose import _style_emb_long
    from voice.retrieve.index import style_centroid
    from voice.score.style import StyleScorer
    from voice.store import PersonStore

    scorers: dict = {}
    for u in units:
        person = f"{args.dataset}_{u['author']}"
        if person not in scorers:
            st = PersonStore(person)
            scorers[person] = StyleScorer(st.load_profile(), st.load_chunks(), style_centroid(st))
        sc = scorers[person].score(u["candidates"], _style_emb_long(u["candidates"]))
        u["style"] = [x.as_dict() for x in sc]
    X_list = [_z(np.array([[s[t] for t in TERMS] for s in u["style"]], dtype=float)) for u in units]
    y_list = [np.array(u["luar"]) for u in units]
    ok_list = [np.array([not m for m in u["meaning"]]) for u in units]

    def pick(scores, ok):
        pool = np.where(ok)[0] if ok.any() else np.arange(len(scores))
        return pool[int(np.argmax(scores[pool]))]

    report = {"n_units": len(units), "n_candidates": len(flat)}
    report["oracle"] = float(np.mean([y.max() for y in y_list]))
    report["oracle_passing"] = float(np.mean([y[ok].max() if ok.any() else y.max() for y, ok in zip(y_list, ok_list)]))
    report["random"] = float(np.mean([y.mean() for y in y_list]))
    report["current"] = float(np.mean([y[u["chosen_idx"]] for y, u in zip(y_list, units)]))
    # Each term alone (sign: higher is better for similarities, lower for gaps/divergences).
    report["single_term"] = {}
    for j, t in enumerate(TERMS):
        sign = 1.0 if t in ("style_cos", "ngram_coverage") else -1.0
        report["single_term"][t] = float(np.mean([y[pick(sign * X[:, j], ok)]
                                                   for X, y, ok in zip(X_list, y_list, ok_list)]))
    report["current_pass_rate"] = float(np.mean([y[u["chosen_idx"]] >= thr for y, u in zip(y_list, units)]))

    # Per-term within-unit correlation with LUAR (sign tells whether the term helps).
    corr = {}
    for j, t in enumerate(TERMS):
        cs = [np.corrcoef(X[:, j], y)[0, 1] for X, y in zip(X_list, y_list)
              if X[:, j].std() > 1e-9 and y.std() > 1e-9]
        corr[t] = float(np.mean(cs)) if cs else 0.0
    report["term_within_unit_corr"] = corr

    # Leave-one-author-out learned weights.
    chosen_vals = []
    ids = sorted({u["author"] for u in units})
    for a in ids:
        tr = [i for i, u in enumerate(units) if u["author"] != a]
        te = [i for i, u in enumerate(units) if u["author"] == a]
        w = fit_pairwise([X_list[i] for i in tr], [y_list[i] for i in tr])
        for i in te:
            chosen_vals.append(y_list[i][pick(X_list[i] @ w, ok_list[i])])
    report["learned_loao"] = float(np.mean(chosen_vals))
    w_all = fit_pairwise(X_list, y_list)
    report["learned_weights_all"] = dict(zip(TERMS, np.round(w_all, 3).tolist()))

    out = RESULTS / f"tune_reranker_{args.dataset}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
