"""Which detail of the few-shot baseline makes it beat the system's generation call?

Same drafts, same samples, one factor changed at a time; LUAR against the held-out posts.

    uv run python -m eval.prompt_ablation --dataset blog --split dev --n-authors 10 --per-author 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from eval.datasets import load_wang, split_dev_test
from eval.run import FEWSHOT_PROMPT, FEWSHOT_SYSTEM, PERSONS, RESULTS

FRAMED = """<writing_samples>
Whole pieces this person wrote (style reference only; content is irrelevant):
{samples}
</writing_samples>"""


def system_variants(person: str, draft: str) -> dict[str, tuple]:
    """The system's own lite+random call (seed 0), and its samples in the few-shot prompt."""
    from voice.generate.prompts import LITE_SYSTEM, document_exemplar_block, lite_section_request
    from voice.retrieve.select import Retriever
    from voice.store import PersonStore

    docs = Retriever.load(PersonStore(person)).select_documents(None, k=4, seed=0, policy="random",
                                                                 max_words_each=1500)
    plain = "\n\n".join(f"<sample>\n{t}\n</sample>" for t in docs)
    return {
        "system_lite": (LITE_SYSTEM + "\n\n" + document_exemplar_block(docs, []),
                        lite_section_request(draft, None)),
        "system_samples": (FEWSHOT_SYSTEM, FEWSHOT_PROMPT.format(samples=plain, draft=draft)),
    }


def variants(samples: list[str], draft: str) -> dict[str, tuple]:
    plain = "\n\n".join(f"<sample>\n{t}\n</sample>" for t in samples)
    framed = FRAMED.format(samples="\n\n".join(f'<sample n="{i}">\n{t}\n</sample>'
                                               for i, t in enumerate(samples, 1)))
    task = FEWSHOT_PROMPT.split("{samples}", 1)[1].format(draft=draft).strip()
    return {
        "fewshot": (FEWSHOT_SYSTEM, FEWSHOT_PROMPT.format(samples=plain, draft=draft)),
        "framed": (FEWSHOT_SYSTEM, framed + "\n\n" + task),
        "in_system": (FEWSHOT_SYSTEM + "\n\nHere are writing samples by one author:\n\n" + plain, task),
        "four": (FEWSHOT_SYSTEM, FEWSHOT_PROMPT.format(samples="\n\n".join(
            f"<sample>\n{t}\n</sample>" for t in samples[:4]), draft=draft)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="blog")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n-authors", type=int, default=10)
    ap.add_argument("--per-author", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only-system", action="store_true")
    args = ap.parse_args()
    os.environ["VOICE_HOME"] = str(PERSONS)
    from eval.judges import luar_embed
    from voice.generate.llm import get_llm

    dev, test = split_dev_test(load_wang(args.dataset, n_authors=None))
    authors = (dev if args.split == "dev" else test)[: args.n_authors]
    drafts = {}
    for line in open(RESULTS / "runs" / f"{args.dataset}.jsonl"):
        r = json.loads(line)
        if r["condition"] == "draft":
            drafts[(r["author"], r["idx"])] = r["text"]
    llm = get_llm()
    jobs = []
    for a in authors:
        for idx in range(args.per_author):
            rng = random.Random(f"{a.id}/{idx}")  # the samples eval.run gave the few-shot baseline
            samples = rng.sample(a.profile_texts, min(5, len(a.profile_texts)))
            vs = {} if args.only_system else variants(samples, drafts[(a.id, idx)])
            vs |= system_variants(f"{args.dataset}_{a.id}", drafts[(a.id, idx)])
            for name, (sys_, user) in vs.items():
                jobs.append((a, idx, name, sys_, user))

    def run(j):
        a, idx, name, sys_, user = j
        return a, idx, name, llm.text(sys_, user, step="generate")

    with ThreadPoolExecutor(args.workers) as ex:
        outs = list(ex.map(run, jobs))
    refs = [[h.text for i, h in enumerate(a.heldout) if i != idx][:8] for a, idx, _, _ in outs]
    R, Q = luar_embed(refs), luar_embed([[t] for *_, t in outs])
    res: dict[str, list] = {}
    for (_a, _idx, name, _t), r, q in zip(outs, R, Q):
        res.setdefault(name, []).append(float(q @ r))
    summary = {k: {"luar_mean": float(np.mean(v)), "n": len(v)} for k, v in res.items()}
    summary["cost"] = round(llm.usage.cost(), 3)
    (RESULTS / f"prompt_ablation_{args.dataset}_{args.split}{'_sys' if args.only_system else ''}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
