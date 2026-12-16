# AIHumanizer: personal voice rewriter

Rewrites text (often AI-drafted) so it reads like a specific person wrote it, using a profile built from
that person's own writing. Long-form first: essays, articles, reports, documents.

- Research: [`research/NOTES.md`](research/NOTES.md)
- Build plan and milestones: [`PLAN.md`](PLAN.md)

Status: milestone M1 (minimal prototype) code complete; evaluation harness (M0) partly run.

## Setup

```bash
uv sync
uv run python -m spacy download en_core_web_sm
```

The rewrite step calls an LLM API. The default is DeepSeek (cheap), which needs a key:

```bash
echo "DEEPSEEK_API_KEY=sk-..." > .env    # .env is gitignored
```

Writing you rewrite is sent to DeepSeek's servers. To use Claude instead, set `VOICE_PROVIDER=anthropic`
and run `ant auth login` (or set `ANTHROPIC_API_KEY`). A Claude Pro/Max subscription does **not**
include API access; the API is billed separately through the Claude Console.

Local models (style embeddings, NLI meaning check, LUAR judge) download from Hugging Face on first use
(about 1.5 GB in total).

## Use

```bash
uv run voice ingest me ~/Documents/essays --genre essay   # .docx .md .txt .pdf, files or folders
uv run voice profile me                                   # builds the profile (--no-holdout to use everything)
uv run voice index me                                     # embeds paragraphs and builds the sentence bank
uv run voice rewrite me draft.md -o draft.mine.md         # rewrite in your voice, with diagnostics
uv run voice rewrite me draft.md --sources                # also write a sources file (which sentence came from where)
uv run voice score me draft.md draft.mine.md               # how much each sounds like you, vs your own essays (local)
uv run voice save-edit me draft.mine.md draft.fixed.md    # your corrections become training pairs
uv run voice gaps me                                      # what your profile is missing
uv run voice train me                                     # ~5 min of short prompts that fill those gaps
uv run voice inspect me                                   # show the profile sheet
```

`voice score` compares a text with your own documents using the LUAR authorship model: each of your
documents is scored against the rest, which sets your normal range, and the text is placed in that
range. It also lists the biggest measurable gaps (commas, sentence length, overused phrases). The
rewriter never uses LUAR to pick candidates, so this is an independent check.

**Collage mode** rebuilds the draft from your own sentences instead of writing new prose. For each
point in the draft it finds sentences you wrote that do a similar job (by content and by sentence
shape), and the model swaps in the new content while changing as few of your words as it can. A
point nothing fits is written fresh. `--sources` writes `<output>.sources.md`, which marks every
sentence as verbatim, adapted (with the document it came from) or new, plus the share of your own
words. It works better the more writing you have imported.

Personal data lives in `~/.voice/` (outside the repo). Set `VOICE_HOME` to move it.

## Settings

Environment variables prefixed `VOICE_` (or a `.env` file), see `voice/config.py`. Useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `VOICE_N_CANDIDATES` | 3 | Candidates per paragraph (para mode) or section (doc mode) |
| `VOICE_MODE` | `collage` | `collage`: rebuild from your own sentences (needs `voice index`; falls back to `doc` without it); `para`: one paragraph at a time; `doc`: whole sections (~650 words) at a time with whole sample documents, free to re-paragraph; `both`: pool para and doc candidates. Also `voice rewrite --mode` |
| `VOICE_PROVIDER` | `deepseek` | `deepseek` or `anthropic` |
| `VOICE_MODEL_GENERATE` | provider default (`deepseek-flash` / `claude-opus-5-5`) | Model that writes candidates |
| `VOICE_MODEL_NEUTRALIZE`, `VOICE_MODEL_CHECK` | provider default | Planning and meaning-check models (e.g. `deepseek-v4-pro` for a stricter check) |
| `VOICE_EFFORT_CHECK` etc. | `none` / `low` | Reasoning effort per step; `none` = DeepSeek non-thinking mode |
| `VOICE_HOME` | `~/.voice` | Where person stores live |

## Evaluation

```bash
# Wang et al. (2025) data: download dataset_prepare from
# https://github.com/jaaack-wang/llms-implicit-writing-styles-imitation into eval/data/wang/
uv run python -m eval.calibrate --dataset ccat50 --n-authors 30   # judge thresholds on real writing
uv run python -m eval.run --dataset blog --n-authors 5 --per-author 1   # baselines + system (uses the API)
uv run pytest -q                    # unit tests
uv run pytest -q -m slow            # end-to-end with a fake LLM (downloads local models)
```
