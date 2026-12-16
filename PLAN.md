# Personal Voice Rewriter: Build Plan

**Status:** M1 code complete (untested against the live API); M0 judges calibrated. See §12. Evidence and links for every claim are in [`research/NOTES.md`](research/NOTES.md).

**Decisions so far**
- **Use:** personal use. A non-commercial GitHub release is possible later (see §9).
- **First target genre:** long-form writing, meaning essays, articles and documents. Email and chat come later.
- **Stack:** Python end to end.
- **Hardware:** development on an Apple Silicon Mac (MLX/MPS, no CUDA).
- **Corpus size:** users import anything from a few thousand words to 100k+.
- **Thin corpora:** a **gap-filling trainer** asks the user for short targeted samples (§5).
- **API budget:** about $50–300 a month of API spend. The owner's Claude Pro plan does not include API access, so the API is billed separately.
- **Sub-genres:** must handle all long-form kinds (academic essays with citations, opinion pieces, reports, personal essays). Citation and quotation protection is in M1.

---

## 1. The idea in one paragraph

LLMs fail at impersonation in a measurable way: their writing is *too varied*. It has a higher type-token ratio (TTR), higher entropy, and too few repeats of the author's habitual word and grammar sequences. Authorship verifiers (n-gram tracing, LambdaG, LUAR, STAR) catch exactly that (Zeng & Nini 2026). Putting more examples in the prompt stops helping after 2–10 examples (Wang et al. 2025).

So the rewriter works in four steps:
1. Build an explicit, frequency-based profile of the person, including how they *structure* a document.
2. Generate several candidates that draw on the person's real snippets and on that profile.
3. Push and select candidates toward the person's *measured rates*, under a strict meaning check.
4. Where the corpus is thin, ask the person for targeted samples.

For people with enough writing, add a per-user fine-tune. That is where the evidence says fine-tuning beats prompting.

---

## 2. Recommended architecture

```mermaid
flowchart TD
    subgraph Import["Import (once per person, refreshable)"]
        A[Files: docx, md, txt, pdf, Google Docs export] --> B[Normalize and clean<br/>mark protected spans: quotes, citations, references, headings]
        B --> C[Segment<br/>document, section, paragraph, sentence; register label]
        C --> D[Split: profile set / held-out eval set]
        D --> E[Profile builder<br/>function words, POSNoise n-grams, char and word n-grams,<br/>punctuation, lengths, TTR, document-structure habits]
        D --> F[Phrase bank<br/>frequent n-grams tagged by purpose, rate per 1k words, position]
        D --> G[Retrieval index<br/>paragraph chunks + style embeddings + register/purpose metadata]
        E --> H[(Person store: SQLite + vectors)]
        F --> H
        G --> H
        D -. corpus 40k+ words .-> L[Per-user LoRA, MLX]
    end

    subgraph Trainer["Gap-filling trainer"]
        H --> T1[Gap detection<br/>missing purposes, structures, uncertain rates, logged misses]
        T1 --> T2[Targeted prompts<br/>rephrase, purpose, bridge, intro/conclusion, pick A/B]
        T2 --> T3[User writes short answers]
        T3 --> H
    end

    subgraph Rewrite["Rewrite (per request)"]
        I[Input document, often AI-drafted] --> J[Neutralize<br/>document plan: outline + claim checklist + protected spans]
        J --> J2[Restructure plan<br/>to the person's intro, paragraphing and conclusion habits]
        J2 --> K[Retrieve per paragraph<br/>exemplars by register/purpose, not topic;<br/>phrase slots; parallel pairs]
        H --> K
        K --> M1[API candidates<br/>N prompt variants per paragraph]
        K --> M2[Local candidates<br/>MLX model + n-gram bonus; LoRA in tier L]
        L --> M2
        M1 --> N[Profile edit pass<br/>nudge rates toward the person's targets]
        M2 --> N
        N --> O{Meaning gate<br/>bidirectional NLI + checklist + protected spans}
        O -- fail --> X[repair once or discard]
        O -- pass --> P[Score and rerank per paragraph<br/>then whole-document structure check]
        P --> Q[Output document + diagnostics]
        Q -. user edits .-> T3
    end
```

**Tiers by corpus size.** The pipeline is the same at every size; the tiers only turn candidate sources on.

| Tier | Corpus | What is added |
|---|---|---|
| S | under 10k words | API prompting. The trainer is recommended. |
| M | 10k–40k words | Tier S, plus the profile edit pass with a richer phrase bank. The profile statistics become reliable. |
| L | 40k words and up | Tier M, plus a per-user LoRA on an open 7–8B model with an n-gram logit bonus. Retrieval stays, since retrieval plus LoRA beats either one alone (OPPU). |

The boundaries are starting guesses, from StyleTunedLM's crossover at about 56k tokens (roughly 40k words). That study used Gutenberg long-form authors, which is close to our genre. Milestone M4 re-measures the crossover.

**Local-only mode** (a config switch from M1):
- Neutralizing, the claim checklist and phrase tagging run on a local MLX model.
- The API is used only for candidate generation, or not at all.
- Writing never leaves the machine unless the user chooses.

### Alternatives rejected
1. **Snippet stitching as the *only* generator (revised 2026-12-15).**
   - The original objections still hold for raw stitching: new content needs words the person never wrote, and joins between copied fragments show seams.
   - We now build a hybrid instead (collage mode, §12): whole sentences from the person's bank are retrieved by content and by skeleton (shape with topic words blanked), and the LLM swaps only the content words, Delete-Retrieve-Generate style (Li et al. 2018). Content that no sentence fits is written new and labelled as such.
   - It needs no phrase encoder or model internals; provenance is checked in code.
2. **kNN-LM decoding over a personal datastore.**
   - It needs hidden-state access and is about 8× slower.
   - It is documented to give *no* gain on open-ended generation.
   - There is no evidence for it at personal-corpus scale.
   - A cheap n-gram logit bonus covers the useful part on local models.
3. **Per-user LoRA for everyone from day one.**
   - With 4k–28k tokens, a per-author LoRA scores below few-shot prompting (StyleTunedLM).
   - Training a LoRA per user on a Mac is slow.
   - Reserved for tier L.
4. **HyperStyler or TinyStyler as main generators.** These are strong low-resource authorship transfer models, but they are trained on short Reddit sentences. Long-form documents are out of their training distribution. They stay only as optional *sentence-level* candidates, behind an evaluation gate (M3).

---

## 3. Data pipeline

### 3.1 Import formats
| Format | Priority | Notes |
|---|---|---|
| `.docx` | M1 | `python-docx`. Keep headings as structure; drop headers and footers. |
| `.md`, `.txt` | M1 | One document per file, or split on a separator. Strip YAML front matter. |
| `.pdf` | M1 | `pdfplumber`. Remove hyphenation at line ends, page numbers, and repeated headers. Warn on scanned PDFs (no OCR in v1). |
| Google Docs | M1 | Through the docx or txt export. |
| Paste box | UI (M5) | Plain text. |
| `.eml`/`.mbox`, Slack/Discord JSON | Later genres | Sent-only filtering, quote and signature stripping. Specified when email is added. |

Each document records:
- `source` (`imported` or `elicited`)
- `timestamp`
- `genre`: `essay`, `article`, `report`, `blog`, `academic`, `other`. Inferred, and the user can override it.

### 3.2 Cleaning and protected spans
- **Protected spans** are marked and **excluded from style statistics**:
  - block and inline quotations of other people
  - citations (`(Smith 2020)`, `[3]`, footnote markers)
  - reference lists and bibliographies
  - code, tables, URLs
  - headings, which are stored separately as structure

  The same span types in the *input* must survive the rewrite verbatim (§4.5).
- **Near-duplicate removal:** MinHash catches multiple drafts of the same essay. Keep the latest draft.
- **Keep the person's habits:** keep their typos, casing and quirks. Never spell-correct the corpus.
- **Privacy:** the corpus stays on the machine.

### 3.3 Segmentation
- spaCy `en_core_web_sm` provides sentences, part-of-speech (POS) tags and dependencies.
- Segmentation levels: document → section (by heading) → paragraph → sentence. Each paragraph records its **role** in the document:
  - `intro`
  - `body`
  - `conclusion`
  - `transition`

  The role comes from position plus a cheap LLM label, cached.
- The retrieval unit is the paragraph. Very short paragraphs are merged and very long ones split, aiming for about 60–250 words.
- Each chunk gets a **register** label (`formal`, `neutral`, `casual`). Heuristics come first: contraction rate, sentence length, first and second person. An LLM is the fallback.

### 3.4 Split
- Hold out 20% of documents (at least 3) **by time**, taking the latest. This gives an honest test set for evaluation and for user-facing "how close are we" diagnostics.
- The held-out set is never used for retrieval, the profile, or trainer gap detection.
- Elicited writing (§5) is never held out.

### 3.5 Profile schema (Pydantic, stored as JSON per person)

```python
class Dist(BaseModel):
    mean: float; sd: float; q10: float; q50: float; q90: float

class StructureProfile(BaseModel):            # long-form habits, rates over documents
    intro_style: dict[str, float]             # thesis_first / anecdote / question / context / quote / definition
    thesis_position: dict[str, float]         # first_sentence / end_of_intro / delayed / implicit
    conclusion_style: dict[str, float]        # restate / call_to_action / open_question / new_angle / none
    topic_sentence_rate: float                # share of body paragraphs that open with their main claim
    para_transition_style: dict[str, float]   # explicit_connective / echo_previous / none
    counterargument_rate: float               # per 1k words; and how it is introduced
    example_rate: float                       # "for example" / anecdote / data, per 1k words
    rhetorical_question_rate: float
    first_person_rate: float                  # I / we per 1k words
    heading_rate: float                       # headings per 1k words
    list_rate: float                          # bullet/numbered lists per 1k words
    paragraph_len_words: Dist
    paragraphs_per_section: Dist
    doc_len_words: Dist

class StyleProfile(BaseModel):
    person_id: str
    n_words: int
    n_docs: int
    tier: Literal["S", "M", "L"]
    by_genre: dict[str, "StyleProfile"] | None   # sub-profiles once a genre has >= 3k words

    # Lexical: what authorship research weights most
    function_word_rates: dict[str, float]   # per 1k tokens; closed-class list + top-150 most frequent words
    top_word_ngrams: dict[str, float]       # 2-5-grams per 1k tokens, min count 3
    char_ngram_rates: dict[str, float]      # 2-4-grams, top K
    posnoise_ngrams: dict[str, float]       # content words -> POS tag; 1-4-grams (LambdaG-style)
    contraction_rate: float
    spelling_variant: Literal["US", "UK", "mixed"]

    # Diversity: targets the "too varied" failure
    ttr_by_window: dict[int, float]         # MATTR at 50/100/250 tokens
    compression_ratio: float

    # Rhythm
    sentence_len: Dist
    sentence_len_sd_within_para: Dist       # burstiness of sentence length
    punctuation_rates: dict[str, float]     # , ; : — – ( ) " ' ! ? ... per 1k tokens
    para_openers: dict[str, float]          # first 1-3 tokens of body paragraphs

    structure: StructureProfile
    style_centroid: list[float]             # StyleDistance mean embedding (used for reranking only)
    stat_confidence: dict[str, tuple[float, float]]  # bootstrap 90% CI for key rates (feeds the trainer)
```

Elicited text counts at weight 0.5 in every rate above (configurable). §5.4 explains why.

### 3.6 Phrase bank with purpose tags

```python
class Phrase(BaseModel):
    text: str                       # "I'd argue", "to be fair", "In short,"
    purpose: list[PurposeTag]
    rate_per_1k: float              # the person's rate: a target, not a ceiling
    position: dict[str, float]      # sentence-initial / paragraph-initial / doc-final / medial
    roles: dict[str, float]         # rate within intro / body / conclusion paragraphs
    examples: list[str]             # 2-3 real sentences containing the phrase (chunk ids)
    signature_score: float          # log-odds vs background, informative Dirichlet prior
    source_mix: dict[str, int]      # count from imported vs elicited text
```

**Purpose tags for long-form (primary):**
- **Argument moves:** `thesis`, `topic_sentence`, `evidence_intro`, `example`, `quote_intro`, `counterargument`, `rebuttal`, `concession`, `conclusion`, `signposting` (e.g. "First, … Second, …").
- **Hyland interactional markers:** `hedge`, `booster`, `attitude`, `self_mention`, `engagement` (reader address, questions).
- **Transitions (coarse PDTB senses):** `contrast`, `cause`, `result`, `addition`, `restatement`, `temporal`, `condition`.

**Later genres:** `greeting`, `sign_off`, `thanks`, `apology`, `request`, `agreement`, `disagreement`, `filler`.

**How tags are assigned:**
1. **Lexicon pass.** Match against DiMLex-Eng connectives (PDTB senses) and a hedge/booster list assembled from the published hedge dictionary and Hyland's categories. If these are unavailable in machine-readable form, hand-curate about 300 entries in `data/lexicons/`.
2. **Position and role rules.** For example, a phrase that starts paragraphs in conclusion paragraphs is a `conclusion` candidate.
3. **LLM pass.** For the remaining frequent n-grams with high `signature_score`, an LLM classifies the purpose from 3 real contexts. Results are cached.

**Background corpus for `signature_score`:** `wordfreq` for single words. For multi-word phrases, the pooled n-grams of the evaluation authors in the same genre.

### 3.7 Retrieval index
- **Storage:** SQLite holds chunks, metadata and FTS5. A numpy `.npy` file holds embeddings, searched by brute-force cosine; switch to LanceDB only past about 50k chunks.
- **Embeddings:**
  - **StyleDistance** (for "sounds like").
  - **MiniLM**, used for de-duplication and for *down-weighting* topic overlap, not as the main key.
- **Metadata per chunk:** genre, register, paragraph role, length bucket, purpose tags present, timestamp, source.
- **Retrieval policy, per paragraph to generate.** Wang et al. found that topic-similar exemplars *hurt*, so topic is not the key.
  1. Filter to the target genre and register.
  2. Match the **paragraph role**: an intro paragraph gets the person's intros, a conclusion gets their conclusions.
  3. Cover the purposes the paragraph needs (from the document plan). If it contains a counterargument, include chunks with the person's `counterargument` and `concession` phrases.
  4. Prefer chunks close to the style centroid, kept diverse with maximal marginal relevance (MMR).
  5. Down-weight semantic similarity to the input.
  6. Use 4–6 exemplar paragraphs, plus up to 5 **parallel pairs** (neutral → personal) from the trainer and from the user's past edits, when they exist.

---

## 4. Rewrite pipeline

### 4.1 Neutralize: build a document plan (one LLM call, structured JSON)
- `outline`: sections → paragraphs → atomic claims, in order. Each paragraph carries a role and the purposes it needs.
- `protected_spans[]`: quotes, citations, numbers, dates, named entities, headings the user wants kept. These must survive verbatim.
- `neutral_text` for each paragraph: a plain paraphrase with the AI style removed. That means no "Moreover", no rule-of-three lists, no "In conclusion, …" summary closers, no em-dash flourishes.
- `target_genre`, `target_register`, `target_length`. The length defaults to the input's length; the user can pin it.

This step strips the AI's argument shape before restyling (the STYLL/TinyStyler idea). It addresses risk 4 and produces the checklist for risk 5.

### 4.2 Restructure the plan (one LLM call)
Reshape the outline to the person's `StructureProfile`, **without adding or removing claims**:
- intro style and thesis placement
- paragraph sizes from the person's distribution
- whether body paragraphs lead with topic sentences
- how counterarguments are placed
- conclusion style
- heading and list use

Claims may be regrouped across paragraphs. Claim IDs are tracked so the meaning check still works. This is the main defence against "AI essay shape surviving word-level edits".

### 4.3 Generate candidates, paragraph by paragraph
**API source (default).** N = 3–5 prompt variants per paragraph, run in parallel. Variants differ in exemplar subset and order, and in which phrase options are offered. Diversity comes from the prompts, not from temperature, because not all APIs expose sampling controls. Each prompt contains:
1. A **profile sheet** in plain language, rendered from the numbers. For example: "Body paragraphs: median 120 words, usually open with the claim. Sentences: median 19 words, high variation. Uses '—' about 3× per 1k words, rarely semicolons. Hedges with 'I think' / 'probably'; never 'arguably'. Uses 'I' freely."
2. **Exemplar paragraphs with the same role.** These are labelled "examples of how this person writes; do not reuse their content".
3. **Parallel pairs**, if any exist: "how this person rewrites plain text".
4. **Phrase options per needed purpose, with rate guidance.** For example: "at most one hedge in this paragraph".
5. **Context:** the previous *chosen* output paragraph and the plan for this paragraph and the next one, for coherence.
6. This paragraph's claims and neutral text.

**Local sources (M3, and M4 for tier L):**
- An MLX 7–8B instruct model runs the same prompt, plus an **n-gram logit bonus** through `mlx-lm` `logits_processors`. When the last 1–3 tokens match a prefix in the person's n-gram table, it adds `β · log(1 + rate)` to that phrase's continuations. β is small, tuned in M3, and gated on match counts.
- In tier L the model is the person's LoRA.
- HyperStyler and TinyStyler are optional sentence-level candidates, used only if M3 shows they help on long-form text.

### 4.4 Profile edit pass (M2)
- **Measure** each candidate's features against the person's targets, scaled to its length. For short spans, use expected counts with Poisson tolerance.
- **Fix with one targeted LLM edit** that lists the 3–5 biggest gaps in plain words. For example: "3 semicolons (expected 0); sentences too uniform; opens with 'Furthermore' (person never does; prefers 'And' or 'Also')."
- **Deterministic fixes where safe:** contractions, dash style, swapping a connective for one of the person's phrases with the same purpose and position, US/UK spelling.
- **Never** push a signature phrase above the person's rate (risk 3).

### 4.5 Meaning gate (hard filter)
A candidate passes only if all three hold:
1. **Bidirectional NLI entailment** between the neutral text and the candidate, per paragraph. Use a DeBERTa-v3 NLI cross-encoder; the threshold is calibrated on human paraphrase pairs. MIS is used as well in evaluation (fine for personal use; see §9).
2. **Every claim ID assigned to the paragraph is covered.** An LLM checklist returns JSON.
3. **Every protected span is present verbatim**, checked by string matching with normalization.

A failing candidate gets one repair call naming what is missing. If it still fails, it is discarded.

### 4.6 Score and rerank
Score each paragraph's gated candidates. All terms are z-normalized per request:

```
score =  w1 · cos(StyleDistance(c), person_centroid)
       − w2 · JSD(function_word_dist(c), person)          # length-aware
       − w3 · JSD(posnoise_ngram_dist(c), person)
       + w4 · ngram_tracing_coverage(c, person_ngrams)
       − w5 · |TTR(c) − person_TTR_at_len|
       − w6 · Σ_purpose max(0, rate_c / rate_person − 1.5)  # caricature penalty
       − w7 · max(0, longest_copied_span(c) − 8 tokens)     # verbatim copy penalty
       − w8 · |sent_len_sd(c) − person_sd|
```

**Whole-document check after assembly:**
- paragraph-length distribution vs the person's
- intro and conclusion style match
- total phrase rates across the document, since the caricature penalty must hold at document level too

If a check fails, re-pick among the top-2 candidates of the paragraphs responsible.

**Avoiding Goodhart (tuning to the metric instead of the goal):**
- Weights start equal and are tuned in M2 on *dev* authors against the evaluation judges. Results are reported on separate *test* authors.
- LUAR and LambdaG are never part of the reranking score.

**Output:** the document, plus diagnostics (biggest remaining gaps and the meaning-check results) so the user sees *why*. The user can also **edit the output**; edits are saved as parallel pairs (§5.3, type 6).

---

## 5. Gap-filling trainer

### 5.1 Why
Some corpora are too small, and some never show a purpose the rewriter needs. Someone's essays may never contain a counterargument or a rhetorical question, for example. Rather than letting the LLM fall back on generic phrasing for those moves, ask the person for a few targeted samples.

This is **our design hypothesis, not a tested method**. We found no study of targeted elicitation for authorship imitation (see NOTES). Related evidence:
- Pseudo-parallel neutral→style pairs drive STYLL, TinyStyler and ASTRAPOP.
- Baumler et al. 2026 studies people post-editing LLM drafts toward their own voice.

M2b tests the hypothesis with a control condition.

### 5.2 Gap detection (`voice/trainer/gaps.py`)
| Gap type | Signal |
|---|---|
| Missing purpose | A long-form purpose tag with fewer than 3 occurrences in the profile set |
| Missing structure | Fewer than 3 documents showing any intro or conclusion style; no counterargument paragraphs |
| Uncertain statistics | Bootstrap 90% CI on key function-word and punctuation rates wider than ±50% of the rate. The remedy is *general* free writing, not targeted prompts |
| Logged misses | A rewrite needed a purpose the phrase bank lacked, or the same diagnostic gap persisted across 3+ rewrites |

Gaps are ranked by **how often long-form rewrites need that purpose**, multiplied by **how little data we have for it**. The need comes from a default essay prior, updated from the user's own rewrite history.

### 5.3 Prompt types (`voice/trainer/prompts.py`)
Topics come from subjects the user already writes about, so answering feels natural.

| # | Type | Example | Data produced |
|---|---|---|---|
| 1 | Rephrase | "Plain version: *'This policy has costs that its supporters don't mention.'* Write it the way you would." | **Parallel pair** (neutral → personal). The most valuable type: it is exactly the transformation the rewriter performs |
| 2 | Purpose | "In 1–3 sentences, push back on this claim: …" | Fills a missing purpose tag |
| 3 | Bridge | "Your last paragraph argued X; the next argues Y. Write the sentence that connects them." | Transition samples |
| 4 | Structure | "Write the first two sentences of an essay arguing Z." / "…the last two." | Intro and conclusion samples |
| 5 | Pick | "Which of these two sounds more like you?" (two of the system's own candidates) | **Preference pair**, used for per-user reranker weights and later DPO |
| 6 | Edit feedback | The user corrects a rewrite's output | **Post-edit parallel pair**. The most natural signal, and captured passively |

**A session:** run with `voice train`, 5–10 prompts, about 5 minutes. It shows the gap summary first ("we have no examples of how you introduce a counterargument"), then shows what changed in the profile afterwards.

### 5.4 How elicited data is used
- **Storage:**
  - Elicited answers are stored as documents with `source="elicited"`.
  - Types 1 and 6 are also stored as `ParallelPair(neutral, personal, purpose, prompt_type, created_at)`.
  - Type 5 is stored as `PreferencePair(chosen, rejected, context)`.
- **Down-weighting:** elicited text counts at **0.5 weight** in frequency statistics, because writing on demand can be self-conscious ("performed"). It counts fully for phrase-bank coverage and as exemplars for the purposes it fills.
- **Parallel pairs** go into the generation prompt (§4.3 item 3). In tier L they become supervised fine-tuning data for the LoRA.
- **Preference pairs** tune per-user rerank weights (M2b) and feed DPO (M5).
- Elicited text is **never** used as held-out test data.

### 5.5 How the trainer is evaluated
- **Simulated elicitation** on the evaluation authors:
  1. Generate prompts from each author's gaps, computed on a subsampled corpus.
  2. "Answer" each prompt with that author's best-matching real sentence or paragraph from a **reserve pool**. The reserve pool is separate from the held-out set.
  3. For rephrase pairs, the neutral side is an LLM neutralization of the real answer.
- **Three conditions with an equal word budget:**
  - (a) no extra data
  - (b) targeted elicitation of N words
  - (c) N words of *random* extra writing by the same author

  Condition (c) is the control. If targeting doesn't beat "just give us more writing", the trainer simplifies to a free-writing prompt.
- **Simulation bias:** simulated answers are *more* natural than real elicited writing. So the real test is dogfooding on the owner's own essays: compare the held-out pass rate before and after a few sessions.

---

## 6. Evaluation

### 6.1 Datasets (long-form first)
| Dataset | Use | Notes |
|---|---|---|
| **Project Gutenberg authors** | Tier S/M/L experiments, LoRA crossover (same setting as StyleTunedLM) | Public domain, large per-author corpora. Author sample still to be chosen: about 30 authors, essayists and non-fiction preferred over novelists |
| **CCAT50** (Reuters news, in Wang et al. splits) | Formal long-form; comparable to published LLM-imitation baselines | CC BY 4.0 |
| **Blog** (Wang et al. splits + Blog Authorship Corpus, posts ≥ 300 words only) | Informal long-form, the hardest case | Non-commercial; fine for personal use |
| PAN 2020–21 fanfiction | Optional, cross-topic long-form | Zenodo, access restricted |
| IvyPanda / EssayForum student essays (Jemama & Kumar) | Optional, essay genre | Access and licence UNVERIFIED |
| **Owner's own essays** | Dogfooding, human check, trainer test | Private, local |
| Enron (Wang et al. splits) | Optional check when email is added | — |

### 6.2 Protocol
- **Per author:**
  - Profile and retrieval set: the earliest 70% of texts.
  - Reserve pool: 10%, used only by the trainer simulation.
  - Held-out set: the latest 20%. Never seen by the system (the SeenRef rule).
- **Inputs:** for each held-out text, an LLM-generated "AI draft" of the same content (from a summary of the held-out text). The system rewrites it as the author, so the output can be compared against the real text on the same content.
- **Author splits:** dev authors are used for tuning, test authors for reporting.
- **Reporting:** results are broken down by dataset (formal vs informal) and by corpus-size tier. Authors' profile sets are subsampled to 3k / 10k / 30k / 100k words.
- **Baselines:**
  1. The raw AI draft.
  2. Zero-shot "write like this person".
  3. 5-shot random exemplars (the Wang et al. setup).
  4. Ablations of each component.

### 6.3 Metrics
| Metric | Definition | Target |
|---|---|---|
| **AV pass rate, LUAR** (primary) | Share of outputs whose LUAR similarity to the author's held-out episode clears the equal-error-rate threshold, calibrated on real same-author and different-author pairs. Long texts are split into ≤512-token chunks that form an episode | ↑ |
| **AV pass rate, LambdaG** | Share with log-likelihood ratio > 0 vs impostors (R `idiolect`). Works better on longer texts, which suits long-form | ↑ |
| Indistinguishability AUC | LUAR-score AUC between real held-out texts and our outputs | → 0.5 |
| Meaning pass rate | §4.5 gate, plus MIS and SBERT for comparability with papers | ↑ |
| Function-word JSD; POSNoise n-gram JSD | vs held-out texts | ↓ |
| n-gram tracing coverage gap; TTR/compression gap | vs held-out texts at equal length | → 0 |
| **Structure gap** | Distance between paragraph-length distributions + intro/conclusion style agreement, vs held-out texts | ↓ |
| Signature-phrase rate ratio | Output rate / corpus rate, per purpose, at document level | within 0.5–1.5 |
| Verbatim copy rate | Share of outputs with an 8+-token span copied from the corpus | < 5% |
| AI-detector score | One open detector; reported, never optimized | info |
| Cost and latency | Per 1,000-word document | ↓ |

**Human check, before M2:** 3 people who know the owner's writing judge real-vs-rewrite pairs on 20 essay excerpts. Their verdicts are compared with LUAR's. Agreement between people and LUAR in the literature is only about 0.24, so this calibrates how far to trust small automatic differences.

---

## 7. Milestones

Every milestone ends with an evaluation run on the fixed test-author set. Results go to `eval/results/<milestone>.json` with a short report.

| # | Milestone | Deliverables | Success criterion |
|---|---|---|---|
| **M0** | Evaluation harness + baselines | Loaders (Gutenberg sample, CCAT50, Blog), time-based split with reserve pool, judges (LUAR-MUD, StyleDistance, NLI, MIS, LambdaG via R), equal-error-rate calibration, baselines 1–3 | (a) Thresholds calibrated for LUAR and StyleDistance on real pairs. (b) The 5-shot baseline reproduces Wang et al.'s *direction*: Blog pass rate ≥ 20 points below CCAT50. (c) A baseline run on 60 test authors costs < $20 |
| **M1** | **Minimal prototype**: retrieval + few-shot prompting + reranking with AV and style scores | `voice ingest` (docx/md/txt/pdf), `voice profile` v0 (lexical + rhythm + basic structure), retrieval index, neutralize → document plan, per-paragraph generation with N=3 variants, meaning gate, StyleDistance rerank, `voice rewrite`, which saves the user's edits as parallel pairs; local-only config switch; `ParallelPair` in the schema | On 60 test authors: LUAR pass rate ≥ 5-shot-random baseline **+10 points**. Meaning pass rate **≥ 90%**. Copy rate < 5%. Cost ≤ $0.15 and ≤ 90 s per 1,000-word document |
| **M2** | Structure-aware rewriting + full scorer | Full `StructureProfile`, restructure step (§4.2), phrase bank with long-form purpose tags, profile edit pass, full §4.6 score with tuned weights, document-level check, diagnostics, human check | vs M1: structure gap **−30%**, function-word JSD **−25%**, LambdaG pass rate **+10 points**. Signature-phrase ratio within 0.5–1.5 for ≥ 90% of documents. Meaning pass rate stays ≥ 90% |
| **M2b** | **Gap-filling trainer** | Gap detection, 6 prompt types, `voice train` session, elicited-data weighting, use of parallel and preference pairs, simulation harness | On authors subsampled to 3k words: 20 simulated elicited answers raise the LUAR or LambdaG pass rate **≥ 5 points** over no extra data, **and** targeted elicitation ≥ random extra writing of the same word count. Plus the owner dogfoods 3 sessions and reports the before/after held-out pass rate |
| **M3** | Local candidate source | MLX 7–8B instruct with n-gram logit bonus (β tuned); optional sentence-level HyperStyler/TinyStyler test | Blog (informal) test authors: LUAR pass rate **+5 points** over M2b with no loss of meaning. Local path ≤ 3 min per 1,000 words on the dev Mac |
| **M4** | Tier L: per-user LoRA | MLX LoRA recipe (4-bit 7–8B base) trained on the profile set plus parallel pairs; automatic tier switch; crossover study at 10k/30k/60k/100k words on Gutenberg authors | On authors with ≥ 40k words: pass rate **+10 points** over M3. The measured crossover is written back into the tier thresholds. Training ≤ 2 h per user on the dev Mac |
| **M5** | Preference tuning + polish | DPO on the LoRA model using trainer type-5 picks and system-ranked pairs, checked by a *held-out* judge (STAR or a trained classifier); simple local web UI | DPO beats M4 on the held-out judge with no regression in LUAR or meaning. UI covers import → profile view → train → rewrite with diagnostics |

### M1 in detail (so building can start next session)

```
AIHumanizer/
  pyproject.toml              # uv; python 3.12
  voice/
    config.py                 # pydantic-settings: API keys, models per step, N, local_only, paths
    ingest/
      loaders.py              # docx / md / txt / pdf -> Document (headings kept as structure)
      clean.py                # protected-span marking, de-dup of drafts
      segment.py              # spaCy; doc > section > paragraph > sentence; role + register labels
    profile/
      features.py             # function words, n-grams, POSNoise, punctuation, lengths, TTR, CIs
      structure.py            # StructureProfile (v0 in M1: paragraph lengths, intro/conclusion style)
      build.py                # StyleProfile; render_profile_sheet()
      schema.py               # Document, Chunk, StyleProfile, Phrase, ParallelPair, PreferencePair
    retrieve/
      index.py                # SQLite + npy (StyleDistance, MiniLM)
      select.py               # genre/register/role filter, purpose coverage, MMR, anti-topic
    generate/
      neutralize.py           # document plan JSON
      prompts.py              # prompt templates + variant builder
      llm.py                  # provider wrapper (Anthropic default, OpenAI optional, MLX local)
      compose.py              # per-paragraph loop with previous-paragraph context
    score/
      meaning.py              # bidirectional NLI, claim checklist, protected-span check
      style.py                # StyleDistance cosine, JSD, copy span, TTR gap
      rerank.py
    trainer/                  # M2b (only schema hooks in M1)
      gaps.py  prompts.py  session.py
    cli.py                    # typer: ingest, profile, rewrite, inspect, (train in M2b)
  eval/
    datasets.py               # Gutenberg sample, CCAT50, Blog; split with reserve pool
    judges.py                 # LUAR (episode chunking), StyleDistance, NLI, MIS, LambdaG bridge
    lambdag.R                 # idiolect wrapper, called via subprocess
    calibrate.py              # equal-error-rate thresholds
    simulate_trainer.py       # M2b
    run.py                    # baselines + system -> eval/results/*.json
  data/lexicons/              # function words, hedges/boosters, connectives, argument-move cues
  tests/
```

**M1 build order:**
1. `eval/datasets.py`: CCAT50 and Blog from Wang et al.'s splits, plus a small Gutenberg sample.
2. `profile/features.py`, tested against hand counts.
3. `eval/judges.py` and `calibrate.py`.
4. Baselines (completes M0).
5. Ingest → retrieve → neutralize → compose → meaning gate → rerank.
6. Edit capture in `voice rewrite`.
7. M1 evaluation run.

Before writing `generate/llm.py`, check the current Anthropic API (model IDs, prompt caching, whether sampling parameters exist) with the claude-api reference.

---

## 8. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Language and environment | Python 3.12, `uv`, `ruff`, `pytest` | Owner preference; all research tooling is Python |
| CLI / config / schemas | Typer, pydantic v2, pydantic-settings | Simple, typed |
| Document parsing | `python-docx`, `pdfplumber`, `python-frontmatter` | Long-form imports |
| NLP | spaCy (`en_core_web_sm`, `_trf` later if needed), `wordfreq` | Segmentation, POS for POSNoise, background frequencies |
| Embeddings and judges | `sentence-transformers` + HF `transformers` on PyTorch MPS: StyleDistance (MIT), MiniLM, LUAR-MUD (Apache-2.0), DeBERTa-v3 NLI, MIS (evaluation) | Run locally on Apple Silicon |
| Grammar-based authorship verification | R + CRAN `idiolect` (GPL), via subprocess | Reference LambdaG and n-gram tracing |
| Storage | SQLite (+FTS5) + numpy; LanceDB if > ~50k chunks | Local, private, zero ops |
| API LLM | Anthropic Claude by default (prompt caching for the profile sheet and exemplars); OpenAI pluggable. Small model for neutralize/checklist/tagging, strong model for generation | Good at constrained rewriting; caching cuts repeat cost |
| Local LLM / LoRA | `mlx-lm` (generation with `logits_processors`, LoRA), 4-bit 7–8B instruct (Qwen or Llama family) | Native Apple Silicon |
| Evaluation tracking | JSON results + markdown reports | Enough for now |

---

## 9. Licensing and sharing

- **Now (personal use):** everything in the plan is fine, including MIS (licensed non-commercial), LambdaG/`idiolect` (GPL), STAR (no licence stated), and the research-only datasets (Blog, Wang et al. data).
- **If the code is released on GitHub (non-commercial):**
  - Release our code under MIT or Apache-2.0.
  - Never commit datasets, model weights, or the LIWC dictionary bundled in Wang et al.'s repo. Loaders download from the original sources.
  - `idiolect` is installed by the user from CRAN and called as a subprocess, never vendored.
  - MIS and STAR are opt-in "research evaluation" extras, not defaults. The default meaning checker is the permissively licensed NLI model.
  - Users bring their own API keys. The README says writing sent to an API goes to that provider and points to local-only mode.
  - The README frames the tool as rewriting into *your own* voice.
- **If it were ever commercialized:**
  - Drop MIS.
  - Re-check whether evaluating on non-commercial datasets is allowed.
  - Check the base-model licence (Llama/Gemma terms vs Apache-2.0 Qwen).
  - Check the API terms on training with outputs (affects M5 DPO).
  - Privacy obligations would apply if other people's writing were hosted.

---

## 10. Risks and mitigations

| # | Risk | Mitigation |
|---|---|---|
| 1 | **Coverage:** new content needs words the person never wrote | The LLM generates fluent text for any content. The corpus shapes *how* things are said: function words, rhythm, phrases, structure. The trainer fills missing purposes. No snippet stitching |
| 2 | **Grammar at the seams** | No joining of fragments. Phrases are offered as options for the LLM to work in. Deterministic swaps only within the same purpose and position |
| 3 | **Caricature** from overusing signature phrases | Targets are rates, not maximums. Caricature penalty above 1.5× at paragraph *and* document level. "At most k" guidance in prompts. Ratio tracked as a metric |
| 4 | **AI structure survives** word-level rewrites | Neutralize into a plan, then **restructure** it to the person's structure profile, then generate per paragraph. Structure gap is an M2 criterion |
| 5 | **Meaning drift**, worse over long documents | Claim IDs tracked through restructuring. Per-paragraph NLI + checklist + protected-span gate, with one repair try. Meaning pass rate is a criterion in every milestone |
| 6 | **Small vs large corpora** | Tiers S/M/L. Poisson tolerances and shrinkage toward a genre prior for small corpora. Trainer for tier S. LoRA only in tier L, with the crossover re-measured in M4 |
| 7 | **Goodhart on the judge** | Reranker (StyleDistance + features) ≠ evaluation judges (LUAR, LambdaG, held-out STAR or a trained classifier). Dev and test authors split. Human check |
| 8 | **Verbatim copying** of the corpus | Copy penalty for spans > 8 tokens, copy-rate metric, "don't reuse content" labels, topic down-weighting in retrieval |
| 9 | **Long-document coherence** when generating per paragraph | Previous chosen paragraph and plan passed forward. Document-level check with re-picking. A cohesion check (repeated openers, broken references) in diagnostics |
| 10 | **Elicited text is "performed", not natural** | 0.5 weight in statistics, preference for passive edit capture, track whether elicitation-heavy profiles score worse on held-out natural text, random-writing control in M2b |
| 11 | **Mixed genres** in one corpus (academic vs blog vs personal essay) | Per-genre sub-profiles, genre-filtered retrieval, user picks the target genre |
| 12 | **API limits** (no temperature or logit control on some providers) | Diversity from prompt variants. Word-choice steering through the prompt, editing and reranking. Logit-level steering only on local models |

---

## 11. Open questions

1. **API budget per month.** Decided: about $50–300. Levers: N variants per paragraph, model per step, prompt caching, local-only mode. M1 targets ≤ $0.15 per 1,000-word document (estimate, to be measured).
2. **Sub-genre.** Decided: all long-form kinds must work. The Gutenberg sample should mix essayists, journalists and academic prose.
3. **Should the user see and edit their profile** (e.g. pin "never use semicolons")? Cheap to add, and it helps caricature control. Suggested for M2.
4. **Interactive choice:** show the top 2 candidates per paragraph or just one? Showing 2 produces preference pairs for free (trainer type 5).
5. **Does targeted elicitation beat simply writing more?** Answered by M2b.
6. **Where is the LoRA crossover for non-fiction essays?** Answered by M4.
7. **Non-English writing?** Out of scope for v1.

---

## 12. Build log

### 2026-12-14: M1 code and first M0 results

**Built** (`voice/`):
- **Import:** docx, md, txt and pdf loaders; reference-section detection; protected spans (quotations, citations, URLs, footnotes); draft de-duplication.
- **Profile:** paragraph roles and register; time-based held-out split; the feature extractor (function words, word, POSNoise and character n-grams, punctuation, sentence rhythm, MATTR, compression); the profile with bootstrap confidence intervals; the plain-language profile sheet.
- **Retrieval:** StyleDistance and MiniLM index; selection by role, typicality, diversity (MMR) and an anti-topic term.
- **Generation:** a Claude wrapper (structured outputs, prompt caching, server-side refusal fallback, cost accounting); neutralize-to-plan; per-paragraph candidates with exemplar sets fixed per variant so prompts cache.
- **Checks and ranking:** meaning gate (bidirectional NLI + LLM claim check + must-keep strings) with one repair attempt; style scorer and reranker.
- **Edits:** `save-edit` stores post-edit pairs.
- **CLI:** `ingest`, `profile`, `index`, `rewrite`, `save-edit`, `inspect`.

Deviations from §3.7 and §8: the store is plain JSONL/JSON plus numpy files (no SQLite yet). Word n-grams run 2–4, not 2–5.

**Tests:** unit tests, plus an end-to-end rewrite with a fake LLM. In that run the reranker correctly rejects an AI-flavoured candidate ("Moreover … — crucial").

**M0 calibration** (30 authors per dataset; `eval/results/calibration_*.json`). The figure is the author-separation AUC: how reliably each measure tells a text's own author from a different author.

| Measure | CCAT50 (news) | Blog |
|---|---|---|
| LUAR (evaluation judge; unseen held-out references) | 0.94 (EER 0.11) | 0.88 (EER 0.20) |
| StyleDistance (reranker term) | 0.59 | 0.74 |
| n-gram coverage | 0.97 | 0.73 |
| POSNoise JSD | 0.76 | 0.64 |
| Punctuation gap | 0.58 | 0.64 |
| Function-word JSD | 0.67 | 0.57 |
| TTR gap | 0.57 | 0.54 |

Human ceiling: the real held-out blog posts pass the LUAR threshold 70% of the time (10 authors × 2 posts). Expect system pass rates to be read against that ceiling, not 100%.

**What it means:**
- StyleDistance alone is a weak author signal, especially on formal text.
- n-gram coverage, the habitual-repetition signal from Zeng & Nini, is the strongest of our own features. On news that may partly reflect each reporter's topic beat.
- The reranker weights were reset from this table (`voice/score/style.py`). M2 tunes them properly.

**Provider change (same day):** the default provider is now DeepSeek (`deepseek-flash`), which the owner has credits for. Claude is still available with `VOICE_PROVIDER=anthropic`.
- DeepSeek has only an unenforced JSON mode, so structured replies are validated in code and retried.
- Its non-thinking mode accepts temperature, which now varies across candidates.
- The claim check uses thinking mode at low effort.
- Privacy: rewritten text goes to DeepSeek's servers.

**Blocked on:**
- A `DEEPSEEK_API_KEY` for the M0 baselines and the M1 evaluation run.
- Estimated cost on deepseek-flash: under $0.01 per 500-word document (my estimate from list prices, not measured).

### 2026-12-14: first live results (DeepSeek, 10 blog authors × 2 posts, $0.30 for the run)

| Condition | LUAR pass rate | LUAR mean | Meaning pass (NLI ≥ 0.5) |
|---|---|---|---|
| Real post (ceiling) | 70% | 0.77 | n/a |
| Plain 5-example prompting | 10% | 0.58 | 65% |
| System (M1) | 0% | 0.52 | 85% |
| AI draft | 0% | 0.47 | n/a |

**Bugs found and fixed before this run:**
- The NLI meaning check took a minimum over sentences, so it failed almost every candidate. It now uses whole-paragraph entailment, or the sentence-window mean for long texts.
- The prompt included a plain paraphrase, which the model copied. It now gets claims only.

**Reading:**
- The system keeps meaning better than plain prompting (85% vs 65%).
- It moves style only half as far: the LUAR gain over the draft is +0.05, against +0.11 for plain prompting, and it beats plain prompting on 7 of 20 posts.
- The M1 success criterion (+10 points over 5-shot) is **not met**.

**Likely causes, and the next experiments:**
1. Rewriting paragraph by paragraph loses document-level voice. Plain prompting sees five whole posts and writes the whole document at once. Next: add a whole-document candidate source and gate it per paragraph.
2. The draft's paragraph structure is kept. Next: the M2 restructure step.
3. The reranker and gate may favour conservative candidates. Next: tune the weights on dev authors, and log which candidate wins and why.

### 2026-12-14: fixes from the owner's first test, and the trainer (M2b, first version)

**Owner feedback:** too many very short sentences, some odd word choices, and GPTZero flagged the output as 100% AI.

**Fixes:**
- **Header lines.** Essay header lines and unstyled titles (name, professor, course, date) were being counted as 1–5-word sentences: 22 of 61 "paragraphs". Short lines with no sentence-ending punctuation are now plain level-0 headings, kept verbatim and excluded from statistics. Effect on the owner's profile: median sentence 16 → 21 words.
- **Holdout size.** Small corpora (under 10 documents) now hold out 1 document instead of 3. `voice profile --no-holdout` uses everything. The choice is remembered in `meta.json`.
- **Temperature.** DeepSeek candidate temperatures lowered from 0.8–1.2 to 0.6–0.9, to address the odd word choices.
- **Detectors.** Detector scores stay out of the objective, as the plan already said.

**Trainer** (`voice/trainer/`, commands `voice gaps` and `voice train`):
- **Gap finder.** A cue lexicon covers 12 purposes, after Hyland's categories and PDTB connectives. The finder also flags openings and conclusions seen fewer than 3 times, and too little writing (under 20k words) or uncertain rates (from the bootstrap confidence intervals).
- **Prompts.** Six types: rephrase, purpose, bridge, structure, pick and free writing. DeepSeek writes them on the person's own topics, about $0.001 per session; built-in templates are the offline fallback.
- **Storage.** Answers are saved immediately: elicited documents with explicit paragraph roles, at 0.5 weight; rephrase answers as ParallelPairs; picks as PreferencePairs, with any note kept.
- **After a session** the profile and index are rebuilt, and the trainer reports which gaps closed.
- **Use in rewrites.** Each candidate variant now sees a different sample of all the person's parallel pairs.

**Not built yet:**
- The M2b evaluation: simulated elicitation with a random-extra-writing control (`eval/simulate_trainer.py`).
- Logging rewrite-time misses as gaps.
- The full M2 phrase bank with LLM purpose tagging.

### 2026-12-15: overnight measurements, and collage mode

**Findings (blog dev, 10 authors × 2 posts):**
- **Whitespace artifact.** The blog texts contain runs of spaces left over from flattened paragraph breaks. LUAR keys on them: 35% of few-shot outputs copied them, system outputs never did. LUAR input is now whitespace-normalized (`voice/luar.py:normalize_ws`) and the judge was recalibrated (threshold 0.709, AUC 0.874).
- **Normalized LUAR:** human 0.761, few-shot 0.600 (meaning pass 60%), system_doc 0.560 (90%), doc + random samples 0.568 (95%), para 0.551 (100%), draft 0.506.
- **Reranking is a dead end.** Oracle pick 0.526, random pick 0.480, current reranker 0.468, learned weights 0.473. Candidates are already about 0.47 before selection: the loss is in generation.
- **The samples are the main factor.** Prompt ablation: few-shot variants 0.53–0.57 whatever the framing; putting the system's own samples into the few-shot prompt drops it to 0.51.
- **Trainer (M2b) unmet.** Simulated elicitation: base 0.503, targeted 0.499, random extra writing 0.495 (rerun SD 0.05). Elicited fragments chosen as document samples had made it worse (−0.015); they are now excluded from document samples.

**Collage mode** (`voice/collage/`, `voice rewrite --mode collage --sources`):
- **Bank.** Every sentence (4–60 words, no quotes or citations) of the profile documents, with position, paragraph role, purpose tags and a skeleton (topic words → [N]/[A]/[V] via spaCy and wordfreq). Text and skeleton embeddings. Built by `voice index` and profile rebuilds.
- **Retrieval.** Per claim: 0.6·text similarity + 0.4·skeleton similarity, plus purpose and role bonuses, MMR for variety, 8 options.
- **Composer.** One structured call per section: for each point, choose a source and change as few words as possible. Per-point NLI check and one targeted redo; then the usual meaning gate and repair.
- **Provenance.** Code labels each output sentence verbatim / adapted (≥ 50% token overlap with a bank sentence) / new; reuse rate = share of output tokens in 4-grams found in the person's writing. `--sources` writes the scrapbook view.

**Collage results** (blog, 10 authors × 2 posts, normalized LUAR; per-item SD about 0.05, so differences under about 0.02 in a mean are noise):

| Condition | dev @30k words | test @30k | dev @10k |
|---|---|---|---|
| human | 0.761 | 0.757 | 0.761 |
| collage (with mosaic) | 0.618, meaning 100% | **0.636, meaning 85%, 30% in-range** | 0.598, meaning 85% |
| collage + doc fallback | 0.603, meaning 85% | | |
| few-shot | 0.593, meaning 60% | 0.607, 55% | 0.593, 60% |
| doc mode | 0.555, meaning 90% | 0.583, 85% | 0.558, 95% |
| draft | 0.506 | 0.533 | 0.506 |

- **Mosaic.** Every variant answers the same numbered points, so one extra candidate takes, for each point, the version that passes NLI both ways with the most of the person's words (plain claim as the last resort). It lifted dev meaning from 65% to 100% at no extra API cost.
- **Collage became the default** after the test split. The edge over few-shot shrinks at 10k words, so more imported writing matters directly.
- **Doc fallback.** On the owner's fact-dense essay (331-sentence bank, mostly other topics), no sentence fit, and the mosaic fell back to plain claims, which read like the draft. Sections where fewer than 20% of sentences are the person's own (`VOICE_COLLAGE_MIN_OWN`) are now redone in doc mode. On blog it made no difference beyond noise.
- **Misses against the plan's criteria.** 4-gram reuse is about 18–28% against a target of 50%, but real authors only reach 19% against their own other posts, so the target was wrong. Coherence is 3.2–3.5 against few-shot's 4.4, but the judge gives real human posts 3.5, so it rewards polish more than it catches seams.
