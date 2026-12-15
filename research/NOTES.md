# Research notes: personal voice rewriter

Compiled 2026-12-14. Sources are primary pages (arXiv abstract/HTML, ACL Anthology, official GitHub/HF, vendor docs) unless marked otherwise.

**How to read the tags**
- **[full]**: the full text was read.
- **[abs]**: only the abstract page was read.
- **UNVERIFIED**: we could not confirm it from a primary source.

Numbers are copied from the papers. Where two papers disagree, both are given, and the **Conflicts** section says which one we trust.

---

## 0. The premise: why prompted LLM imitation fails

### Zeng & Nini (2026), "Authorship Impersonation via LLM Prompting does not Evade Authorship Verification Methods" [full]
arXiv preprint. https://arxiv.org/abs/2603.29454 · HTML https://arxiv.org/html/2603.29454

**Setup**
- **Impersonating model:** GPT-4o only.
- **Four prompting strategies:**
  - naive
  - two-step self-prompting
  - role-play with "Linguistically Informed Prompting"
  - tree-of-thoughts
- **Data:**
  - Enron (76 authors, 345 texts)
  - BOLT SMS/Chat (46 authors)
  - Twitter (60 authors)
- **AV methods:**
  - Non-neural, with POSNoise: n-gram tracing, Ranking-Based Impostors, LambdaG.
  - Neural: AdHominem, LUAR, STAR.

**Results**
- Impersonations were rejected. Most log-likelihood ratios were negative.
- Some methods rejected impersonations *more* reliably than real texts by other authors. On Enron, LUAR's true-negative rate was +69% and n-gram tracing's was +40%.
- Performance numbers appear only in figures. The text gives no Cllr or AUC.

**Why it fails**
- LLM text had "larger compressed size, higher entropy, and higher TTRs."
- For n-gram tracing, impersonations "fail to produce sufficient repetitions of these local sequences." That is the habitual-repetition gap.
- The authors speculate, without testing it, that LUAR and STAR partly act as AI-text detectors.

**Code and data:** no release stated. BOLT is an LDC corpus, which is normally licensed.

### Wang et al. (EMNLP Findings 2025), "Catch Me If You Can? Not Yet: LLMs Still Struggle to Imitate the Implicit Writing Styles of Everyday Authors" [full]
https://arxiv.org/abs/2509.14543 · HTML https://arxiv.org/html/2509.14543v1

**Setup**
- **Models:**
  - GPT-4o
  - GPT-4o-mini
  - Gemini-2.0-Flash
  - Gemma-3-27B
  - DeepSeek-V3
  - Llama-4-Maverick
- **Generation:** temperature 0. Prompts are content summaries written by GPT-4.1.
- **About 400 authors:**
  - CCAT50 news: 50
  - Enron: 150
  - Blog: 100
  - Reddit: 100
- **Judges:**
  - Their own trained AA/AV classifiers (Longformer, ModernBERT), validated at 87.7–91.4% AV accuracy against humans.
  - LIWC and WritePrints features compared by Mahalanobis distance.
  - GPTZero.
  - METEOR, ROUGE-L and SBERT for content.

**Results**
- **Formal vs informal:** 5-shot AV scores were about 94–97% on news and email, about 50–66% on Reddit, and about 17–21% on Blog.
- **Zero-shot to 5-shot (top-5 attribution, GPT-4o):** Enron went from 28.6 to 59.7.
- **Number of examples:** going from 2 to 10 examples barely moved any metric.
- **Example choice:** topic-similar examples *hurt* attribution. Giving the model the opening snippet of the target text helped human-likeness most.
- **AI detection:** GPTZero flagged almost all GPT-4o outputs as AI.

**Code and data:** https://github.com/jaaack-wang/llms-implicit-writing-styles-imitation (MIT). The data is in Google Drive zips with no data license stated. The repo bundles a LIWC2007 dictionary whose license status is unclear.

### Jemama & Kumar (IEEE UEMCON 2025), "How Well Do LLMs Imitate Human Writing Style?" [full]
https://arxiv.org/abs/2509.24930 · HTML https://arxiv.org/html/2509.24930v1

**Setup**
- **Verifier:** their own, training-free, combining TF-IDF character n-grams with embeddings. Reported accuracy: 97.5% on essays, 94.5% cross-domain.
- **Models:**
  - Llama-3.3-70B
  - Llama-4-Scout
  - Mixtral-8x7B
  - Qwen2.5-14B and Qwen2.5-32B
- **Data:** IvyPanda essays and EssayForum.

**Style-match accuracy by prompting strategy**

| Strategy | What the model gets | Accuracy |
|---|---|---|
| Zero-shot | a statistical profile only | 3–7% |
| One-shot | one example | 68–95% |
| Few-shot | 2 paragraphs | 91–100% |
| Completion | the first half of the essay to continue | 97–100% |

**Main claim:** "stylistic fidelity and statistical detectability are separable." GPT-2 perplexity was 29.5 for humans versus about 15–16 for LLMs; the paper gives both 15.2 and 16.07.

**Caveats**
- No burstiness numbers are reported, despite the framing.
- The linked code repo (github.com/rajeshjnu2006/writing-style-uemcon2025) returns 404, so it is UNVERIFIED.

### Newer work (2025–2026)
- **Chakrabarty, Ginsburg, Dhillon, "Readers Prefer Outputs of AI Trained on Copyrighted Books over Expert Human Writers"** [abs] https://arxiv.org/abs/2510.13939
  - 50 award-winning authors.
  - With in-context prompting, MFA-trained readers rejected the outputs on fidelity (odds ratio 0.16).
  - After **fine-tuning on each author's full works**, MFA readers preferred them (OR 8.16).
  - AI detectors flagged 3% of fine-tuned outputs vs 97% of prompted ones.
  - Median cost $81 per author.
- **Shi et al., "IMPersona: Evaluating Individual Level LM Impersonation"** [abs] https://arxiv.org/abs/2504.04332
  - A fine-tuned Llama-3.1-8B with memory was judged human in 44.4% of blind chats.
  - The best prompting-only setup reached 25.0%.
- **Popp et al., "Predicting Steering Vectors and Adapter Weights for Few-Shot Author-Style Transfer"** (W-NUT @ EMNLP 2026) [abs] https://arxiv.org/abs/2610.03163
  - Per-author fine-tuning captures the most style but hurts fluency.
  - A network that predicts LoRA weights gives the best balance.
- **Gupta & Ishihara, "How Well Can Large Language Models Impersonate Individual Authors? A Comparative Evaluation"** [abs] https://arxiv.org/abs/2611.05771
  - Product reviews. Gemini 3 Pro did best, but largely by copying sentences from the examples.
  - How consistent the author's own examples were predicted success.
  - Outputs kept the model's own lexical fingerprint.
- **Jung & An, "SeenRef: How Reference Choice Distorts Few-Shot Style-Adaptation Scores"** [abs] https://arxiv.org/abs/2611.37741
  - Verifier scores, including LUAR, are inflated when outputs are scored against the same texts the system saw.
  - The fix is to score against unseen texts by the same author.
- **Gao et al., "When Personalization Tricks Detectors: The Feature-Inversion Trap in Machine-Generated Text Detection"** (ACL 2026, per arXiv comments) [abs] https://arxiv.org/abs/2510.12476
  - AI detectors lose a lot of accuracy on personalized imitations.
- **Sourati et al., "The Shrinking Landscape of Linguistic Diversity in the Age of Large Language Models"** (Nature Human Behaviour 2026, per the arXiv page) [abs] https://arxiv.org/abs/2502.11266
  - LLM rewriting cuts variance in writing complexity by 21–50%.
- **Baumler et al., "Can You Make It Sound Like You?"** (ACL 2026) [abs] https://arxiv.org/abs/2604.24444
  - When people post-edit LLM drafts, the text moves toward their own voice but stays closer to LLM style.
- **PersonalBench** [abs] https://arxiv.org/abs/2608.19746 and **Sawant** [abs] https://arxiv.org/abs/2604.26460
  - Inference-time personalization methods all scored LUAR 0.484–0.508, below the 0.626 similarity between different human authors.
  - The methods were nearly indistinguishable from each other.
  - The metrics barely correlated with each other (|r| < 0.07).
  - LUAR judge AUC was 0.76 with one post and 0.96 with multiple posts.

**Takeaway.** The user's premise holds. Prompted LLM imitation is too lexically varied and does not reuse the author's habitual sequences. Informal writing is the hard case. More in-context examples level off fast. Fine-tuning closes the gap when there is enough data.

---

## (a) Which approach gives the best style fidelity at each corpus size?

### Methods reviewed

**STYLL**: Patel, Andrews, Callison-Burch, "Low-Resource Authorship Style Transfer: Can Non-Famous Authors Be Imitated?" [full] https://arxiv.org/abs/2212.08986 (arXiv only)
- **Method:** in-context only, three steps:
  1. Neutral paraphrase of the source.
  2. The LLM writes descriptors of the target's style.
  3. Few-shot restyling.
- **Data:** 16 target Reddit posts, about 500 words or tokens.
- **Results:** Joint 0.34–0.40 in UAR space.
- **Code:** the paper says it is released, but we found no repo URL (UNVERIFIED).

**TinyStyler**: Horvitz et al., Findings of EMNLP 2024 [full] https://aclanthology.org/2024.findings-emnlp.781/ · https://arxiv.org/abs/2406.15586
- **Method:** an 800M T5-Large reconstructs text from paraphrases, conditioned on a mean-pooled authorship embedding, then is self-distilled. 16 examples at inference, no per-user training.
- **Joint score, Random split:**

  | System | Joint |
  |---|---|
  | TinyStyler | 0.40 |
  | TinyStyler + reranking | 0.43 |
  | GPT-4 | 0.33 |
  | GPT-3.5 | 0.35 |

- **Where GPT-4 still wins:** formality transfer and human ratings.
- **Code and weights:** MIT ([code](https://github.com/zacharyhorvitz/TinyStyler), [weights](https://huggingface.co/tinystyler/tinystyler)).

**ASTRAPOP**: Liu, Agarwal, May, "Authorship Style Transfer with Policy Optimization" [full] https://arxiv.org/abs/2403.08043 (CustomNLP4U 2024 workshop per [ISI listing](https://www.isi.edu/results/publications/15619/authorship-style-transfer-with-policy-optimization))
- **Method:** supervised fine-tuning on GPT-3.5 pseudo-parallel data, then PPO, DPO or CPO with a LUAR reward. LLaMA-2-7B with LoRA.
- **Data:** as few as 5 exemplars per author.
- **Results:** DPO Joint 0.507 vs STYLL 0.440.
- **Code:** MIT (https://github.com/isi-nlp/ASTRAPOP). No released weights.

**HyperStyler**: Shin, Jeon, Park, Lim (EMNLP 2026 Main, per arXiv comments) [full] https://arxiv.org/abs/2609.02772
- **Method:** a "Stylo-navigator" and a hypernetwork produce prefixes and low-rank adapters for T5-large, adding about 2.4% parameters.
- **Data:** 16 samples per author.
- **Joint scores without reranking:**

  | Dataset | HyperStyler | Comparison |
  |---|---|---|
  | Reddit | 0.418 | TinyStyler 0.399, GPT-5.4 0.359, Llama-3.1 0.390 |
  | Blog | 0.489 | GPT-5-mini 0.333 |
  | News | 0.370 | GPT-5-mini 0.336 |

- **Code and weights:** MIT ([code](https://github.com/JK-SHIN-PG/HyperStyler); [weights](https://huggingface.co/JKSHINPG/HyperStyler), Reddit only).

**StyleRemix**: Fisher et al., EMNLP 2024 [full] https://aclanthology.org/2024.emnlp-main.241 · https://arxiv.org/abs/2408.15666
- **Method:** 16 LoRA adapters on Llama-3-8B cover 7 style axes: length, formality, sarcasm and others. For each author it picks the axes where the author deviates most and merges those adapters with weights.
- **Goal:** this is **obfuscation**, moving text away from an author, not imitation. Its useful idea for us is the interpretable per-axis profile.
- **Code:** Apache-2.0 (https://github.com/jfisher52/StyleRemix). The adapters' license is not shown (UNVERIFIED).

**StyleTunedLM**: Liu, Diddee, Ippolito [full] https://arxiv.org/html/2409.04574v1 (preprint)
- **Method:** one LoRA per author on Llama-2-7B, using Gutenberg authors.
- **Author classifier:** LoRA 0.879, 5-shot prompting 0.693, 10-shot 0.680.
- **Data-size curve** (fractions of 80k tokens), the key evidence for the size tiers:

  | Share of data | Tokens | LoRA classifier score |
  |---|---|---|
  | 5% | about 4k | 0.11 |
  | 35% | about 28k | 0.44 |
  | 70% | about 56k | 0.81, first point to beat few-shot |
  | 100% | 80k | 0.88 |

- **Code:** not found.

**OPPU**: Tan et al., "Democratizing Large Language Models via Personalized Parameter-Efficient Fine-tuning," EMNLP 2024 [full] https://aclanthology.org/2024.emnlp-main.372 · https://arxiv.org/html/2402.04401v3
- **Method:** one LoRA per user, combined with retrieval.
- **Results:** retrieval + OPPU beat OPPU alone by +1.93% and RAG alone by +2.48%. The advantage grows with history length.
- **Code:** no LICENSE file.

**Per-Pcs** [abs] https://arxiv.org/abs/2406.10471
- Users share pieces of their PEFT modules into a pool. Comparable to OPPU with 38× less storage.

**Salemi & Zamani, "Comparing Retrieval-Augmentation and Parameter-Efficient Fine-Tuning for Privacy-Preserving Personalization of Large Language Models"** (ICTIR '25) [full] https://arxiv.org/html/2409.09510v2
- On LaMP: RAG +14.92%, PEFT +1.07%, both together 15.98%.
- RAG is best for cold-start users. PEFT gains grow with profile size.

**Yazan, Verberne, Situmeang, "Improving RAG for Personalization with Author Features and Contrastive Examples"** [full] https://arxiv.org/html/2504.08745v1
- **Method:** prompt-only. Retrieved samples plus author features (frequent words, sentiment, dependency patterns), plus "contrastive" samples from 3 dissimilar authors.
- **Results:** LaMP-7 ROUGE-1 from 0.437 to 0.501. Too many contrastive examples hurt LaMP-5.
- **Code:** https://github.com/myazann/AP-Bots, no license detected.

**Retrieval and copy decoding**
- **kNN-LM**: Khandelwal et al., ICLR 2020 [full] https://arxiv.org/abs/1911.00172 · https://ar5iv.labs.arxiv.org/html/1911.00172
  - Mixes in next-token predictions taken from nearest-neighbour contexts in a datastore.
  - λ was 0.25 in-domain and 0.65 for domain adaptation.
  - Needs open weights and hidden states.
  - About 8× slower than a plain Transformer (10.36 s vs 1.32 s, as measured in the CoG paper).
  - The smallest datastore studied in scaling is about 1.6B entries. There is no evidence for personal-scale datastores.
  - Code MIT: https://github.com/urvashik/knnlm
- **"KNN-LM Does Not Improve Open-ended Text Generation"** (Wang et al. 2023) [abs] https://arxiv.org/abs/2305.14625
  - No MAUVE or human-evaluation gain.
  - Retrieval quality degrades as the generated text grows longer.
- **Copy Is All You Need (CoG)**: Lan et al., ICLR 2023 [full] https://arxiv.org/abs/2307.06962
  - Generates by copying phrases from an indexed collection.
  - Needs a trained phrase encoder (400k steps on 8 V100s).
  - Domain switch needs no retraining.
  - Latency 1.29 s.
  - Law-MT MAUVE: 28.14 vs 26.85 with nucleus sampling, but *worse* with greedy decoding.
  - The appendix shows incoherent seams ("106 km/h" then "75 mph").
  - Code MIT: https://github.com/gmftbyGMFTBY/Copyisallyouneed
- **Xiao et al., "Transductive Learning for Unsupervised Text Style Transfer"** (EMNLP 2021) [abs] https://aclanthology.org/2021.emnlp-main.195
  - A trained seq2seq model that retrieves top-K target-style sentences (BM25 and dense) as style context.
  - Code MIT: https://github.com/xiaofei05/TSST
- **∞-gram / infini-gram** (Liu et al., COLM 2024) [full] https://arxiv.org/abs/2401.17377
  - A suffix-array n-gram LM of unbounded order, about 7 bytes per token.
  - Up to 73% perplexity reduction in-domain, including on Enron.
  - The authors warn it "might not be helpful, and even harmful" for open-ended generation.
  - Apache-2.0.
- **Proxy tuning** (Liu et al., COLM 2024) [abs] https://arxiv.org/abs/2401.08565
  - Shifts a large model's logits by the difference between a small tuned model and the same small model untuned.
  - About 2.4× runtime at 13B.
- **DExperts** [abs] https://arxiv.org/abs/2105.03023 and **contrastive decoding** [abs] https://arxiv.org/abs/2210.15097
  - Logit-arithmetic methods: an expert's predictions minus an anti-expert's or amateur's.
- **NEST** [abs] https://arxiv.org/abs/2405.19325
  - Retrieval mixture with span copying.
  - Code is **CC-BY-NC**.
- **REST** [abs] https://arxiv.org/abs/2311.08252
  - Retrieval-drafted speculative decoding.
  - Output is identical to normal decoding: it buys speed, not style.

### Answer to (a)

| Corpus | Best fidelity on current evidence | Main evidence |
|---|---|---|
| **Small (<~10k words)** | Few-shot prompting with retrieved exemplars, plus a small embedding-conditioned rewriter (HyperStyler or TinyStyler) as an extra candidate source, plus reranking. Per-user LoRA is clearly worse. | StyleTunedLM (LoRA on about 4k tokens: 0.11 vs few-shot 0.69); Salemi & Zamani (RAG best for cold start); HyperStyler and TinyStyler beat GPT-4/5-class prompting at 16 examples |
| **Medium (~10–40k)** | The same, plus explicit profile-guided editing and reranking. A LoRA alone is still below few-shot here. | StyleTunedLM (about 28k tokens: 0.44 vs 0.69); OPPU (retrieval + LoRA beats either alone) |
| **Large (40k–100k+)** | Per-user LoRA **combined with** retrieval, plus reranking. | StyleTunedLM (crosses over at about 56k tokens; 0.88 at 80k); Chakrabarty (fine-tuning flips reader preference, rarely flagged as AI); IMPersona |

Copy-based and kNN-LM decoding are **not** the best choice at any size. They need model internals, have no demonstrated gain on open-ended generation, and copying causes seams. They are useful in only two ways:
- **For prompting:** use the *idea* of drawing on real snippets, through retrieved exemplars and phrase-bank slots.
- **On a local model:** add a *light* n-gram bonus.

**Caveat.** The size crossover comes from a single paper: Gutenberg literary authors, Llama-2-7B, token counts. Converting tokens to words at about 0.75 words per token is our estimate. We need to re-measure the crossover on emails and blogs in our own evaluation (see PLAN.md, M4).

---

## (b) Which features belong in the profile, and how should phrases be tagged?

### Evidence for features
- **Function words.**
  - Mosteller & Wallace, "Inference in an Authorship Problem," JASA 58(302), 1963 ([PDF](https://Www.Gwern.net/doc/statistics/bayes/1963-mosteller.pdf)) attributed the disputed Federalist papers from function-word rates.
  - Burrows' Delta uses z-scored frequencies of the most frequent words. That it gets worse with shorter word lists comes from a secondary source, a course reading: https://mimno.infosci.cornell.edu/info3350/readings/delta.pdf
- **Character n-grams, function words and POS n-grams rank highest.**
  - Stamatatos, "A survey of modern authorship attribution methods," JASIST 60(3), 2009 ([PDF](https://www.clips.uantwerpen.be/~walter/educational/material/Stamatatos_survey2009.pdf)). We cite its claim through secondary sources and did not re-read the survey (UNVERIFIED in detail).
  - A 2023 survey reports that these rank highest but are "far from sufficient" across domains: https://arxiv.org/pdf/2310.00436
- **Grammar and function-word sequences as a biometric.** LambdaG (Nini et al.) [full] https://arxiv.org/abs/2403.08462 · DOI https://doi.org/10.1057/s41599-025-06340-3
  - POSNoise keeps function words and punctuation and replaces content words with POS tags.
  - A 10-gram Kneser-Ney model scores the likelihood ratio.
  - Best on most of 12 corpora.
- **Topic vs style.** Sari, Stevenson, Vlachos, COLING 2018 [abs] https://aclanthology.org/C18-1029/
- **Text length.** Eder, "Does size matter?" (DSH 2015) https://www.doi.org/10.1093/LLC/FQT066
  - Summarized elsewhere as needing about 2,500–5,000 words for classic methods; the full text was not read (UNVERIFIED).
  - Later work lowers the need: https://dh-abstracts.library.virginia.edu/works/3978
- **The failure signature to correct.** Zeng & Nini (above): higher TTR, higher entropy, too few repeated local n-grams.
- **Per-axis interpretable style.** StyleRemix's axes (length, formality, sarcasm, and so on) and WritePrints and LIWC (used by Wang et al.).

### Recommended profile contents (summary; full schema in PLAN.md)
1. Function-word relative frequencies: top about 150–300 most frequent words, plus a closed-class list.
2. POSNoise n-gram distribution (n = 1–4) and its top habitual sequences.
3. Character 2–4-grams (top K).
4. Word n-grams (2–5) with frequency per 1k words: the "habitual sequences" n-gram tracing looks for.
5. Punctuation rates per 1k words: comma, semicolon, dash types, ellipsis, "!", "?", parentheses, quotes, emoji.
6. Sentence-length distribution (mean, SD, quantiles), paragraph length, sentences per paragraph.
7. Lexical diversity: TTR, MATTR, and compression ratio (targets the Zeng & Nini signature).
8. Paragraph and message openers and closers.
9. Casing, contraction rate, typo and spelling habits (for example British vs American spelling).
10. A style-embedding centroid (StyleDistance), for reranking.

### Phrase purpose tags
Lexicons and taxonomies we can build on:
- **Hyland's metadiscourse model** (*Metadiscourse: Exploring Interaction in Writing*, 2005).
  - Interactive markers: transitions, frame markers, endophorics, evidentials, code glosses.
  - Interactional markers: hedges, boosters, attitude markers, self-mentions, engagement markers.
  - Publisher page: https://benjamins.com/catalog/persons/5986. A machine-readable word list was not verified (UNVERIFIED).
- **DiMLex-Eng** (Das et al., SIGDIAL 2018): 149 English discourse connectives with PDTB senses, freely available. https://aclanthology.org/W18-5042/
- **PDTB 3.0 sense hierarchy** (manual): https://catalog.ldc.upenn.edu/docs/LDC2019T05/PDTB3-Annotation-Manual.pdf
- **Hedge dictionary** (Prokofieva & Hirschberg 2014, relational vs propositional hedges), extended to 117 terms: https://www.cs.columbia.edu/speech/PaperFiles/2019/W19-4001.pdf. The dictionary contents were not opened (UNVERIFIED).

Recommended tag set (details in PLAN.md):
- Hyland interactional: hedge, booster, attitude, self-mention, engagement.
- PDTB-coarse transitions: contrast/concession, cause/result, addition/expansion, temporal, example/restatement.
- Genre slots: greeting, opening, closing, sign-off, apology, request, thanks, disagreement, agreement, uncertainty, summary.

**How to tag:**
1. Assign tags first by lexicon match, using DiMLex and the hedge lists.
2. Then run an LLM classifier over the remaining frequent n-grams in context.
3. Store each phrase's **rate per 1k words** and **positional distribution** (sentence-initial, paragraph-initial, message-final).

---

## (c) Best automatic judge, and how to combine it with a meaning check

### AV and style judges

| Judge | Link | Notes | License |
|---|---|---|---|
| **LUAR** (Rivera-Soto et al., EMNLP 2021) | https://aclanthology.org/2021.emnlp-main.70/ · [HF LUAR-MUD](https://huggingface.co/rrivera1849/LUAR-MUD) · [LUAR-CRUD](https://huggingface.co/rrivera1849/LUAR-CRUD) · [code](https://github.com/LLNL/LUAR) | Embeds an "episode" of documents into one 512-d vector. About 82.5M parameters. Averaged AUROC about 78 on PAN, from a third-party table ([LUSR card](https://huggingface.co/rrivera1849/LUSR)). **Captures content as well as style** (STEL-or-Content 0.03, per StyleDistance) | Apache-2.0 |
| **STAR** (Huertas-Tato et al.) | https://arxiv.org/abs/2310.11081 · [HF](https://huggingface.co/AIDA-UPM/star) | RoBERTa-large, supervised contrastive training, 70k authors. Gave the strongest rejection of impersonations in Zeng & Nini | **No license stated** |
| **StyleDistance** (Patel et al., NAACL 2025) | https://aclanthology.org/2025.naacl-long.436 · [HF](https://huggingface.co/StyleDistance/styledistance) | Trained on synthetic near-paraphrases varying 40 style features. Most content-independent of those tested (STEL-or-Content 0.29). Works on short single texts | MIT |
| **Wegmann Style-Embedding** | https://arxiv.org/abs/2204.04907 · [HF](https://huggingface.co/AnnaWegmann/Style-Embedding) | Topic-controlled triplet training. TinyStyler uses it for reranking | No license tag (UNVERIFIED) |
| **LambdaG** | https://arxiv.org/abs/2403.08462 · R `idiolect` https://cran.r-project.org/web/packages/idiolect/index.html | Topic-masked grammar model, interpretable. Works on relatively short texts | GPL |
| **n-gram tracing** (Grieve et al., DSH 2019) | https://eprints.lancs.ac.uk/id/eprint/163298 · `idiolect::ngram_tracing()` | Directly measures the habitual-repetition gap. Works on very short texts | GPL |
| LUSR (2026) | https://arxiv.org/abs/2606.10099 | Trained without authorship labels. AUROC 74 vs LUAR 78 | MIT |

We found no 2025–2026 model that clearly beats LUAR on PAN-style AV. Kim, Zhang, Jurgens (EMNLP 2025, multilingual, https://arxiv.org/abs/2509.16531) improves recall in 21 of 22 non-English languages, and we found no weights link.

### Recommendation for (c)
- **Reranking judge:** **StyleDistance**, cosine to the person's centroid. It is fast, MIT-licensed, works on single short texts, and is the least content-sensitive. That matters because rewrites carry new content, and a content-sensitive judge would reward copying topic words from the corpus.
- **Evaluation judges** must come from a different model family than the reranker, to avoid Goodhart's law (optimizing the metric instead of the goal):
  - **Primary: LUAR-MUD**, multi-document episodes against held-out texts.
  - **Secondary, interpretable and topic-masked: LambdaG and n-gram tracing.** These are exactly the methods that caught the GPT-4o impersonations.
  - **Optional third: STAR.** It was the harshest judge in Zeng & Nini, but its license is unclear, so research use only.
  - Precedent: TinyStyler reranks with Wegmann embeddings and evaluates with UAR "to avoid inflating performance" (https://arxiv.org/html/2406.15586).
- **Reference texts:** score against **unseen** held-out texts (SeenRef, https://arxiv.org/abs/2611.37741).
- **Calibration:** LUAR's verdicts match human judgments only weakly (agreement 0.24 in STYLL, https://arxiv.org/html/2212.08986v3). Validate the judges with a small human study before trusting small differences.

### Meaning preservation

| Metric | Notes | Used by |
|---|---|---|
| **MIS** (Babakov et al., ACL SRW 2022) | https://aclanthology.org/2022.acl-srw.23 · [HF](https://huggingface.co/s-nlp/Mutual_Implication_Score). Bidirectional entailment model, best of 57 measures for paraphrase detection | STYLL, TinyStyler. **Weights are CC BY-NC-SA 4.0 (non-commercial)** |
| Bidirectional NLI (any cross-encoder) | Essentially MIS without the QQP fine-tuning; can use a permissively licensed NLI model | none of the three papers |
| SBERT cosine | Cheap. Misses negation and swapped facts | StyleRemix, Wang et al. |
| BERTScore | Not used by STYLL, TinyStyler or StyleRemix | none |
| LLM-as-judge | Useful for checking "every claim is preserved" against a checklist. Evidence on it is mixed and mostly about attribution (https://arxiv.org/abs/2510.13898) | not used for meaning in these papers |

**How to combine.** Treat meaning as a **hard gate**, then optimize style among the candidates that pass. This avoids the Joint-score trap, where a style gain can buy back a loss of meaning.
- **The gate:**
  - Bidirectional NLI entailment ≥ threshold, applied per paragraph or sentence group.
  - Every item on the content checklist extracted during neutralization must be present (LLM check).
  - Named entities, numbers and dates must survive (deterministic check).
- **For research comparability:** report MIS and SBERT as well.

---

## (d) What each approach needs in practice

| Approach | Model access | Hardware | Latency (rough) | Cost |
|---|---|---|---|---|
| Few-shot + retrieved exemplars (API) | Any chat API | None | 1 API call per candidate; N candidates in parallel | Prompt of about 3–6k tokens × N candidates. Prompt caching helps because the profile and exemplars repeat |
| Rerank with StyleDistance, NLI | Open weights (roberta-base, ~125M; NLI ~400M) | Runs on an Apple Silicon CPU or MPS | Tens to hundreds of ms per candidate (our estimate, to be measured) | Free locally |
| HyperStyler / TinyStyler | Open weights, T5-large (~800M) | MPS on a Mac is fine (estimate) | Seconds per paragraph (estimate) | Free locally. **Trained on short Reddit texts**, so long inputs need chunking |
| Per-user LoRA, 7–8B | Open weights | Apple Silicon via `mlx-lm` LoRA; or a rented GPU | Training: minutes to hours per user (estimate, to be measured in M4) | Free locally, or a few dollars of cloud GPU per user. Chakrabarty's managed fine-tuning cost a median $81 per author (different scale: full books) |
| n-gram logit bonus | Logits access: local (mlx-lm `logits_processors`, [source](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/generate.py); llama.cpp `logit_bias`, [README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)) | Local | Small overhead | Free |
| kNN-LM | Open weights and hidden states | 1M tokens × 4096-dim fp16 ≈ 8 GB datastore | About 8× slower | Not recommended |
| Proxy tuning / DExperts | Two models sharing a tokenizer, full logits | Local | About 1.5–2.4× | Possible later |
| API fine-tuning | Provider fine-tuning API | None | Normal | Per-token training cost. Ties each user to a provider |

**API controls (checked 2026-12-14):**
- **OpenAI Chat Completions:** has `logit_bias` (−100 to 100 per token ID) plus `logprobs` and `top_logprobs`.
  - Docs: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
  - The Responses API reference shows `top_logprobs` but not `logit_bias`: https://developers.openai.com/api/reference/resources/responses
  - Support varies by model; which reasoning models restrict these is UNVERIFIED.
- **Anthropic Messages API:** the current reference lists no `logprobs`, `logit_bias` or sampling parameters (https://platform.claude.com/docs/en/api/messages). Re-check when building M1. If it holds, candidate diversity on Claude must come from prompt variation.
- **Google Gemini:** `responseLogprobs`, `logprobs`, presence and frequency penalties; no logit bias. https://aistudio.google.com/api-reference/generate-content

**Implication.** On API models the only ways to steer word choice toward the person are the prompt (exemplars, phrase slots, target statistics), client-side editing, and reranking. Logit-level biasing exists only locally.

---

## Commercial tools

None documents a decoding-level method or AV-based evaluation. Everything public points to prompting with samples or with extracted profiles.

- **Grammarly voice features:** builds a voice profile from your writing automatically (Documents and Messages profiles) and offers "Rewrite in my voice." The mechanism is not disclosed.
  - Support page: https://support.grammarly.com/hc/en-us/articles/23153676821773-Introducing-voice-features
  - **Grammarly Authorship** is a different product: it tracks where text came from. https://www.grammarly.com/blog/product/grammarly-authorship/
- **Every's Spiral:**
  - v1 was reusable prompts filled with many examples: https://every.to/p/introducing-spiral
  - v3 adds writing principles, interviews the user before drafting, and produces three drafts at once: https://every.to/on-every/introducing-spiral-v3-an-ai-writing-partner-with-taste
  - The current model is not stated.
- **Spark "My Writing Style":** analyzes a few recently sent emails (tone, greetings, sign-offs) and applies them to AI drafts. Runs on Azure OpenAI. https://sparkmailapp.com/help/spark-ai/my-writing-style-for-spark-ai
- **WriteBetter.ai:** says it learns vocabulary, rhythm and punctuation from 3 samples. The only source is the maker's own listing (https://www.producthunt.com/products/writebetter-ai), so UNVERIFIED.
- **Arcitext:** a "writing DNA" profile (https://arcitext.com). No technical documentation, so UNVERIFIED.

---

## Public evaluation datasets

| Dataset | Size / genre | Access / license |
|---|---|---|
| Wang et al. 2025 splits | Enron 150, Blog 100, CCAT50 50, Reddit 100 authors; train/test CSVs with content summaries | Code MIT ([repo](https://github.com/jaaack-wang/llms-implicit-writing-styles-imitation)); data on Google Drive, no license stated; inherits source licenses |
| CMU Enron | About 0.5M emails, about 150 users | No formal license; asks users to respect privacy. https://www.cs.cmu.edu/~enron/ |
| CCAT50 (Reuter_50_50) | 50 authors, 2,500 news texts | CC BY 4.0. https://archive.ics.uci.edu/dataset/217/reuter+50+50 |
| Blog Authorship Corpus | 681k posts, 19k bloggers | Non-commercial research. https://u.cs.biu.ac.il/~koppel/BlogCorpus.htm |
| Reddit MUD (LUAR) | Comment IDs only | Reddit API terms apply. https://github.com/LLNL/LUAR |
| PAN AV 2020–23 | Fanfiction; cross-discourse (Aston 100 Idiolects) | Zenodo, access restricted. https://zenodo.org/records/6337151 |
| AuthorMix / DiSC (StyleRemix) | 14 authors, 4 domains | https://github.com/jfisher52/StyleRemix; license unchecked |
| IMDb62 | 62 users × 1,000 reviews | Available on request (UNVERIFIED) |
| PersonalBench (2026) | 50 authors | Paper only; no repo found. https://arxiv.org/abs/2608.19746 |

---

## Notes for the long-form target (added after the owner chose essays and documents first)

- **LUAR input limit.** The model card's examples use at most 512 tokens per document within an "episode" of documents ([HF](https://huggingface.co/rrivera1849/LUAR-MUD)). Long documents must be split into chunks, and the chunks treated as one episode.
- **LambdaG suits longer text.** It "works consistently well for relatively short texts" ([arXiv HTML](https://arxiv.org/html/2403.08462v2)). Longer texts give its grammar model more evidence. That long texts are *better* for it is our inference, not a reported result.
- **Gutenberg matches StyleTunedLM.** StyleTunedLM's LoRA-vs-few-shot data-size curve was measured on Gutenberg literary authors ([HTML](https://arxiv.org/html/2409.04574v1)). That is closer to long-form than to email, so its crossover (about 56k tokens) is a reasonable starting point for our size tiers.
- **The small rewriters were trained on short text.** TinyStyler and HyperStyler use Reddit-style short text, and HyperStyler filters out sentences over 60 tokens ([TinyStyler](https://arxiv.org/html/2406.15586v2), [HyperStyler](https://arxiv.org/html/2609.02772)). Long-form documents are outside their training distribution.
- **Genre difficulty.** Wang et al. found formal news (CCAT50) easy to imitate and blogs hard ([HTML](https://arxiv.org/html/2509.14543v1)). Essays sit in between. Jemama & Kumar's essay results are near-perfect, but they used a lenient verifier (see Conflicts).

## Elicitation and user-provided parallel data (the gap-filling trainer)

**Status: design hypothesis, UNVERIFIED as a method.** We found no study that tests prompting a person for targeted short samples to improve authorship imitation. We did not run a dedicated literature search for one, so one may exist. Related evidence:

- **Parallel neutral→style pairs work as training signal.**
  - STYLL builds its few-shot prompts from neutral paraphrases of target texts ([HTML](https://arxiv.org/html/2212.08986v3)).
  - TinyStyler learns to reconstruct an author's text from a paraphrase of it ([HTML](https://arxiv.org/html/2406.15586v2)).
  - ASTRAPOP fine-tunes on GPT-3.5 pseudo-parallel pairs ([HTML](https://arxiv.org/html/2403.08043v2)).

  A rephrase prompt ("write this plain sentence your way") collects the same kind of pair, but written by the real person.
- **Post-editing.** Baumler et al. (ACL 2026) study people editing LLM drafts to sound like themselves. Edited text moves toward the person but stays closer to LLM style ([abs](https://arxiv.org/abs/2604.24444)). This is a reason to collect edits as data. It is also a warning that edited text is not the same as natural writing.
- **Small amounts of data can matter.** Jemama & Kumar found one or two real paragraphs moved style match from 3–7% (profile-only) to 68–100% ([HTML](https://arxiv.org/html/2509.24930v1)). That was under a lenient verifier, so treat it as a weak signal.

**Open risk:** writing produced on request may be self-conscious and not typical of the person. PLAN.md M2b tests targeted elicitation against a control of the same amount of random extra writing.

## Conflicts, and which side we trust

1. **Is few-shot imitation "solved"?**
   - Jemama & Kumar report 91–100% style match with 2-paragraph few-shot prompting.
   - Zeng & Nini, Wang et al. (informal genres) and PersonalBench report failure.
   - **We trust the failure side.** Jemama & Kumar's verifier is their own and lenient, the genre is essays (formal), and their code is unavailable. The strict verifiers (LambdaG, n-gram tracing, LUAR, a trained AV classifier) agree with each other.
2. **Is LUAR a style judge or a content judge?**
   - StyleDistance's paper measures LUAR as highly content-sensitive.
   - Wang et al. (TACL 2023, https://aclanthology.org/2023.tacl-1.80) find UAR style-sensitive.
   - **Both can be true.** We therefore do not rerank on LUAR, because it would reward copying topic words. We use it only for evaluation, alongside topic-masked LambdaG.
3. **ASTRAPOP vs STYLL.**
   - ASTRAPOP's paper shows ASTRAPOP ahead (0.507 vs 0.440).
   - HyperStyler's re-run reverses the order (0.171 vs 0.208).
   - **The setups differ. We treat the ranking as unresolved** and do not depend on either.
4. **Does PEFT help personalization?**
   - OPPU says clearly yes.
   - Salemi & Zamani say about +1%.
   - **The base models and metrics differ (ROUGE does not measure style).** We trust StyleTunedLM's style-classifier data-size curve more for our question, but it is one paper on literary text. We re-measure it ourselves.
5. **Does fine-tuning hurt fluency?**
   - Popp et al. say yes.
   - Chakrabarty found fine-tuned outputs preferred.
   - **Scale probably explains it:** full books vs few-shot data. Our plan only fine-tunes for large corpora.
6. **Topic-matched retrieval.**
   - Wang et al. found topic-similar examples hurt.
   - Common RAG-personalization practice (Yazan, LaMP) retrieves by query similarity.
   - **For style imitation we trust Wang et al.**, because the RAG-personalization papers measure ROUGE on content tasks. We retrieve by register, genre and purpose instead.

## Unverified items
- **Code and repos:**
  - The STYLL code repo URL.
  - The Jemama & Kumar repo (returns 404).
  - StyleTunedLM's code and per-author token count.
- **Licenses:**
  - STAR, Wegmann Style-Embedding, StyleRemix adapters, AuthorMix, OPPU code, AP-Bots, proxy-tuning, DExperts.
  - Wang et al.'s data files and the bundled LIWC dictionary.
- **Content of sources we did not open:**
  - The details of Stamatatos 2009 and Eder 2015 (cited via secondary sources).
  - A machine-readable form of Hyland's metadiscourse lists, and the contents of the Prokofieva & Hirschberg hedge dictionary.
- **Venues and depth of reading:**
  - Venues for 2611.05771, 2611.37741 and 2504.08745.
  - All papers tagged [abs] were read at abstract level only.
- **Behaviour we did not measure:**
  - kNN-LM behaviour with datastores far below 1B tokens.
  - Which OpenAI models restrict `logit_bias` and `logprobs`.
  - Whether Anthropic's reference lists every parameter.
- **Commercial tools:** how WriteBetter, Arcitext and Grammarly voice work internally.
- **Our own estimates:** all latency and hardware figures marked "estimate" are ours, not from papers.
