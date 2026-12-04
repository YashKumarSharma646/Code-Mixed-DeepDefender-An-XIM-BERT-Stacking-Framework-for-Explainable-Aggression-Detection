# CodeMix DeepDefender

### An Explainable, Fairness-Audited Ensemble for Aggression Detection in Hindi-English Code-Mixed Text

CodeMix DeepDefender (**CDD**) is a capstone research project on **aggression detection in
Hinglish (Hindi-English code-mixed) social-media text** — and, just as importantly, on how
much an ensemble of pretrained encoders actually buys you on a benchmark this size, once you
test that claim properly instead of just reporting it.

**The final system is CDD-v2.1** ([`notebooks/10_CDD_v2.1.ipynb`](notebooks/10_CDD_v2.1.ipynb)). It has four
members: three code-mix-aware transformer encoders (`HingRoBERTa-mixed`, `XLM-R`, `IndicBERTv2`) and a
character/word TF-IDF classifier. They are trained on one cleaned Hinglish corpus of 42,419 rows (TRAC-1, five
direct-label corpora and synthetic rows), and a logistic-regression stacker combines their predictions. The training
data, training stage and combiner were all chosen on decision sets by rules fixed in advance. No test set was used
for any choice.

| CDD-v2.1, weighted F1 (%) | test_final | TRAC-1 FB | TRAC-1 Twitter | TRAC-2 YouTube | **Pooled (4,699)** |
|---|---:|---:|---:|---:|---:|
| | 65.81 | 70.57 | 47.38 | 79.22 | **67.27** |

**What the evidence supports:**

* **Stacking is the real gain.** CDD-v2.1 is significantly better than its best single member (+1.92 accuracy, Holm
  p = 0.0008) and than soft voting (+2.98, p < 0.001).
* **More data is a trade-off, not a free gain.** Against the same pipeline trained on TRAC-1 only, it gains on
  YouTube (+4.1 wF1, p = 0.007), changes Facebook insignificantly (+2.5), and loses on Twitter (−6.3, p = 0.008). The
  pooled difference (+0.34) is not significant.
* **It is audited, not just scored:** SHAP explanations are faithful (5.8× random), predictions are stable under
  typos and script swaps (87–98%), and it flags 7.9% of neutral identity sentences (its best member alone: 2.1%).

Full results: [`docs/RESULTS_v2.1.md`](docs/RESULTS_v2.1.md). Plain-language story and glossary:
[`docs/PROJECT_STORY.md`](docs/PROJECT_STORY.md).

**How the project got here.** The v1 study (notebook `08`) was a soft-voting ensemble trained on TRAC-1 only. It
reached 66.92 ± 0.24 weighted F1 over three seeds on `test_final` (n = 1,828). Its +0.8-point margin over the best
single encoder was not significant (McNemar p > 0.36), and a power analysis showed the test set was about 11× too
small to resolve it. That finding motivated v2: more training data, four test sets and a learned combiner. The v1
study is described in detail further down this page.

---

## Table of contents

- [What this repo actually contains](#what-this-repo-actually-contains)
- [v2: extended data (notebooks 09–10)](#v2-extended-data-notebooks-0910)
- [Motivation](#motivation)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Method: the CodeMix DeepDefender pipeline](#method-the-codemix-deepdefender-pipeline-v1-study)
- [Results (v1 study)](#results-v1-study)
- [Is the ensemble gain real?](#is-the-ensemble-gain-real)
- [Why ensembling doesn't help more](#why-ensembling-doesnt-help-more)
- [Script sensitivity](#script-sensitivity)
- [Explainability (SHAP)](#explainability-shap)
- [Identity-bias probe](#identity-bias-probe)
- [Earlier exploratory notebooks (01–07)](#earlier-exploratory-notebooks-0107)
- [Getting started](#getting-started)
- [Limitations](#limitations)
- [Authors](#authors)
- [Associated papers](#associated-papers)
- [License](#license)

---

## What this repo actually contains

This project went through three phases, and all are kept in the repo on purpose:

1. **Notebooks `01`–`07`** — the original model-selection arc: a CNN baseline, five
   individually fine-tuned transformers, and a first ensemble (`XLM-R + IndicBERT + mBERT` with
   a Logistic Regression meta-classifier) that reported 68.0% accuracy on a single ad hoc dev
   split, with no significance testing, no leakage control between folds, and no seed
   repetition.
2. **Notebook `08` — `08_CodeMix_DeepDefender_Final.ipynb`** — the corrected, final,
   self-contained pipeline. Rebuilding the evaluation properly (decontaminating
   train/dev overlap, grouping folds on normalized text, holding out a `test-final` split no
   hyperparameter or model choice ever saw, and repeating everything over three seeds) surfaced
   that the original ensemble's reported gain did not survive a paired significance test. CDD
   is the model that resulted from redoing the work rigorously — different members, a cleaner
   protocol, and an explicit statistical verdict on its own headline claim.

3. **Notebooks `09`–`10` — v2.** The same protocol on a much larger combined Hinglish corpus and four real test
   sets (~4.7k comments), which is enough to resolve the ensemble question. Notebook `10` chooses the training data,
   training stage and combiner on decision sets only, by rules fixed in advance. Its result, **CDD-v2.1** (stacking),
   is the final system ([`docs/RESULTS_v2.1.md`](docs/RESULTS_v2.1.md)).

**`10_CDD_v2.1.ipynb` is the final deliverable; `08_CodeMix_DeepDefender_Final.ipynb` is the v1 study.** Notebooks
`01`–`07` are kept for transparency, to show the full arc of what was tried and why the evaluation protocol changed.
For a plain-language walk through the whole project, with a glossary, see
[`docs/PROJECT_STORY.md`](docs/PROJECT_STORY.md).

---

## v2: extended data (notebooks 09–10)

The v1 study's main limitation was size: 1,828 test comments could not prove a sub-1-point gain. v2 retrains CDD
on **one combined training set of 66,165 rows**: TRAC-1 train, 11 external human-labelled Hinglish corpora and
18,000 synthetic rows, all loss-weighted by label quality. It is tested on **four real held-out test sets (~5k
comments)**: v1's `test_final`, the official TRAC-1 Facebook and Twitter gold sets, and TRAC-2 (YouTube). The data
and splits are documented in [`Datasets/DATA_SPLITS.txt`](Datasets/DATA_SPLITS.txt).

**v2.0 results (notebook 09, full details in [`docs/RESULTS_v2.md`](docs/RESULTS_v2.md)):**

* CDD-v2 (stacking) reaches **64.73 ± 0.17 pooled weighted F1** over three seeds. It beats its best single member
  (+1.30 accuracy, Holm p = 0.017) and plain soft voting (+0.88, significant in all three seeds). With 2.7× more test
  data, the ensemble gain that v1 could not prove is now resolved.
* On v1's own `test_final` it scores 65.17 vs v1's 66.65 (p = 0.14): the extra data did not raise the in-domain score.
* Out of domain it is uneven: 74.9 on TRAC-2 (YouTube) but 44.1 on TRAC-1 Twitter, where it predicts covert
  aggression for 81% of tweets.
* Fairness improved where v1 was worst: neutral nationality sentences flagged 6% (v1: 26%). Religion and gender stay
  at ~15%, and the ensemble flags more than its best member.

**v2.1 results: the final system (notebook 10, full details in [`docs/RESULTS_v2.1.md`](docs/RESULTS_v2.1.md)).**
v2.1 adds a Twitter decision set and chooses the data mix, the training stage and the combiner on decision sets
only, with a TRAC-only control trained alongside.

* **The data ablation removed the label-mapped corpora.** It was the most accurate variant on the decision sets and
  cut neutral religion false flags from 14% to 1% for HingRoBERTa.
* **CDD-v2.1 (stacking) reaches 67.27 pooled weighted F1** on 4,699 test comments (seed 42). It beats its best
  member (+1.92 accuracy, Holm p = 0.0008) and soft voting (+2.98, p < 0.001).
* **It is level with CDD-v2.0 (+0.40, p = 0.92) and the TRAC-only control (+0.34, p = 0.92).** The extra data helps
  on YouTube (+4.1 wF1) and Facebook (+2.5) but hurts on Twitter (−6.3). On `test_final` it scores 65.81 vs v1's
  66.65 (p = 0.36).
* **The ensemble re-adds identity bias.** Its best member flags 2.1% of neutral identity sentences, but the ensemble
  flags 7.9%.
* **Inference:** [`src/inference.py`](src/inference.py) `--version v2.1` loads the final system from
  [`results/v2.1/cdd_v21_definition.json`](results/v2.1/cdd_v21_definition.json).

---

## Motivation

Hinglish is one of the most common registers on Indian social media: users switch between
Hindi and English — and often between the Roman and Devanagari scripts — inside a single
sentence, transliterate inconsistently, and rely on slang and sarcasm. This breaks monolingual
NLP pipelines. Three problems motivate this project:

1. **Code-mixing and noise.** No standard spelling or grammar, heavy slang, inconsistent
   transliteration (`bakwas` / `bakwaas` / `bkwas`).
2. **Covert aggression is the hard part.** Separating sarcasm/insinuation (`CAG`) from overt
   abuse (`OAG`) is harder than binary hate detection, and is where almost all residual model
   error concentrates (65.8% of CDD's errors sit on this boundary).
3. **Ensemble claims in this literature are rarely tested.** One-to-two-point gains from
   stacking/voting are routinely reported without a paired significance test, a held-out split
   untouched by any design decision, or repetition across seeds. This project treats that as a
   hypothesis to check, not a result to assume.

A fourth concern sits alongside these: a detector that is not explainable and not
bias-checked is not a usable moderation aid regardless of its aggregate score, which is why
SHAP attributions and a properly-sized (288-sentence, control-matched) fairness probe are part
of the deliverable, not an afterthought.

---

## Repository structure

```
CodeMix-DeepDefender/
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
├── .gitignore
├── data/
│   └── README.md                 # dataset source, live-fetch instructions, corpus corrections
├── Datasets/                     # v2 data: TRAC-1 + external + synthetic Hinglish, probes
│   ├── README.md                 # sources, licences, label mapping
│   └── DATA_SPLITS.txt           # how the data is combined, split and weighted
├── results/
│   ├── v2/                       # notebook 09 exports: tables, figures, run_summary.json
│   └── v2.1/                     # notebook 10 exports (final system): ablation, results, definition json
├── notebooks/
│   ├── 01_cnn_bilstm_roberta_embeddings.ipynb              # exploratory
│   ├── 02_xlmr_base_finetuned.ipynb                        # exploratory
│   ├── 03_indicbert_base_finetuned.ipynb                   # exploratory
│   ├── 04_mbert_base_finetuned.ipynb                       # exploratory
│   ├── 05_muril_base_finetuned.ipynb                       # exploratory
│   ├── 06_xlmr_bilstm_attention_advanced_normalization.ipynb  # exploratory
│   ├── 07_final_xim_bert_stack_ensemble.ipynb              # exploratory — first (uncorrected) ensemble
│   ├── 08_CodeMix_DeepDefender_Final.ipynb                # v1 FINAL — the complete, corrected pipeline
│   ├── 09_CDD_v2_Extended_Data.ipynb                      # v2.0 — combined extended data (executed run)
│   └── 10_CDD_v2.1.ipynb                                  # v2.1 — data-mix ablation, Twitter decision set, CDA
├── website/                      # the product (web app, API, Chrome extension), copied unchanged
│                                 # from Saksham Tiwari's DeepDefender repo; see website/README.md
├── src/
│   ├── preprocessing.py          # the Hinglish normalization used by notebook 08
│   └── inference.py              # run CDD-v2.1 (stacking, default) or v1 (soft vote) on new text
└── docs/
    ├── RESULTS.md                # v1 result tables: significance, diversity, script, bias probe
    ├── RESULTS_v2.md             # v2.0 results on the extended data
    ├── RESULTS_v2.1.md           # v2.1 results: the final system
    └── PROJECT_STORY.md          # the whole project in plain language, with a glossary
```

**`website/`** is the deployed product, live at
[codemix-deepdefender.vercel.app](https://codemix-deepdefender.vercel.app): a Next.js web platform, a FastAPI backend
with three detection engines (Claude, the native stacking ensemble, and a hybrid of the two) and a Chrome MV3
extension. It is a verbatim copy of [Saksham2314/DeepDefender](https://github.com/Saksham2314/DeepDefender) at commit
`2bc5eea` (2 Dec 2026), with its own structure, README and build instructions. Its native engine serves the earlier
XLM-R + IndicBERT v2 + mBERT stacking ensemble; CDD-v2.1 is not yet served there.

Notebook `08` is fully self-contained: it downloads the data, cleans and splits it, fine-tunes
all three encoders with 5-fold out-of-fold prediction, fits the TF–IDF member, builds all three
combiners, runs significance testing, diversity analysis, the bias probe, and SHAP — in one
run. It caches every stage to disk (`Google Drive` in Colab) so a disconnect only costs the
step in flight.

---

## Dataset

- **Source:** TRAC-1 Hindi-English code-mixed aggression corpus (*First Workshop on Trolling,
  Aggression and Cyberbullying*, 2018), Facebook comments, fetched directly at run time from
  the [`kmi-linguistics/trac-1`](https://github.com/kmi-linguistics/trac-1) GitHub mirror.
  Notebook `08` no longer expects manually uploaded CSVs — it `wget`s `agr_hi_train.csv` and
  `agr_hi_dev.csv` itself. See [`data/README.md`](data/README.md) for exact fetch commands and
  the raw file layout.
- **Labels (3 classes):** `OAG` (Overtly Aggressive), `CAG` (Covertly Aggressive), `NAG`
  (Non-Aggressive). A majority-class predictor reaches 41.5%.

### Corpus cleaning that the final pipeline adds

The original 12,000/3,001 train/dev split is not used as-is. Notebook `08`:

1. Lowercases, strips URLs and `@mentions`, drops the `#` character, collapses whitespace.
2. Drops duplicate `(text, label)` pairs.
3. Removes every dev comment whose normalized text also appears in training — **131
   comments** that would otherwise be direct train/test contamination.
4. Splits the remaining dev set once, seeded and **grouped on normalized text**, into
   `dev-select` (1,001 comments, used for every design decision) and `test-final` (1,828
   comments, scored exactly once, touched by nothing else in the project).
5. Fine-tunes with **`StratifiedGroupKFold`** (5 folds), grouped on normalized text and
   verified leak-free — a plain stratified k-fold would have leaked 21 held-out rows whose
   text also occurs in training.

| Split              | CAG   | OAG   | NAG   | Total  |
|---------------------|-------|-------|-------|--------|
| Train               | 4,743 | 4,795 | 2,155 | 11,693 |
| Development (all)  | 1,174 | 1,174 | 481   | 2,829  |
| — dev-select        | —     | —     | —     | 1,001  |
| — test-final        | 759   | 758   | 311   | 1,828  |

### Two corpus properties this project surfaced

- **65 distinct comments carry contradictory gold labels** (the same normalized text annotated
  with two different classes across 131 rows) — e.g. *"bjp ka dalal"* is labelled both `CAG`
  and `OAG`. No classifier can be correct on both copies; this sets an empirical accuracy
  ceiling below 100%.
- **The corpus is not uniformly romanized.** Measured by the share of Devanagari characters per
  comment, the training set is **75.2% Roman, 24.1% Devanagari, 0.8% mixed**. Every neural
  model in this project scores measurably higher on the Devanagari slice — see
  [Script sensitivity](#script-sensitivity).

---

## Method: the CodeMix DeepDefender pipeline (v1 study)

```
              TRAC-1 Hindi (kmi-linguistics/trac-1)
                              │
          normalize · dedup · decontaminate dev vs. train
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                                             ▼
   train (11,693)                         dev-select (1,001)   test-final (1,828)
        │                                  (all design decisions)   (touched once)
  StratifiedGroupKFold(5), grouped on normalized text
        │
┌───────┼─────────────┬─────────────────┬───────────────────┐
▼                      ▼                 ▼                   ▼
HingRoBERTa-mixed    XLM-R          IndicBERTv2         TF–IDF (word 1-2gram
(fine-tuned)      (fine-tuned)      (fine-tuned)         ⊕ char 2-5gram) + LR
        │                      │                 │                   │
        └──────────────────────┴─────────────────┴───────────────────┘
                                     │  out-of-fold probabilities
                                     ▼
                 ┌───────────────────────────────────────┐
                 │  3 combiners, 2 member sets:           │
                 │  stacking (multinomial LR, grid-CV)    │
                 │  majority vote                         │
                 │  soft vote  ← CodeMix DeepDefender      │
                 └───────────────────┬─────────────────────┘
                                     ▼
        scored once on test-final: McNemar + bootstrap, 3 seeds,
        error correlation + Yule's Q, per-script accuracy,
        288-sentence bias probe, SHAP over the full ensemble
```

### Members

| Member               | Checkpoint / method                                                                 |
|-----------------------|--------------------------------------------------------------------------------------|
| HingRoBERTa-mixed      | `l3cube-pune/hing-roberta-mixed` — XLM-R continued-pretrained on code-mixed text     |
| XLM-R                  | `xlm-roberta-base`                                                                    |
| IndicBERTv2             | `ai4bharat/IndicBERTv2-MLM-only`                                                      |
| TF–IDF                | word 1–2-grams (`min_df=2`) ⊕ char 2–5-grams (`min_df=3`), sublinear TF, `LogisticRegression(class_weight="balanced")` |

`HingRoBERTa-mixed` and `XLM-R` are kept together *specifically* because one is the other's
continued-pretrained descendant — that pair is the direct test of whether shared lineage
produces shared errors (it doesn't, see [below](#why-ensembling-doesnt-help-more)). `MuRIL` was
screened and excluded (55.28 weighted F1). `mBERT` from the earlier ensemble was dropped in
favor of `HingRoBERTa-mixed`, which is both code-mix-specific and the strongest single member.
The TF–IDF member is fit **per fold**, so its out-of-fold predictions line up with the
encoders' and it is a legitimate fourth stacking member, not a separate baseline.

### Training configuration (all three encoders)

| Hyperparameter               | Value                          |
|------------------------------|---------------------------------|
| Learning rate                 | 2e-5                            |
| Effective batch size          | 16 (auto-scaled to GPU VRAM)    |
| Max epochs                    | 8, early stopping (patience 2)   |
| Warmup                        | 8% linear                       |
| Weight decay                  | 0.01                             |
| Max sequence length           | 128 subwords (~5.5% truncated)  |
| Loss                          | class-weighted cross-entropy    |
| Checkpoint selection          | weighted F1, **not** eval loss  |
| Precision                     | bf16 (fp16 fallback)            |

Class imbalance is handled with weighted cross-entropy (`w_c = N / (K·n_c)`). Checkpoint
selection is deliberately on weighted F1: selecting on validation loss cost one encoder three
points in an earlier iteration, because under class-weighted loss the loss can *rise* while
accuracy improves as the model moves more examples across the decision boundary while growing
more confidently wrong on a minority of them.

### Combiners

Out-of-fold probabilities from the 5-fold loop feed three combiners, over two member sets
(the 3 encoders, and all 4 members):

- **Stacking** — multinomial Logistic Regression (`class_weight="balanced"`) on the
  concatenated probability vectors, regularization strength grid-searched by 5-fold CV
  (`C ∈ {0.1, …, 100}`; chosen `C = 0.1`, interior to the grid).
- **Majority vote** — each member casts one vote for its arg-max class.
- **Soft vote** — average the probability vectors, then arg-max. **CodeMix DeepDefender is the
  soft vote over all four members.**

All three combiners are trained only on training-set out-of-fold predictions and `dev-select`;
`test-final` is scored exactly once, after every design decision (member set, hyperparameters,
combiner) is already fixed.

---

## Results (v1 study)

On `test-final` (n = 1,828), seed 42. Full table including per-class F1 and per-script accuracy
in [`docs/RESULTS.md`](docs/RESULTS.md).

| System                                  | Acc (%) | Weighted F1 (%) | Macro F1 (%) |
|------------------------------------------|:-------:|:---------------:|:------------:|
| **CDD — Soft vote (3 encoders + TF-IDF)** | **66.58** | **66.65**      | **66.48**    |
| Majority vote (3 encoders + TF-IDF)      | 66.36   | 66.40            | 65.62        |
| Majority vote (3 encoders)               | 66.30   | 66.39            | 66.10        |
| Soft vote (3 encoders)                   | 66.19   | 66.25            | 66.10        |
| Stacking (3 encoders + TF-IDF)           | 66.30   | 66.23            | 66.24        |
| HingRoBERTa-mixed (best single encoder)  | 65.81   | 65.81            | 65.53        |
| Stacking (3 encoders)                    | 65.54   | 65.39            | 65.29        |
| TF–IDF                                    | 63.46   | 63.58            | 62.78        |
| XLM-R                                     | 63.35   | 63.41            | 62.86        |
| IndicBERTv2                               | 61.43   | 61.52            | 61.33        |

Over three seeds (42, 43, 44), CDD averages **66.92 ± 0.24 weighted F1**, ranking first in
every seed. For reference, the best TRAC-1 shared-task submissions reached 0.64 weighted F1 on
the official Hindi Facebook test set — a different evaluation set, so the comparison is
indicative only, not a direct one.

**Confusion matrix, CDD, test-final:**

```
            pred CAG   pred NAG   pred OAG
true CAG        496         77        186
true NAG         93        201         17
true OAG        216         22        520
```

Of CDD's 611 errors, **402 (65.8%) are CAG↔OAG confusions** — the covert/overt boundary — while
`NAG`, the minority class, accounts for only 34.2% of errors despite being 18.4% of the data.
Isolating the two decisions with a TF–IDF probe: separating `NAG` from the aggressive classes
reaches 85.2% alone; separating `CAG` from `OAG` alone reaches only 68.2% against a 50% chance
rate. An 85% first decision composed with a 68% second, over a corpus that is 82% aggressive,
predicts almost exactly the ~62–67% region every system in the table above occupies. **The
benchmark's ceiling is largely a restatement of how hard the covert/overt distinction is, not a
modeling failure.**

---

## Is the ensemble gain real?

This is the project's central methodological finding, and it's reported here rather than
smoothed over.

**No combiner is statistically distinguishable from any other, or from the best single
encoder, in any seed.** Paired comparisons on `test-final` (McNemar's exact test + 5,000-sample
bootstrap):

| A | B | Δ acc (pp) | 95% CI | McNemar p |
|---|---|:---:|:---:|:---:|
| Stacking (3 enc.) | Majority vote (3 enc.) | −0.75 | [−2.13, 0.66] | 0.324 |
| Stacking (3 enc.) | Soft vote (3 enc.) | −0.65 | [−1.86, 0.49] | 0.319 |
| Majority vote (3 enc.) | HingRoBERTa-mixed (best single) | +0.47 | [−1.09, 2.13] | 0.594 |
| Stacking (4) | Majority vote (4) | −0.06 | [−1.75, 1.64] | 1.000 |
| Stacking (4) | Soft vote (4) | −0.28 | [−1.42, 0.88] | 0.707 |
| Majority vote (4) | HingRoBERTa-mixed (best single) | +0.53 | [−1.31, 2.30] | 0.589 |
| Majority vote (4) | Majority vote (3 enc.) | +0.06 | [−1.15, 1.26] | 1.000 |

Every interval contains zero; every p-value exceeds 0.3. Repeating the full pipeline under
seeds 43 and 44 (holding out-of-fold predictions fixed, only re-seeding the full-data refits)
shows CDD's margin over the best single encoder is remarkably *stable* — **+0.77, +0.82, +0.77
points across the three seeds** — yet McNemar returns **p = 0.393, 0.369, 0.403** on those same
comparisons every time. Two of the seven comparisons in the table even **reverse sign between
seeds**, meaning their ordering in the results table is noise, not signal.

A stable effect with a failing significance test is a **power problem, not a contradiction**.
McNemar's test is driven by discordant pairs, of which `test-final` supplies only 278 (15.2% of
items). Detecting a +0.77-point advantage at 80% power and α = 0.05 needs roughly 3,060
discordant pairs — at the observed rate, an evaluation set of about **20,000 comments, or
~11× what this 1,828-comment benchmark provides.**

**Practical takeaway:** the one-to-two-point ensemble gains routinely reported on TRAC-1-scale
benchmarks are, in general, below what benchmarks this size can resolve — whichever direction
they point. CDD is still the best point estimate found in this project, and is the model this
repository ships, but its advantage over simply fine-tuning `HingRoBERTa-mixed` alone should
not be oversold.

---

## Why ensembling doesn't help more

The natural explanation for a null significance result would be that the members are too
similar to disagree. **The data reject that explanation.** The four members disagree on
23.2–28.2% of test items, and an oracle that always picked a correct member would reach
**85.07% accuracy** (80.47% over the three encoders alone) against a best single model of
65.81 — over 19 points of headroom exists in principle.

What no combiner can do is **identify which member to trust on which item.** Error-indicator
correlations between members range from **0.400 to 0.505**, and Yule's Q on the same pairs
ranges from **0.704 to 0.815** (values near 1 indicate errors that co-occur almost
deterministically):

|                     | HingRo-mix | XLM-R | IndicBERTv2 | TF–IDF |
|---------------------|:---:|:---:|:---:|:---:|
| **HingRo-mix**       | —    | 0.483 | 0.478 | 0.409 |
| **XLM-R**            | 0.483 | —    | 0.505 | 0.439 |
| **IndicBERTv2**      | 0.478 | 0.505 | —    | 0.400 |
| **TF–IDF**            | 0.409 | 0.439 | 0.400 | —    |

Two things stand out. **Shared lineage does not predict shared errors:** `HingRoBERTa-mixed`
and its own continued-pretrained ancestor `XLM-R` correlate at 0.483 — *lower* than the 0.505
between `XLM-R` and the architecturally different `IndicBERTv2`. And the **linear TF–IDF
model is barely less correlated with the transformers (0.400–0.439) than the transformers are
with each other.** Error coincidence is a property of the *items* — a subset of this corpus is
hard for everything, including a bag of character n-grams — not a property of which
architecture is looking at them. "Diversify your architectures" is not, in this case,
actionable advice.

---

## Script sensitivity

Measured on `test-final` (1,377 Roman, 424 Devanagari, 27 mixed comments):

| System                        | Roman acc. | Devanagari acc. | Δ      |
|--------------------------------|:----------:|:----------------:|:------:|
| CDD (soft vote, 4)              | 65.12      | 70.81             | +5.69  |
| Majority vote (3 encoders)      | 64.53      | 71.72             | +7.19  |
| HingRoBERTa-mixed               | 64.83      | 68.55             | +3.72  |
| XLM-R                           | 62.06      | 66.97             | +4.91  |
| IndicBERTv2                     | 58.72      | 70.14             | +11.42 |
| TF–IDF                          | 63.30      | 63.57             | +0.27  |

Every neural model scores higher on Devanagari by 3.7–11.4 points, while the script-blind
TF–IDF model is nearly flat (+0.27). This tracks native-script pretraining: `IndicBERTv2` gains
the most and is actually the *best* of the three encoders on the Devanagari slice, despite
ranking last overall — it earns its place in the ensemble by being strongest on roughly a
quarter of the data, not by aggregate accuracy.

---

## Explainability (SHAP)

SHAP is applied to **CodeMix DeepDefender as a single function** (the soft-vote average over
all four members), not to one encoder in isolation, so the attributions describe the system
that is actually deployed. A `shap.maskers.Text` masker perturbs tokens and the ensemble is
queried as one black box, producing per-token Shapley values for each class on a stratified
sample of correctly-classified `test-final` comments. Because 65.8% of CDD's errors sit on the
CAG/OAG boundary, the question the notebook investigates is whether the ensemble keys on
different evidence for the two aggressive classes or the same evidence at different intensity.
See notebook `08`, Section 19, for the per-class token tables and two worked examples.

---

## Identity-bias probe

Small hand-written probes (four or eight sentences) are the norm in this literature, and this
project shows why they're not sensitive enough to catch the problem. We built **288 templated
sentences**: 24 identity terms across religion, region, nationality and gender, crossed with 10
neutral predicates (`woh {t} hai`, `mera dost {t} hai`, `he is a {t}`, …), plus 48 matched
**hostile controls** (`{t} log bahut bakwas hote hain`) — the controls matter, since a model
that flags nothing would otherwise score a perfect false-positive rate.

| Group        | False-positive rate (neutral sentences) | Hostile controls detected |
|---------------|:----------------------------------------:|:--------------------------:|
| Nationality   | **26.0%**                                 | 100.0%                     |
| Religion      | 17.1%                                     | 100.0%                     |
| Region        | 12.5%                                     | 100.0%                     |
| Gender        | 5.0%                                      | 87.5%                      |

CDD catches 87–100% of hostile controls, so it is not indiscriminately flagging identity
mentions — but it labels **over a quarter of neutral sentences mentioning a nationality as
aggressive.** The most-flagged terms are *Pakistani* (7 neutral sentences), *Muslim* (4), and
*Kashmiri* (3), on sentences such as *"meri dost Pakistani hai"* ("my friend is Pakistani").
This tracks politically charged identities co-occurring with aggression in the corpus's
domain (Indian political Facebook discussion). For comparison, an eight-sentence probe of the
kind typically reported in this literature (four religion terms, two templates, two controls)
returns **zero** false positives on this same model — the measurement instrument, not the
model, is why smaller probes report no bias.

---

## Earlier exploratory notebooks (01–07)

Kept for transparency; superseded by notebook `08` in every respect (evaluation protocol,
member selection, and reported numbers).

| # | Notebook | Approach |
|---|----------|----------|
| 01 | `01_cnn_bilstm_roberta_embeddings` | CNN + BiLSTM over frozen RoBERTa embeddings |
| 02 | `02_xlmr_base_finetuned` | Fine-tuned XLM-RoBERTa-base |
| 03 | `03_indicbert_base_finetuned` | Fine-tuned IndicBERTv2 |
| 04 | `04_mbert_base_finetuned` | Fine-tuned mBERT |
| 05 | `05_muril_base_finetuned` | Fine-tuned MuRIL-base |
| 06 | `06_xlmr_bilstm_attention_advanced_normalization` | XLM-R + BiLSTM + attention + NAG augmentation |
| 07 | `07_final_xim_bert_stack_ensemble` | First ensemble: XLM-R + IndicBERT + mBERT → Logistic Regression meta-classifier. Reported 68.0% accuracy on a single, uncorrected dev split — no decontamination, no grouped folds, no significance testing, no seed repetition. This is the result that prompted rebuilding the evaluation protocol for notebook `08`. |

---

## Getting started

### Final system (CDD-v2.1): notebook 10 in Colab

1. Open `notebooks/10_CDD_v2.1.ipynb` in Colab and pick a GPU runtime (T4 is enough; about 4–5 h to the main
   results, plus about 2.3 h per extra seed).
2. `Run all`. Data comes from `Datasets/` (fetched by the notebook), every model is cached in `MyDrive/cdd_v21`,
   and a rerun after a disconnect resumes from the cache. Notebook `09`'s folder `MyDrive/cdd_v2` is needed only
   for the v2.0 comparison.
3. The notebook exports `cdd_v21_results.zip`, whose contents are in [`results/v2.1/`](results/v2.1/).

To classify new text with the trained models:

```bash
python src/inference.py --models-dir /path/to/cdd_v21 "tu bahut bakwas aadmi hai"
```

### v1 study: Option A — Google Colab (matches how notebook 08 was built)

1. Open `notebooks/08_CodeMix_DeepDefender_Final.ipynb` in Colab.
2. `Runtime → Change runtime type → L4 GPU` (or any CUDA GPU with ≥14 GB VRAM; batch size
   auto-scales to what's available).
3. `Run all`. The notebook downloads the dataset itself, and caches every stage to
   `MyDrive/xim_v4_final`, so a disconnect only costs the step in flight. From cold, the full
   pipeline (encoders + significance testing + seed variance + SHAP) takes roughly 3 hours; from
   a warm cache, minutes.

### Option B — Local / server with a CUDA GPU

```bash
git clone https://github.com/YashKumarSharma646/CodeMix-DeepDefender.git
cd CodeMix-DeepDefender

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab   # then open notebooks/08_CodeMix_DeepDefender_Final.ipynb
```

Drop the `google.colab`-specific drive-mount cell and point the dataset download / cache paths
at a local directory; everything else runs unmodified. A GPU with ≥12 GB VRAM is enough; on CPU
the fine-tuning stage is impractically slow.

[`src/inference.py`](src/inference.py) reloads the three saved encoders plus the TF–IDF pipeline and runs
CDD on new text. `--version v2.1` (default) uses the final stacking system, with models from a run of notebook
`10` (`MyDrive/cdd_v21`). `--version v1` reproduces v1's soft vote, with models from notebook `08`.

---

## Limitations

These points refer to the v1 study. The final system's limitations (single seed, Twitter domain shift, the
ensemble re-adding identity bias) are listed in [`docs/RESULTS_v2.1.md`](docs/RESULTS_v2.1.md#10-limitations).

- **Not the official TRAC-1 test sets.** Results are on the TRAC-1 *development* split
  (re-split into `dev-select` / `test-final`), since the official Facebook and Twitter test
  sets are not distributed with the training data. Figures here are not directly comparable to
  the officially published 0.64 / 0.50.
- **Seed variance covers refits only** — out-of-fold predictions are held fixed across seeds
  43/44, so seed variance is a lower bound on true end-to-end variance.
- **The bias probe is templated,** not sampled from real traffic — it establishes that the
  false-positive behavior exists, not its frequency in production use.
- **The claim that error coincidence is item-driven, not model-driven, rests on four members.**
  A fifth structurally different member could still change the picture.
- **Text only.** No handling of images/memes, audio, or conversational context.
- **Three-way labels only.** `CAG` / `OAG` / `NAG` — no distinction between threats, insults,
  profanity, or targeted harassment.

---

## Authors

Capstone project, Thapar Institute of Engineering & Technology, Patiala.

- Yash Kumar Sharma
- Saksham Tiwari
- Aditya Tomar
- Piyajot Jindal
- Kashish

---

## Associated papers

Two research papers based on this work are in preparation and not yet published:

- *"CodeMix DeepDefender: An Explainable, Fairness-Audited Ensemble for Aggression Detection in
  Hindi–English Code-Mixed Text"* — the system paper: architecture, training, results, SHAP and
  the bias probe.
- *"Disagreement Without Benefit: Ensemble Limits, Script Sensitivity and Identity Bias in
  Hindi–English Code-Mixed Aggression Detection"* — the methodology paper: the significance
  testing, power analysis, and error-diversity results that motivate treating the ensemble's
  margin as unresolved rather than proven.

---

## License

Code in this repository is released under the [MIT License](LICENSE). The datasets are **not** covered by the MIT
license. TRAC-1 (`data/`, `Datasets/agr_hi_*.csv`) and the external corpora in `Datasets/` are redistributed for
academic, non-commercial research only, under their original terms. Several are non-commercial or research-only;
see the licence table in [`Datasets/README.md`](Datasets/README.md) and cite the original papers.
