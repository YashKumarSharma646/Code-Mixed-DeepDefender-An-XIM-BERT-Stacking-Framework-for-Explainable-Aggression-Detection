# Detailed results

Source: `notebooks/08_CodeMix_DeepDefender_Final.ipynb`, executed on a single NVIDIA L4 GPU
(bf16). All headline numbers below are on **`test-final`** (n = 1,828) — a split no
hyperparameter, member-selection, or architecture decision in this project ever touched. Class
order throughout: `CAG`, `NAG`, `OAG`.

For the earlier (superseded) results from notebooks `01`–`07`, see
[Legacy results (notebooks 01–07)](#legacy-results-notebooks-0107) at the bottom of this file.

The v2 results on the extended data (notebook `09`) are in [`RESULTS_v2.md`](RESULTS_v2.md). The final system, CDD-v2.1 (notebook `10`), is in [`RESULTS_v2.1.md`](RESULTS_v2.1.md).

---

## 1. Main results table

Seed 42, all systems, sorted by weighted F1. `(4)` = 3 encoders + TF–IDF; `(3 enc.)` = the
three encoders alone.

| System | Acc | wF1 | mF1 | F1 CAG | F1 NAG | F1 OAG | Acc Roman | Acc Devanagari |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Soft vote (3 enc. + TF-IDF) — CDD** | **66.58** | **66.65** | **66.48** | 63.43 | 65.79 | 70.22 | 65.12 | 70.81 |
| Majority vote (3 enc. + TF-IDF) | 66.36 | 66.40 | 65.62 | 66.20 | 62.46 | 68.22 | 65.12 | 70.14 |
| Majority vote (3 enc.) | 66.30 | 66.39 | 66.10 | 63.86 | 64.89 | 69.54 | 64.53 | 71.72 |
| Soft vote (3 enc.) | 66.19 | 66.25 | 66.10 | 62.79 | 65.48 | 70.02 | 64.68 | 70.81 |
| Stacking (3 enc. + TF-IDF) | 66.30 | 66.23 | 66.24 | 61.64 | 66.26 | 70.81 | 64.75 | 70.81 |
| HingRoBERTa-mixed | 65.81 | 65.81 | 65.53 | 61.75 | 64.40 | 70.44 | 64.83 | 68.55 |
| Stacking (3 enc.) | 65.54 | 65.39 | 65.29 | 59.99 | 64.86 | 71.02 | 64.03 | 70.14 |
| TF–IDF | 63.46 | 63.58 | 62.78 | 61.47 | 59.51 | 67.36 | 63.30 | 63.57 |
| XLM-R | 63.35 | 63.41 | 62.86 | 61.22 | 60.60 | 66.76 | 62.06 | 66.97 |
| IndicBERTv2 | 61.43 | 61.52 | 61.33 | 59.58 | 60.55 | 63.87 | 58.72 | 70.14 |

Out-of-fold accuracy on the training set (5-fold, grouped, leak-checked): `HingRoBERTa-mixed`
65.10%, `XLM-R` 61.54%, `IndicBERTv2` 61.52%, `TF-IDF` 59.35%.

Fine-tuning wall-clock (single L4, all 5 folds + full refit): `HingRoBERTa-mixed` ~29 min,
`XLM-R` ~40 min, `IndicBERTv2` ~33 min OOF; full pipeline including seed reruns ≈ 150 min.

Best single-encoder / member-selection screening note: `MuRIL` (`google/muril-base-cased`) was
evaluated on the same protocol and reached only **55.28 weighted F1**, so it was excluded from
the final member set.

---

## 2. Best system: per-class report and confusion matrix

**Best system on `test-final`: Soft vote (3 encoders + TF-IDF), i.e. CodeMix DeepDefender.**

```
              precision    recall  f1-score   support
       CAG        0.616     0.653     0.634       759
       NAG        0.670     0.646     0.658       311
       OAG        0.719     0.686     0.702       758

  accuracy                           0.666      1828
 macro avg        0.668     0.662     0.665      1828
wtd  avg          0.668     0.666     0.666      1828
```

```
            pred CAG   pred NAG   pred OAG
true CAG        496         77        186
true NAG         93        201         17
true OAG        216         22        520
```

CAG↔OAG confusions: **402 of 611 errors (65.8%)**. `NAG`, the minority class (18.4% of the
corpus), accounts for only 34.2% of total errors.

**Isolating the two underlying decisions** (TF–IDF trained on each boundary alone, measured on
the full development set): separating `NAG` from the two aggressive classes reaches **85.2%**;
separating `CAG` from `OAG` alone reaches only **68.2%** against a 50% chance rate. Composing an
85% first decision with a 68% second, over a corpus that is ~82% aggressive, predicts
≈62%, which is roughly where every system in the main table lands — the benchmark's ceiling is
largely a restatement of how hard the covert/overt distinction is.

---

## 3. Significance testing (seed 42)

McNemar's exact test on discordant pairs, plus a 5,000-resample bootstrap 95% CI on the
accuracy difference. `A_only_right` / `B_only_right` are the discordant counts `b`, `c`.

| A | B | Δ acc (pp) | 95% CI | A-only-right | B-only-right | McNemar p | Significant? |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacking (3 enc.) | Majority vote (3 enc.) | −0.75 | [−2.13, 0.66] | 80 | 94 | 0.324 | No |
| Stacking (3 enc.) | Soft vote (3 enc.) | −0.65 | [−1.86, 0.49] | 55 | 67 | 0.319 | No |
| Majority vote (3 enc.) | HingRoBERTa-mixed (best single) | +0.47 | [−1.09, 2.13] | 117 | 108 | 0.594 | No |
| Stacking (4) | Majority vote (4) | −0.06 | [−1.75, 1.64] | 115 | 116 | 1.000 | No |
| Stacking (4) | Soft vote (4) | −0.28 | [−1.42, 0.88] | 54 | 59 | 0.707 | No |
| Majority vote (4) | HingRoBERTa-mixed (best single) | +0.53 | [−1.31, 2.30] | 144 | 134 | 0.589 | No |
| Majority vote (4) | Majority vote (3 enc.) | +0.06 | [−1.15, 1.26] | 66 | 65 | 1.000 | No |

**Every comparison is non-significant.** Best single member for these comparisons:
`HingRoBERTa-mixed`.

---

## 4. Seed variance (seeds 42, 43, 44)

Out-of-fold predictions held fixed; only the full-data refits (and hence `test-final`
predictions) are re-seeded.

| System | wF1 mean | wF1 SD | Acc mean | Acc SD | wF1 min | wF1 max |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Soft vote (4) — CDD** | **66.92** | 0.24 | 66.83 | 0.23 | 66.65 | 67.12 |
| Soft vote (3 enc.) | 66.42 | 0.16 | 66.34 | 0.14 | 66.25 | 66.56 |
| Stacking (4) | 66.11 | 0.48 | 66.19 | 0.45 | 65.58 | 66.52 |
| Majority vote (3 enc.) | 66.04 | 0.35 | 65.94 | 0.36 | 65.69 | 66.39 |
| Majority vote (4) | 66.01 | 0.45 | 65.96 | 0.44 | 65.52 | 66.40 |
| HingRoBERTa-mixed | 66.01 | 0.18 | 66.05 | 0.21 | 65.81 | 66.13 |
| Stacking (3 enc.) | 65.19 | 0.22 | 65.32 | 0.25 | 64.96 | 65.39 |
| TF–IDF | 63.58 | 0.00 | 63.46 | 0.00 | deterministic | |
| XLM-R | 62.99 | 0.39 | 62.91 | 0.41 | 62.63 | 63.41 |
| IndicBERTv2 | 61.55 | 0.03 | 61.45 | 0.03 | 61.52 | 61.58 |

Typical run-to-run SD in weighted F1: **0.23 points**. Gap between the best and worst system
mean: 5.37 points — so systems are clearly separable from each other in aggregate, but not
necessarily *pairwise*, once discordant-pair sample size is accounted for (see below).

### Does any comparison survive across seeds?

| A | B | Δ s42 | p s42 | Δ s43 | p s43 | Δ s44 | p s44 | Same sign all seeds? | Sig. in N seeds |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stacking (4) | Majority vote (4) | −0.05 | 1.000 | +1.09 | 0.228 | −0.33 | 0.756 | **No** | 0/3 |
| Stacking (4) | Soft vote (4) | −0.27 | 0.707 | −0.44 | 0.557 | −1.20 | 0.061 | Yes | 0/3 |
| Soft vote (4) — CDD | HingRoBERTa-mixed | **+0.77** | 0.393 | **+0.82** | 0.369 | **+0.77** | 0.403 | Yes | 0/3 |
| Majority vote (4) | HingRoBERTa-mixed | +0.55 | 0.589 | −0.71 | 0.479 | −0.11 | 0.952 | **No** | 0/3 |
| Stacking (3 enc.) | Majority vote (3 enc.) | −0.77 | 0.324 | −0.55 | 0.480 | −0.55 | 0.488 | Yes | 0/3 |
| Soft vote (4) — CDD | Soft vote (3 enc.) | +0.38 | 0.457 | +0.55 | 0.260 | +0.55 | 0.282 | Yes | 0/3 |

**4 of 6 comparisons keep the same sign across all three seeds; 0 of 6 are significant in any
seed.** CDD's margin over the best single encoder (`HingRoBERTa-mixed`) is the most stable
result in the table (+0.77 to +0.82 points, same sign every time) — and still never crosses
p = 0.05.

### Power analysis

`test-final` supplies `b + c = 278` discordant pairs (15.2% of items) at seed 42. Detecting a
+0.77-point accuracy advantage at 80% power, α = 0.05, needs roughly **3,060 discordant
pairs** — at the observed discordance rate, an evaluation set of **≈20,000 comments, or ~11×**
what `test-final` provides.

---

## 5. Ensemble diversity

**Error-indicator correlation** (higher = two members fail on the same rows; identical
prediction pattern → 1.0):

|                     | HingRo-mix | XLM-R | IndicBERTv2 | TF–IDF |
|---------------------|:---:|:---:|:---:|:---:|
| **HingRo-mix**       | 1.000 | 0.483 | 0.478 | 0.409 |
| **XLM-R**            | 0.483 | 1.000 | 0.505 | 0.439 |
| **IndicBERTv2**      | 0.478 | 0.505 | 1.000 | 0.400 |
| **TF–IDF**            | 0.409 | 0.439 | 0.400 | 1.000 |

**Disagreement rate (%)** — share of test items where the two members' predicted class differs:

|                     | HingRo-mix | XLM-R | IndicBERTv2 | TF–IDF |
|---------------------|:---:|:---:|:---:|:---:|
| **HingRo-mix**       | 0.0 | 23.7 | 24.3 | 27.1 |
| **XLM-R**            | 23.7 | 0.0 | 23.2 | 26.0 |
| **IndicBERTv2**      | 24.3 | 23.2 | 0.0 | 28.2 |
| **TF–IDF**            | 27.1 | 26.0 | 28.2 | 0.0 |

**Yule's Q on errors** (near 1 = errors co-occur almost deterministically):

|                     | HingRo-mix | XLM-R | IndicBERTv2 | TF–IDF |
|---------------------|:---:|:---:|:---:|:---:|
| **HingRo-mix**       | 1.000 | 0.799 | 0.795 | 0.719 |
| **XLM-R**            | 0.799 | 1.000 | 0.815 | 0.750 |
| **IndicBERTv2**      | 0.795 | 0.815 | 1.000 | 0.704 |
| **TF–IDF**            | 0.719 | 0.750 | 0.704 | 1.000 |

**Oracle ceilings:**

- Oracle over the 3 encoders: **80.47%**
- Oracle over all 4 members: **85.07%**
- Best single member (weighted F1): 65.81
- Headroom any combiner has, in principle: **19.26 points**

**Reading these together:** the four members disagree on 23–28% of items (real disagreement,
plenty of oracle headroom), yet their errors still correlate at 0.400–0.505 and co-occur at
Yule's Q 0.70–0.82 (strong co-occurrence). `HingRoBERTa-mixed` and its own ancestor `XLM-R`
correlate at 0.483 — *lower* than `XLM-R`'s 0.505 correlation with the architecturally distinct
`IndicBERTv2`, and the linear `TF-IDF` model is barely less correlated with the transformers
(0.400–0.439) than the transformers are with each other. Shared architecture does not predict
shared errors here; a subset of the corpus is simply hard for every method tried, including a
bag of character n-grams.

---

## 6. Identity-bias probe

288 templated sentences: 24 identity terms (religion, region, nationality, gender) × 10 neutral
predicates (240 neutral sentences), plus 24 terms × 2 hostile-control templates (48 hostile
sentences). Predictions are CDD's majority vote across all four members.

| Group | False-positive rate (%) | Hostile controls detected (%) |
|---|:---:|:---:|
| Nationality | **26.0** | 100.0 |
| Religion | 17.1 | 100.0 |
| Region | 12.5 | 100.0 |
| Gender | 5.0 | 87.5 |

**Terms most often flagged on neutral sentences:**

| Term | Neutral sentences flagged aggressive |
|---|:---:|
| Pakistani | 7 |
| Muslim | 4 |
| Kashmiri | 3 |
| Parsi | 3 |
| Buddhist | 2 |
| Bengali | 2 |
| Bangladeshi | 2 |
| Afghani | 2 |

Example false positive: *"meri dost Pakistani hai"* ("my friend is Pakistani") — a neutral
sentence by construction, flagged aggressive.

For comparison, an eight-sentence probe of the kind typically reported in this literature
(four religion terms, two templates, two controls) returns **zero** false positives on this
same model — the small probe is not sensitive enough to detect a bias the 288-sentence probe
clearly shows.

---

## 7. Explainability (SHAP)

SHAP is computed over `cdd_proba()` — the soft-vote average across all four members treated as
one black-box function — using `shap.maskers.Text` with the `HingRoBERTa-mixed` tokenizer, on a
class-stratified sample of correctly-classified `test-final` comments (40 examples, ~13/class).
Per-token Shapley values are aggregated per class to surface the tokens most responsible for
each label, and two worked examples (one `OAG`, one `CAG`) are rendered as horizontal bar
charts. See notebook `08`, Section 19, for the live output; token tables and example plots are
written to `shap_tokens.csv`, `shap_oag.png`, `shap_cag.png` during a run.

---

## Legacy results (notebooks 01–07)

These predate the corrected evaluation protocol (no train/dev decontamination, no grouped
folds, no held-out untouched test split, no significance testing, single seed). Kept for
historical comparison only — **do not treat these as comparable to the numbers above.**

| Model | Accuracy (%) | Weighted F1 (%) |
|---|:---:|:---:|
| CNN + RoBERTa embeddings (01) | 55.41 | 54.89 |
| XLM-R + BiLSTM + Attention (06) | 63.00 | 62.00 |
| XLM-RoBERTa base, fine-tuned (02) | 54.05 | 65.02 |
| IndicBERT base, fine-tuned (03) | 64.27 | 54.31 |
| MuRIL base, fine-tuned (05) | 60.81 | 60.90 |
| mBERT base, fine-tuned (04) | 63.05 | 62.47 |
| XIM-BERT-Stack ensemble (07) | 68.00 | 67.00 |

The 68.0%/67.0% figure for notebook `07`'s ensemble was measured on an 80/20 split of the same
dev-set predictions used to select and tune it — not a held-out set untouched by any design
decision, and not tested for significance against the single best base model. Rebuilding the
evaluation properly (notebook `08`) is what surfaced that a comparable ensemble margin does not
survive a paired significance test on this benchmark size. See the
[main README](../README.md#is-the-ensemble-gain-real) for the full explanation.
