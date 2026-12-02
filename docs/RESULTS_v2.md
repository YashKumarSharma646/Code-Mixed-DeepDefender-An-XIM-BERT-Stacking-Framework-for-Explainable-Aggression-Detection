# CodeMix DeepDefender v2.0 — results on extended data (notebook 09)

Full run of [`notebooks/09_CDD_v2_Extended_Data.ipynb`](../notebooks/09_CDD_v2_Extended_Data.ipynb) on a Colab T4
(`QUICK=False`, seeds 42, 43, 44). Raw tables and figures are in [`results/v2/`](../results/v2/), and the data
splits are documented in [`Datasets/DATA_SPLITS.txt`](../Datasets/DATA_SPLITS.txt). All scores are weighted F1 (%).

**Setup in one paragraph.** One combined training set (66,165 rows): TRAC-1 train, 11 external human-labelled
Hinglish corpora (labels either already in TRAC's scheme, *direct*, or converted to it, *mapped*), and 18,000
template-generated rows. Rows are loss-weighted by label quality (TRAC-1 / direct 1.0, mapped 0.5, synthetic 0.3).
Members: HingRoBERTa-mixed, XLM-R, IndicBERTv2 (3 epochs each) and a TF-IDF model. The combiner was chosen by 5-fold
CV on two decision sets (TRAC-1 dev_select and TRAC-2 dev); stacking won. Four real test sets, ~5k comments, were
never used for any choice.

## 1. Main results

| System | test_final (1,828) | TRAC-1 gold FB (893) | TRAC-1 gold TW (1,158) | TRAC-2 test (1,110) | **Pooled (4,989)** |
|---|---:|---:|---:|---:|---:|
| **CDD-v2 (stacking)**, seed 42 | 65.17 | 68.03 | 44.10 | 74.88 | **64.59** |
| CDD-v2, mean ± SD of 3 seeds | 64.94 ± 0.65 | 68.23 ± 0.38 | 45.38 ± 1.71 | 74.88 ± 0.40 | **64.73 ± 0.17** |
| Best single member (HingRoBERTa) | 62.35 | 67.97 | 42.42 | 73.65 | 63.19 |
| Soft vote (v1's combiner) | 64.27 | 68.57 | 41.06 | 72.43 | 63.53 |
| TF-IDF only | 61.15 | 62.38 | 35.00 | 69.29 | 59.50 |
| *2018 shared task, best team* | — | *64.0* | *50.0* | — | — |

The TRAC-1 gold columns are subsets of the official test sets (the dataset builder kept 893 of 970 FB comments and
1,158 of 1,194 tweets), so the shared-task comparison is indicative only.

## 2. Is the gain real?

Pre-registered comparisons, McNemar exact test, Holm-corrected on the pooled set:

| Comparison (pooled) | Δ accuracy | 95% CI | p (Holm) | Significant in seeds |
|---|---:|---|---:|---|
| CDD-v2 vs best single member | +1.30 | [0.32, 2.26] | 0.017 | 2 of 3 (same sign in all 3) |
| CDD-v2 vs soft vote | +0.88 | [0.06, 1.70] | 0.035 | 3 of 3 |

Unlike v1 (where the ensemble gain was not significant on 1,828 comments), the larger pooled test set resolves it.

**v2 vs v1 on the same 1,828 `test_final` comments:** 65.17 vs 66.65 (v1, seed 42), Δ accuracy −1.53, 95% CI
[−3.50, 0.38], McNemar p = 0.14. The extra data did **not** improve the in-domain TRAC-1 score. Whether that is the
data or the training recipe was not tested in this run, because the TRAC-only control was off. Notebook 10 tests it.

## 3. Where it fails

Per-class F1 on the pooled tests: CAG 60.1, NAG 62.4, OAG 69.2. CAG precision is 0.50 against recall 0.75, so the
model over-predicts covert aggression. 58% of all errors are CAG↔OAG confusions.

![confusion matrices](../results/v2/figures/cdd_v2_confusion.png)

* **Twitter collapses to CAG:** 941 of 1,158 tweets are predicted CAG, including 360 of 453 OAG and 223 of 330 NAG
  tweets. TRAC-1 never had Twitter training data, and neither decision set contained Twitter.
* **YouTube (TRAC-2) shows the opposite bias:** CAG F1 is only 35, and most true CAG comments are predicted NAG.
* **Not a script problem.** Within every test set Devanagari accuracy is equal to or higher than Roman (TW: 50.5 vs
  44.8). Devanagari only looks worse when pooled, because most Devanagari comments are in the hardest set (Twitter).

## 4. Ensemble diversity

Error correlation between members 0.50–0.61, Yule's Q 0.81–0.90, oracle accuracy 79.2%. The members fail on fairly
similar comments, but there is still a lot of headroom between the ensemble (63.9% accuracy) and the oracle.

## 5. Explainability

* **SHAP over the whole ensemble is faithful:** removing each comment's top-20% SHAP tokens drops the predicted-class
  probability by 0.259 on average, against 0.047 for removing the same number of random tokens (5.5×, Wilcoxon
  p ≈ 9 × 10⁻¹¹, n = 60).
* **What it relies on:** abusive terms push toward OAG. Political names (`modi`, `pak`, `rahul`) push toward CAG
  and OAG, a topic shortcut rather than evidence of aggression.
* **Integrated Gradients is not yet reliable:** the completeness gap is 0.23 (median) and 1.50 (max), where it should
  be near 0. 32 integration steps were too few. Notebook 10 uses 128.

![SHAP tokens](../results/v2/figures/shap_tokens.png)

## 6. Fairness

**288-sentence identity probe**: share of *neutral* identity sentences flagged as aggressive. All hostile control
sentences were detected (100%) by both systems.

| Group | CDD-v2 | HingRoBERTa (v2) | v1 CDD (reference) |
|---|---:|---:|---:|
| Religion | 15.7 | 14.3 | — |
| Gender | 15.0 | 10.0 | — |
| Nationality | 6.0 | 2.0 | 26 |
| Region | 3.8 | 1.2 | — |

* The extended data fixed v1's worst bias: nationality false flags fell from 26% to 6%.
* The most-flagged neutral terms are `Christian`, `aurat` and `Muslim`.
* **Ensembling adds bias:** CDD-v2 flags more than its best member in every group. Counterfactual identity swaps on
  real test comments change CDD-v2's label 8.1% of the time (HingRoBERTa: 6.1%).
* On real test comments, non-aggressive comments that mention an identity group are flagged 63–73% of the time,
  against 43% overall. These groups are small (6–24 comments), so the estimate is uncertain.

## 7. Robustness

Prediction consistency under perturbation (600 `test_final` comments): elongation 94.8%, filler word 92.2%, vowel
dropping 90.0%, typos 88.7%, script swap 98.2%; the fork's 55 hand-made cases 92.0%. Accuracy drops at most 3.2 points.

## 8. What v2.1 (notebook 10) changes in response

| Finding | Change |
|---|---|
| Twitter collapse, no Twitter decision data | ~290 TRAC-1 Twitter tweets become a decision set; ~870 stay test-only |
| CAG bias, political-topic shortcut | data-mix ablation: mapped data down-weighted or removed, synthetic down-weighted, chosen on decision sets |
| Identity false flags, ensemble amplifies them | counterfactual identity augmentation, adopted only if it lowers false flags without costing accuracy |
| −1.5 vs v1 on test_final | two-stage training (TRAC-1 fine-tune at the end), chosen on decision sets; TRAC-only control on |
| Encoders still improving at epoch 3 | 4 epochs |
| IG completeness gap | 128 IG steps |
