# CodeMix DeepDefender v2.1 — final results (notebook 10)

Full run of [`notebooks/10_CDD_v2.1.ipynb`](../notebooks/10_CDD_v2.1.ipynb) on a Colab T4 (`QUICK=False`, seed 42).
Raw tables and figures are in [`results/v2.1/`](../results/v2.1/), the splits in
[`Datasets/DATA_SPLITS.txt`](../Datasets/DATA_SPLITS.txt) (section 9). All scores are weighted F1 (%). v2.1 was
designed in response to the v2.0 results ([`RESULTS_v2.md`](RESULTS_v2.md)). **CDD-v2.1 is the final system** of
this project.

**What changed from v2.0.** About 290 TRAC-1 tweets became a third decision set (`dev_tw`), so the decision sets now
cover Facebook, Twitter and YouTube. The training-data mix and every other choice were made on the decision sets by
rules written before any result existed. The models were trained for 4 epochs instead of 3. Two things ran alongside
CDD-v2.1 for paired comparison: v2.0's saved models (rescored on the new splits) and a TRAC-only control with the
same pipeline (`CDD-v1-replica`).

**Single seed.** The seed-repeat stage did not finish (the Colab runtime disconnected), so every number here is from
seed 42. v2.0's three seeds had a pooled SD of 0.17, which gives a rough idea of seed noise.

## 1. Choices made on the decision sets

**Data mix (ablation on HingRoBERTa, 3 epochs, decision-set wF1):**

| Variant | Change | Decision wF1 | Neutral-probe false flags | Adopted? |
|---|---|---:|---:|---|
| A | v2.0 mix (baseline) | 64.37 | 6.7% | — |
| B | mapped weight 0.5 → 0.25 | 65.28 | 5.4% | no, C is better |
| **C** | **label-mapped corpora removed** | **65.76** | **1.7%** | **yes** |
| D | synthetic weight 0.3 → 0.1 | 64.77 | 7.1% | no, gain under the 0.5 margin |
| E | + counterfactual identity copies | 65.51 | 5.8% | no, false flags fell < 2 points |

Removing the label-mapped corpora (THAR, sarcasm and other datasets whose labels were converted to TRAC's scheme)
was both the most accurate and the least biased variant. Religion false flags fell from 14.3% to 1.4%. This
confirms the v2.0 diagnosis that the mapped data carried the CAG and topic bias. The final training set therefore
has 42,419 rows (TRAC-1, direct-label corpora and synthetic rows), down from 66,165.

**Stage and combiner (5-fold CV on the decision sets):** one-stage stacking 66.72 vs best two-stage 66.60. The tie
rule prefers one-stage, so the TRAC-1 fine-tune at the end was not used. Stacking won again.

## 2. Main results

Test sets (never used for any choice): `test_final` 1,828, `fb_gold` 893, `tw_test` 868, `trac2_test` 1,110;
pooled 4,699.

| System | test_final | FB gold | TW test | TRAC-2 | **Pooled** |
|---|---:|---:|---:|---:|---:|
| **CDD-v2.1 (stacking, final)** | **65.81** | 70.57 | 47.38 | **79.22** | **67.27** |
| HingRoBERTa, TRAC-only | 65.18 | 69.48 | **55.02** | 74.55 | 67.11 |
| CDD-v2.0 (rescored on the v2.1 splits) | 65.69 | 69.64 | 50.56 | 75.89 | 66.91 |
| CDD-v1-replica (TRAC-only, soft vote) | 65.39 | 68.02 | 53.64 | 75.07 | 66.67 |
| Best single member (HingRoBERTa, v2.1 data) | 65.18 | 70.44 | 37.82 | 75.36 | 65.25 |
| Soft vote (v2.1 members) | 64.49 | 69.12 | 33.69 | 73.70 | 64.10 |
| TF-IDF, TRAC-only | 63.08 | 61.77 | 48.83 | 68.54 | 61.91 |

The pooled set and the Twitter test set differ from v2.0's (290 tweets moved to `dev_tw`), so compare v2.0 and v2.1
with the CDD-v2.0 row above, not with `RESULTS_v2.md`.

## 3. Is it better? (pre-registered, McNemar, Holm-corrected on the pooled set)

| Comparison (pooled) | Δ accuracy | 95% CI | p (Holm) | Significant |
|---|---:|---|---:|---|
| CDD-v2.1 vs its best single member | +1.92 | [0.94, 2.94] | 0.0008 | **yes** |
| CDD-v2.1 vs soft vote | +2.98 | [2.02, 4.00] | < 0.001 | **yes** |
| CDD-v2.1 vs CDD-v2.0 | +0.40 | [−0.60, 1.45] | 0.92 | no |
| CDD-v2.1 vs TRAC-only control (CDD-v1-replica) | +0.34 | [−0.87, 1.60] | 0.92 | no |
| HingRoBERTa: combined data vs TRAC-only | −2.26 | [−3.47, −1.00] | 0.0013 | **yes, worse** |

**v2.1 vs v1 on the same 1,828 `test_final` comments:** 65.81 vs 66.65, Δ accuracy −0.88, 95% CI [−2.63, 0.82],
p = 0.36. The gap is smaller than v2.0's (−1.53) and is not significant.

**What this means:**

* **Stacking is the real gain.** CDD-v2.1's learned combiner beats every simple way of using the same models, by
  2–3 points, with tight intervals.
* **The extra data is a trade-off, not a gain.** Per test set against the TRAC-only control, the combined data
  gives +4.1 wF1 on YouTube (TRAC-2, p = 0.007) and +2.5 on Facebook. It costs −6.3 on Twitter (p = 0.008). The
  pooled effect is close to zero.
* **Twitter is where extra data hurts.** A single HingRoBERTa trained on the combined data drops from 55.0 to 37.8 on
  Twitter (−17.2). The stacker, now trained with Twitter decision data, recovers part of that (47.4), but not all.

## 4. Where it still fails

![confusion matrices](../results/v2.1/figures/cdd_v21_confusion.png)

* **Twitter still leans to CAG:** 638 of 868 tweets are predicted CAG (73%, v2.0: 81%), including 262 of 356 OAG and
  150 of 259 NAG tweets. The `dev_tw` decision set reduced the collapse but could not remove it. The member
  probabilities themselves are skewed, and a combiner can only reweight them.
* **CAG↔OAG is still the main confusion** on `test_final` (178 + 239 errors) and FB (133 OAG → CAG).
* **YouTube improved most:** CAG F1 on TRAC-2 rose from 36 (v2.0) to 50, and TRAC-2 wF1 is 79.2.

## 5. Ensemble diversity

Mean error correlation 0.55 (v2.0: 0.55, TRAC-only members: 0.45), oracle accuracy 79.8% (TRAC-only: 85.0%). Training
every member on the same large dataset makes them agree more. The TRAC-only members are more diverse, but each is
weaker on YouTube.

## 6. Explainability

* **SHAP over the whole ensemble is faithful:** removing each comment's top-20% SHAP tokens drops the
  predicted-class probability by 0.249, against 0.043 for removing the same number of random tokens (5.8×, Wilcoxon
  p ≈ 4 × 10⁻¹¹, n = 60).
* The strongest NAG cues are friendly address terms (`bhai`, `ji`, `love`). CAG cues include question words (`kya`,
  `क्या`) and topic words such as `border`, so some of the topic shortcut remains.
* Integrated Gradients now uses 128 steps (v2.0: 32). Examples are in `results/v2.1/ig_examples.html`.

## 7. Fairness

**Neutral identity sentences flagged as aggressive** (288-sentence probe; every hostile control sentence is detected
by all v2.1-data systems):

| Group | CDD-v2.1 | HingRoBERTa (v2.1 data) | CDD-v2.0 | CDD-v1-replica |
|---|---:|---:|---:|---:|
| Religion | 11.4 | **1.4** | 11.4 | 5.7 |
| Gender | 12.5 | 10.0 | 15.0 | 2.5 |
| Nationality | 8.0 | **0.0** | 6.0 | 16.0 |
| Region | 2.5 | **0.0** | 2.5 | 8.8 |
| All neutral sentences | 7.9 | **2.1** | 7.9 | 8.3 |

* **The cleaner data works at the model level.** HingRoBERTa trained without mapped data has the lowest bias of any
  model in the project.
* **The ensemble adds the bias back.** CDD-v2.1 flags almost 4× as many neutral identity sentences as its best
  member. The other members (XLM-R, IndicBERTv2, TF-IDF) are more biased, and the stacker passes their votes
  through. Section 9 says what to use when false flags matter more than accuracy.
* **Counterfactual swaps** on real test comments change CDD-v2.1's label 6.8% of the time (v2.0: 6.8%, its best
  member: 5.4%). Gender swaps are the least stable (10.9%).
* **Over-flagging trade-off on real data:** 40.1% of real non-aggressive test comments are flagged as aggressive,
  against 28.2% for the TRAC-only control. In return, CDD-v2.1 misses far fewer aggressive comments (miss rate 5.6%
  vs 13.6%).

## 8. Robustness

Prediction consistency under perturbation (600 `test_final` comments): elongation 96.2%, script swap 97.5%, vowel
dropping 89.8%, typos 89.3%, filler word 86.8%. On the fork's 55 hand-made cases it is 94.0% (TRAC-only control:
82.0%). Accuracy moves by at most 1.5 points.

## 9. Final system and how to use it

**CDD-v2.1** = HingRoBERTa-mixed + XLM-R + IndicBERTv2 + TF-IDF, each trained one-stage for up to 4 epochs on
TRAC-1 + direct-label corpora (weight 1.0) + synthetic rows (weight 0.3), combined by a logistic-regression stacker
over their log-probabilities. The stacker is fitted on `dev_select` + `dev_trac2` + `dev_tw`. The full definition is in
[`results/v2.1/cdd_v21_definition.json`](../results/v2.1/cdd_v21_definition.json), and
[`src/inference.py`](../src/inference.py) loads it (`--version v2.1`) together with the models saved in
`MyDrive/cdd_v21/models/`.

**Which model for which use:**

| Need | Use | Why |
|---|---|---|
| Best overall accuracy, mixed platforms | CDD-v2.1 | highest pooled and YouTube scores, significant gain over simple ensembling |
| Twitter-like short political text | TRAC-only HingRoBERTa or CDD-v1-replica | 55.0 / 53.6 on Twitter vs 47.4 |
| Fewest false flags on identity mentions | HingRoBERTa trained on the v2.1 data | 2.1% neutral false flags vs 7.9% |

## 10. Limitations

* **Single seed.** v2.0's pooled seed SD was 0.17, so the significant gaps above are much larger than seed noise.
  The non-significant ones (+0.3 to +0.4) are not.
* **The ablation used one encoder for 3 epochs.** The chosen mix is the best for HingRoBERTa and is assumed to
  carry over to the other members.
* **Twitter remains out of domain.** None of the combined set is TRAC-1 Twitter data. Two direct corpora (ComMA,
  Kumar et al. 2018) were collected partly from Twitter according to their papers, but the files do not record the
  platform, so their Twitter share is unknown and small at most. `dev_tw` can only tune the
  combiner, not the members.
* **Identity subgroups on real data are small** (6–23 non-aggressive comments per group), so the subgroup rates in
  `fairness_subgroups.csv` are uncertain.
