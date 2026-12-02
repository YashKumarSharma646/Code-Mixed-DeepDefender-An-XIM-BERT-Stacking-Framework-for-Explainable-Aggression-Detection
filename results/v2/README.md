# CDD-v2 results (notebook 09, full run)

Exported by `notebooks/09_CDD_v2_Extended_Data.ipynb` (`cdd_v2_results.zip`) after a full
`QUICK=False` run on a Colab T4, seeds 42 / 43 / 44. Splits: `Datasets/DATA_SPLITS.txt`
(evaluation-set fingerprint `5e6826c0af`). Scores are weighted F1 in % unless noted.

| File | What it holds |
|---|---|
| `run_summary.json` | Config, members, chosen combiner, headline numbers |
| `cdd_v2_definition.json` | The CDD-v2 system: member names, combiner (stacking) and its coefficients |
| `split_sizes.csv`, `decontamination_report.json` | Size/class counts of every split; rows removed as duplicates of evaluation data |
| `combiner_cv.csv` | 5-fold CV score of each combiner on the decision sets (used to pick stacking) |
| `results_wF1.csv`, `results_long.csv` | Every system on every test set (wide / long, incl. accuracy, macro F1) |
| `significance.csv` | McNemar + bootstrap CIs + Holm, the pre-registered comparisons (seed 42) |
| `v1_vs_v2_test_final.json` | CDD-v2 vs CDD-v1 on the shared 1,828-comment test set |
| `seeds_long.csv`, `seeds_aggregate.csv`, `seeds_significance.csv` | Repeats over 3 seeds: per-seed scores, mean/SD, comparisons per seed |
| `error_corr_v2.csv`, `yule_q_v2.csv` | Member diversity (error correlation, Yule's Q) |
| `shap_tokens.csv`, `shap_faithfulness.json` | SHAP top tokens per class; faithfulness (top-20% vs random removal) |
| `ig_examples.csv`, `ig_examples.html` | Integrated Gradients on HingRoBERTa (open the HTML in a browser) |
| `fairness_identity_probe.csv` | False-flag rate on neutral identity sentences (288 probe) |
| `fairness_counterfactual.csv` | Label flips when identity terms are swapped in real test comments |
| `fairness_subgroups.csv` | FPR / FNR for test comments mentioning each identity group |
| `robustness.csv` | Consistency and accuracy under typos, elongation, script swap, etc. |
| `figures/` | Score by test set, confusion matrices, SHAP tokens, fairness false-flag rates |

Headline: CDD-v2 pooled 64.59 (3-seed mean 64.73 ± 0.17), significantly above the best single
member and soft voting; on `test_final` 65.17 vs v1 66.65 (p = 0.14, not significant).

> Content warning: `ig_examples.*` and `shap_tokens.csv` quote offensive comments and slur fragments.
