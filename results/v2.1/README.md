# CDD-v2.1 results (notebook 10, full run)

Exported by `notebooks/10_CDD_v2.1.ipynb` (`cdd_v21_results.zip`, tag `main`) after a full `QUICK=False` run on a
Colab T4, seed 42. The seed-repeat stage (seeds 43, 44) did not finish, so there are no `seeds_*.csv` files and all
numbers are single-seed. Splits: `Datasets/DATA_SPLITS.txt`, section 9. Scores are weighted F1 in % unless noted.
The write-up is [`docs/RESULTS_v2.1.md`](../../docs/RESULTS_v2.1.md).

| File | What it holds |
|---|---|
| `run_summary.json` | Config, members, stage and combiner choice, data choice, headline numbers |
| `cdd_v21_definition.json` | The final CDD-v2.1 system: members, stacking coefficients. Read by `src/inference.py` |
| `ablation.csv`, `data_choice.json` | Data-mix ablation A–E on the decision sets, and the mix the pre-registered rule chose |
| `split_sizes.csv` | Size and class counts of every split, including `dev_tw` / `tw_test` |
| `combiner_cv.csv` | 5-fold CV of each combiner × one-/two-stage members on the decision sets |
| `results_wF1.csv`, `results_long.csv` | Every system on every test set (wide / long, incl. accuracy, macro F1, per-class F1, script) |
| `significance.csv` | McNemar + bootstrap CIs + Holm, the pre-registered comparisons |
| `v1_vs_v2_test_final.json` | CDD-v2.1 vs CDD-v1 on the shared 1,828-comment test set |
| `error_corr_*.csv`, `yule_q_*.csv` | Member diversity for v2.1 (`v2`), v2.0 (`v20`) and the TRAC-only control (`v1_replica`) |
| `shap_tokens.csv`, `shap_faithfulness.json` | SHAP top tokens per class; faithfulness (top-20% vs random removal) |
| `ig_examples.csv`, `ig_examples.html` | Integrated Gradients on HingRoBERTa, 128 steps (open the HTML in a browser) |
| `fairness_identity_probe.csv`, `fairness_counterfactual.csv`, `fairness_subgroups.csv` | Identity false flags, counterfactual flips, subgroup FPR/FNR |
| `robustness.csv` | Consistency and accuracy under typos, elongation, script swap, etc. |
| `figures/` | Score by test set, confusion matrices, SHAP tokens, fairness false-flag rates |

Headline: CDD-v2.1 pooled **67.27** (4,699 comments), significantly above its best single member (+1.92 accuracy,
Holm p = 0.0008) and soft voting (+2.98, p < 0.001); not significantly different from CDD-v2.0 (+0.40, p = 0.92) or
the TRAC-only control (+0.34, p = 0.92).

> Content warning: `ig_examples.*` and `shap_tokens.csv` quote offensive comments and slur fragments.
