# Datasets

> **Content warning.** These files contain profanity, slurs and identity-based hate
> (religion, caste, region, race/colour, gender, sexuality, disability). They exist only to
> train and evaluate an aggression **detector**.

Every data file used by notebook `09` (CodeMix DeepDefender v2, extended data). All `*.csv`
data files share TRAC-1's format: **no header**, three columns `id,text,label`, with `label`
one of `NAG` / `CAG` / `OAG`. The `*_metadata.csv` side files have a header row.

| File | Rows | NAG | CAG | OAG | What it is |
|---|---:|---:|---:|---:|---|
| `agr_hi_train.csv` | 12,000 | — | — | — | TRAC-1 (2018) Hindi train, identical to `data/agr_hi_train.csv` |
| `agr_hi_dev.csv` | 3,001 | — | — | — | TRAC-1 (2018) Hindi dev, identical to `data/agr_hi_dev.csv` |
| `hinglish_external.csv` | 25,518 | 13,504 | 5,395 | 6,619 | Real, human-annotated Hinglish from 7 public corpora |
| `hinglish_external_2.csv` | 17,757 | 0 | 7,627 | 10,130 | Real CAG/OAG Hinglish from 5 more corpora |
| `hinglish_synthetic.csv` | 14,000 | 2,000 | 7,000 | 5,000 | Template-generated Hinglish (augmentation only) |
| `hinglish_synthetic_2.csv` | 4,000 | 0 | 3,000 | 1,000 | Template-generated CAG/OAG (augmentation only) |

Row counts, label counts and id/metadata alignment were verified on 2026-11-30.

**How these files are combined into one training set, and which real comments are held out for
testing (with every split's size and class distribution), is recorded in
[`DATA_SPLITS.txt`](DATA_SPLITS.txt).**

`probes/` holds the fairness (40) and robustness (55) probe sentences, copied from the companion
repository. Notebook 09 uses them for the fairness and robustness checks, and removes any training row
that near-duplicates them.

## Provenance (`*_metadata.csv`)

- `hinglish_external*_metadata.csv`: `id, source, original_label, label_method, script, license`
- `hinglish_synthetic*_metadata.csv`: `id, label, subtype, template_id`

`label_method` is `direct` (or `direct:majority_vote`) when the source already used TRAC's
OAG/CAG/NAG scheme, and `mapped:...` when a binary or sarcasm label was converted. Mapped
labels are noisier, and notebook `09` uses this column to down-weight them.

| `source` | Rows | Labels | Origin | Licence |
|---|---:|---|---|---|
| `trac1_hin_gold` | 2,051 | direct | **TRAC-1 official Hindi gold test sets** (FB + Twitter). Notebook 09 keeps these **test-only** | TRAC-1 research release |
| `trac2_hin` | 5,596 | direct | TRAC-2 (2020) Hindi, YouTube | CC-BY-NC-SA 4.0 |
| `trac1_en_hinglish` | 418 | direct | Hinglish rows of TRAC-1 English | TRAC-1 research release |
| `hot` | 1,936 | mapped | HOT, Mathur et al. 2018 | research use |
| `bohra_hate` | 4,273 | mapped | Bohra et al. 2018 | GPL-3.0 |
| `mananjen_sarcasm` | 6,262 | mapped | Jain & Nagulapalli 2025 (human-labelled subset) | none stated; cite repo |
| `swami_sarcasm` | 4,982 | mapped | Swami et al. 2018 | GPL-3.0 |
| `comma` | 8,244 | direct (majority vote) | ComMA v0.2, Kumar et al. 2022/2023 | CC-BY-NC-SA 4.0 |
| `thar_religion` | 4,332 | mapped | THAR, Sharma et al. 2024 | CC-BY-4.0 |
| `bullyexplain` | 3,182 | mapped | BullyExplain, Maity et al. 2023 | research use, cite paper |
| `kumar2018_aggression` | 1,193 | direct | Kumar et al. 2018 (TRAC-1 precursor) | TRAC research release |
| `opius_codemixed_aggression` | 806 | direct | opius005 code-mixed aggression | none stated; cite repo |

These files were built by `scripts/datasets/build_external_dataset.py` and
`generate_synthetic_dataset.py` in the companion repository
[`YashKumarSharma646/DeepDefender`](https://github.com/YashKumarSharma646/DeepDefender), which
has the full mapping rules and citations in `docs/NEW_DATASETS.md`.

## Terms of use

Licences differ per source, and several are **non-commercial or research-only**. These
files are redistributed here for academic, non-commercial research only. Keep the per-row
`license` column with the data and cite the original papers when using them.
