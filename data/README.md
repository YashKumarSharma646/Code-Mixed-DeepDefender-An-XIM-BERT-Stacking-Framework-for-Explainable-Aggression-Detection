# Dataset

## Source

Hindi-English (Hinglish) code-mixed **aggression** dataset from the **First Workshop on
Trolling, Aggression and Cyberbullying (TRAC-1, 2018)** — the `agr_hi` (Hindi) track.
Comments were collected primarily from Facebook and manually annotated into three aggression
levels.

Copies of the two CSVs are kept in this folder (and in `Datasets/`) for academic, non-commercial research
only. They remain under the original TRAC data-sharing terms and are **not** covered by the repository's MIT
license. Notebook `08` does not depend on these copies: it fetches the files at run time from the official
[`kmi-linguistics/trac-1`](https://github.com/kmi-linguistics/trac-1) GitHub mirror:

```python
BASE = "https://raw.githubusercontent.com/kmi-linguistics/trac-1/master/hindi"
for f in ["agr_hi_train.csv", "agr_hi_dev.csv"]:
    if not os.path.exists(f"/content/{f}"):
        !wget -q {BASE}/{f} -O /content/{f}
```

To fetch the files yourself for local use (e.g. to run the earlier notebooks `01`–`07`, which
expect a local upload rather than a live fetch):

```bash
BASE="https://raw.githubusercontent.com/kmi-linguistics/trac-1/master/hindi"
curl -sO "$BASE/agr_hi_train.csv"
curl -sO "$BASE/agr_hi_dev.csv"
```

## Raw format

No header row. Three comma-separated fields per line:

```
<comment_id>,<comment_text>,<label>
```

```
facebook_corpus_msr_401470,Mahmood Ghaznavi Aor ABdali ko bhol gaya ha tu ...,OAG
facebook_corpus_msr_386695,Bhai 60sal pehle desh me kya tha pehle pta kro...,CAG
```

Raw sizes: 12,000 training rows, 3,001 development rows.

## Labels

| Code  | Meaning              |
|-------|----------------------|
| `OAG` | Overtly Aggressive   |
| `CAG` | Covertly Aggressive  |
| `NAG` | Non-Aggressive       |

`sklearn.preprocessing.LabelEncoder` sorts alphabetically: `CAG -> 0`, `NAG -> 1`, `OAG -> 2`.

## Cleaning, decontamination and the final split

The raw files are **not** used as-is. `src/preprocessing.py` (`normalize_hinglish`) is applied
first — lowercase, strip URLs and `@mentions`, drop `#`, collapse whitespace — then notebook
`08` additionally:

1. Drops duplicate `(text, label)` pairs.
2. Removes every dev comment whose *normalized* text also occurs in training — **131
   comments** that would otherwise leak directly from train into evaluation.
3. Splits the remaining dev set once, seeded and **grouped on normalized text** (so the same
   comment never appears in both halves), into `dev-select` (1,001 comments, used for every
   design decision — member selection, hyperparameters, combiner choice) and `test-final`
   (1,828 comments, scored exactly once and touched by nothing else).
4. Fine-tunes with `StratifiedGroupKFold` (5 folds, grouped on normalized text), and asserts
   zero text overlap across folds.

Resulting counts:

| Split | CAG | OAG | NAG | Total |
|---|:---:|:---:|:---:|:---:|
| Train | 4,743 | 4,795 | 2,155 | 11,693 |
| Development (all) | 1,174 | 1,174 | 481 | 2,829 |
| — dev-select | – | – | – | 1,001 |
| — test-final | 759 | 758 | 311 | 1,828 |

`NAG` is the minority class at 18.4%; the two aggressive classes are near-balanced at ~41%
each. A majority-class predictor reaches 41.5%.

## Two properties this project surfaced

- **65 distinct comments carry contradictory gold labels** (131 rows total) — the same
  normalized text annotated with two different classes by different annotators. E.g. *"bjp ka
  dalal"* appears labelled both `CAG` and `OAG`. This sets an empirical accuracy ceiling below
  100% regardless of model quality, and is why a *grouped* (not merely stratified) k-fold split
  is necessary: a plain stratified split would leak 21 held-out rows whose text also occurs in
  training.
- **The corpus is not uniformly romanized.** Measuring each comment by the share of its
  alphabetic characters in the Devanagari Unicode block, the training set is **75.2% Roman,
  24.1% Devanagari, 0.8% mixed.** Every neural model in this project scores measurably higher
  on the Devanagari slice than the Roman slice — see the script-sensitivity section of
  [`docs/RESULTS.md`](../docs/RESULTS.md).

## Legacy notebooks (01–07)

The earlier exploratory notebooks expect `agr_hi_train.csv` / `agr_hi_dev.csv` to already exist
at `/content/` (Colab) — upload the files fetched above, or place them in this `data/`
directory and adjust the read path. They use the *raw*, non-decontaminated splits, which is one
of the reasons their reported numbers are not comparable to notebook `08`'s — see
[`docs/RESULTS.md`](../docs/RESULTS.md#legacy-results-notebooks-01-07).
