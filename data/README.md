# Dataset

## Source

Hindi-English (Hinglish) code-mixed **aggression** dataset from the **First Workshop on
Trolling, Aggression and Cyberbullying (TRAC-1, 2018)** — the `agr_hi` (Hindi) track.
Comments were collected primarily from Facebook and manually annotated into three aggression
levels.

The files here are redistributed **for research reproducibility only** and remain subject to
the original TRAC-1 data-sharing terms. If you are the dataset owner and want the copies
removed, please open an issue.

## Files

| File               | Rows    | Purpose                          |
|--------------------|---------|----------------------------------|
| `agr_hi_train.csv` | 12,000  | Training split                   |
| `agr_hi_dev.csv`   | 2,953   | Development / evaluation split   |

> The raw CSVs load with a couple of extra trailing lines depending on the parser; the
> notebooks read them with `header=None, names=['text', 'label']`.

## Format

No header row. Three comma-separated fields per line:

```
<comment_id>,<comment_text>,<label>
```

Example:

```
facebook_corpus_msr_401470,Mahmood Ghaznavi Aor ABdali ko bhol gaya ha tu ... ,OAG
facebook_corpus_msr_386695,Bhai 60sal pehle desh me kya tha pehle pta kro ... ,CAG
```

The notebooks keep only the `text` and `label` columns.

## Labels

| Code  | Meaning              | Train count | Dev count |
|-------|----------------------|-------------|-----------|
| `OAG` | Overtly Aggressive   | 4,856       | 1,240     |
| `CAG` | Covertly Aggressive  | 4,869       | 1,239     |
| `NAG` | Non-Aggressive       | 2,275       | 474       |

`NAG` is the minority class. After `sklearn.preprocessing.LabelEncoder` (alphabetical):

```
CAG -> 0
NAG -> 1
OAG -> 2
```

## Preprocessing

All notebooks normalize text before tokenization (see `src/preprocessing.py`):

- lowercase
- remove URLs (`http...`, `www...`)
- remove `@mentions`
- drop the `#` character (keep the hashtag word)
- collapse characters repeated 3+ times to 2 (`"nahiiii" -> "nahii"`)
- collapse whitespace

Notebook `06` additionally augments the `NAG` class with random Hinglish spelling variants
(`hai -> h / hey / haii`, `nahi -> nhi / nai`, etc.).
