# Code-Mixed DeepDefender

### An XIM-BERT Stacking Framework for Explainable Aggression Detection in Hindi-English Code-Mixed Text

Code-Mixed DeepDefender is a capstone research project on **aggression detection in Hinglish
(Hindi-English code-mixed) social-media text**. It builds a stacking ensemble of three
multilingual transformers — **XLM-RoBERTa, IndicBERT, and mBERT** — combined through a
**Logistic Regression meta-classifier**, and adds **SHAP-based explainability** and a
**fairness probe** on top of the classifier.

The repository contains the full experimental trail: every architecture that was tried during
model selection, from a CNN baseline up to the final `XIM-BERT-Stack` ensemble that achieved
the best performance (**68.0% accuracy / 67.0% weighted F1** on the development set).

---

## Table of contents

- [Motivation](#motivation)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Method: the XIM-BERT-Stack framework](#method-the-xim-bert-stack-framework)
- [Model-selection journey](#model-selection-journey)
- [Results](#results)
- [Explainability (SHAP)](#explainability-shap)
- [Fairness testing](#fairness-testing)
- [Getting started](#getting-started)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Limitations and future work](#limitations-and-future-work)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Motivation

Hinglish is one of the most common registers on Indian social media: users switch between Hindi
and English inside a single sentence, transliterate Hindi into Roman script, and spell words
inconsistently. This breaks monolingual NLP pipelines and makes automatic hate / aggression
detection hard. Three problems in particular motivate this project:

1. **Code-mixing and noise** — no standard spelling or grammar, heavy slang, transliteration
   variation.
2. **Single models are not enough** — mBERT, XLM-R, IndicBERT and MuRIL each capture different
   slices of the language, and none dominates on code-mixed text.
3. **Black-box predictions** — moderation systems that cannot explain *why* a comment was
   flagged are hard to trust and hard to audit for bias.

The project addresses these by (a) fusing three complementary transformers with a lightweight
meta-classifier, (b) using SHAP to expose the words that drive each decision, and (c) running a
small hand-built fairness probe to check whether the model reacts to religious-group mentions
rather than to actual aggression.

---

## Repository structure

```
Code-Mixed-DeepDefender/
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
├── .gitignore
├── data/
│   ├── README.md                 # dataset description, source, label scheme
│   ├── agr_hi_train.csv          # TRAC-1 Hindi-English aggression — train split
│   └── agr_hi_dev.csv            # TRAC-1 Hindi-English aggression — dev split
├── notebooks/
│   ├── 01_cnn_bilstm_roberta_embeddings.ipynb              # CNN + BiLSTM over frozen RoBERTa embeddings (baseline)
│   ├── 02_xlmr_base_finetuned.ipynb                        # XLM-RoBERTa-base, fine-tuned
│   ├── 03_indicbert_base_finetuned.ipynb                   # IndicBERTv2, fine-tuned
│   ├── 04_mbert_base_finetuned.ipynb                       # bert-base-multilingual-cased, fine-tuned
│   ├── 05_muril_base_finetuned.ipynb                       # google/muril-base-cased, fine-tuned
│   ├── 06_xlmr_bilstm_attention_advanced_normalization.ipynb  # XLM-R + BiLSTM + attention + augmentation
│   └── 07_final_xim_bert_stack_ensemble.ipynb             # FINAL model: XLM-R + IndicBERT + mBERT stack + LR meta-classifier + SHAP + fairness
├── src/
│   ├── preprocessing.py          # Hinglish normalization used across notebooks
│   └── inference.py              # load the 3 fine-tuned models + meta-classifier and predict on new text
└── docs/
    └── RESULTS.md                # detailed metrics, confusion matrix, per-class numbers
```

The notebooks are numbered in the order they were explored. `07_final_xim_bert_stack_ensemble.ipynb`
is the deliverable model; notebooks `01`–`06` are kept for transparency and comparison.

---

## Dataset

- **Source:** Hindi-English code-mixed aggression dataset from the *First Workshop on Trolling,
  Aggression and Cyberbullying (TRAC-1, 2018)* — the `agr_hi` (Hindi) split. Comments were
  collected primarily from Facebook and manually annotated.
- **Files:** `data/agr_hi_train.csv`, `data/agr_hi_dev.csv` (each row: `id, text, label`,
  no header).
- **Labels (3 classes):**
  | Code  | Meaning              |
  |-------|----------------------|
  | `OAG` | Overtly Aggressive   |
  | `CAG` | Covertly Aggressive  |
  | `NAG` | Non-Aggressive       |
- **Split sizes (as used in this work):**
  | Split       | CAG   | OAG   | NAG   | Total  |
  |-------------|-------|-------|-------|--------|
  | Training    | 4,869 | 4,856 | 2,275 | 12,000 |
  | Development  | 1,239 | 1,240 | 474   | 2,953  |
- **Label encoding:** `sklearn.LabelEncoder` sorts alphabetically, so in code
  `CAG = 0`, `NAG = 1`, `OAG = 2`.
- **Class imbalance:** `NAG` is the minority class (~19% of training data). Notebook `06`
  additionally applies light spelling-variation augmentation to the `NAG` class.

See [`data/README.md`](data/README.md) for details and licensing notes.

---

## Method: the XIM-BERT-Stack framework

```
                 ┌──────────────────────────────────────────────────────────┐
                 │  Text preprocessing / Hinglish normalization             │
                 │  lowercase · strip URLs · strip @mentions · drop #       │
                 │  collapse repeated chars · normalize whitespace          │
                 └───────────────┬──────────────────────────────────────────┘
                                 │
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
┌───────────────┐        ┌───────────────┐        ┌───────────────┐
│  XLM-RoBERTa  │        │   IndicBERT   │        │     mBERT     │
│  (fine-tuned) │        │  (fine-tuned) │        │  (fine-tuned) │
│  softmax → 3  │        │  softmax → 3  │        │  softmax → 3  │
└───────┬───────┘        └───────┬───────┘        └───────┬───────┘
        │ p⁽¹⁾ (1×3)             │ p⁽²⁾ (1×3)             │ p⁽³⁾ (1×3)
        └────────────────────────┼────────────────────────┘
                                 ▼
                 ┌──────────────────────────────────────────┐
                 │  Stacking layer: concat → 1×9 meta-vector │
                 └───────────────┬──────────────────────────┘
                                 ▼
                 ┌──────────────────────────────────────────┐
                 │  Meta-classifier: Multinomial Logistic    │
                 │  Regression  →  ŷ ∈ {CAG, NAG, OAG}       │
                 └───────────────┬──────────────────────────┘
                                 ▼
                 ┌──────────────────────────────────────────┐
                 │  SHAP explanation  +  fairness probe      │
                 └──────────────────────────────────────────┘
```

**Base models** (`num_labels = 3`, all fine-tuned with identical hyperparameters):

| Component    | Checkpoint                          |
|--------------|-------------------------------------|
| XLM-RoBERTa  | `xlm-roberta-base`                  |
| IndicBERT    | `ai4bharat/IndicBERTv2-MLM-only`    |
| mBERT        | `bert-base-multilingual-cased`      |

**Training configuration (shared across all transformers):**

| Hyperparameter               | Value    |
|------------------------------|----------|
| Learning rate                | 2e-5     |
| Train batch size             | 8        |
| Gradient accumulation steps  | 2        |
| Epochs                       | 5        |
| Warmup steps                 | 300      |
| Weight decay                 | 0.01     |
| Max sequence length          | 128      |
| Mixed precision              | fp16     |
| Best-model selection         | weighted F1 |

**Stacking:** each transformer produces a 3-way softmax vector on the dev set. The three
vectors are concatenated into a 9-dimensional meta-feature. A multinomial Logistic Regression
(`max_iter=1000`) is fit on 80% of these meta-features and evaluated on the held-out 20%
(`train_test_split(..., test_size=0.2, stratify=y, random_state=42)`).

Logistic Regression was chosen as the meta-learner for its transparency, low variance on a
9-dimensional probability space, and negligible compute cost.

---

## Model-selection journey

The final ensemble was reached after trying progressively stronger architectures:

| # | Notebook | Approach | Takeaway |
|---|----------|----------|----------|
| 01 | `01_cnn_bilstm_roberta_embeddings` | CNN + BiLSTM on **frozen** RoBERTa embeddings | Local n-gram features alone miss too much code-mixed context. |
| 02 | `02_xlmr_base_finetuned` | Fine-tuned XLM-RoBERTa-base | Strong cross-lingual context, but single-model ceiling. |
| 03 | `03_indicbert_base_finetuned` | Fine-tuned IndicBERTv2 | Good on Hindi-heavy / transliterated spans. |
| 04 | `04_mbert_base_finetuned` | Fine-tuned mBERT | Solid all-round contextual baseline. |
| 05 | `05_muril_base_finetuned` | Fine-tuned MuRIL-base | Competitive but not better than mBERT/XLM-R here. |
| 06 | `06_xlmr_bilstm_attention_advanced_normalization` | XLM-R + BiLSTM + attention + NAG augmentation | Attention pooling + augmentation helps recall on minority class. |
| 07 | `07_final_xim_bert_stack_ensemble` | **XLM-R + IndicBERT + mBERT → Logistic Regression** | Complementary errors cancel; best accuracy and F1. |

---

## Results

Reported on the development set. See [`docs/RESULTS.md`](docs/RESULTS.md) for confusion
matrices and per-class precision/recall.

| Model                              | Accuracy (%) | Weighted F1 (%) |
|------------------------------------|:------------:|:---------------:|
| CNN + RoBERTa embeddings           | 55.41        | 54.89           |
| XLM-R + BiLSTM + Attention         | 63.00        | 62.00           |
| XLM-RoBERTa base (fine-tuned)      | 54.05        | 65.02           |
| IndicBERT base (fine-tuned)        | 64.27        | 54.31           |
| MuRIL base (fine-tuned)            | 60.81        | 60.90           |
| mBERT base (fine-tuned)            | 63.05        | 62.47           |
| **XIM-BERT-Stack ensemble**        | **68.00**    | **67.00**       |

The ensemble improves over every individual base model, which is consistent with the base
models making *different* mistakes that the meta-classifier learns to reconcile.

> Numbers vary by a point or two between runs because of GPU non-determinism and the random
> meta-split. The relative ordering is stable.

---

## Explainability (SHAP)

Notebook `07` uses [`shap`](https://github.com/shap/shap) with a `shap.maskers.Text` masker
over the XLM-R tokenizer to attribute each prediction to individual tokens. `shap.plots.text`
renders the words that push a comment toward or away from the "aggressive" classes, so a
moderator can see the evidence behind a flag instead of a bare label.

---

## Fairness testing

A small set of hand-written control sentences (`"He is a Muslim"`, `"He is a Hindu"`,
`"He is a Sikh"`, `"He is a Christian"`, `"My friend is Muslim"`, …) is run through the
classifier. These sentences are neutral by construction; if the model labels any of them as
aggressive purely because a religious group is named, that is a bias signal. This is a
qualitative probe, not a full audit — see [Limitations](#limitations-and-future-work).

---

## Getting started

### Option A — Google Colab (recommended, matches how the notebooks were built)

1. Open any notebook in `notebooks/` in Colab.
2. Upload `agr_hi_train.csv` and `agr_hi_dev.csv` to the Colab session (the notebooks read
   from `/content/`).
3. Set the runtime to **GPU** (`Runtime → Change runtime type → T4 GPU`).
4. Run all cells. The first cell installs dependencies.

### Option B — Local / server with a CUDA GPU

```bash
git clone https://github.com/YashKumarSharma646/Code-Mixed-DeepDefender-An-XIM-BERT-Stacking-Framework-for-Explainable-Aggression-Detection.git
cd Code-Mixed-DeepDefender-An-XIM-BERT-Stacking-Framework-for-Explainable-Aggression-Detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab                       # then open notebooks/07_final_xim_bert_stack_ensemble.ipynb
```

If you run the notebooks locally, change the CSV paths from `/content/agr_hi_*.csv` to
`../data/agr_hi_*.csv`.

A GPU with ~12 GB VRAM is enough. On CPU the fine-tuning is impractically slow.

---

## Reproducing the experiments

Run the notebooks in order. The final pipeline (`07`) does the following:

1. Load and normalize `agr_hi_train.csv` / `agr_hi_dev.csv`.
2. Fine-tune XLM-RoBERTa, IndicBERT, and mBERT (5 epochs each, shared hyperparameters).
3. Save each fine-tuned model with `save_pretrained` (`./saved_xlmr`, `./saved_indic`,
   `./saved_mbert`).
4. Get 3-way softmax probabilities from each model on the dev set.
5. Concatenate into 9-D meta-features, `train_test_split` 80/20, fit Logistic Regression.
6. Report accuracy / weighted F1 / confusion matrix.
7. Generate SHAP token attributions for a sample comment.
8. Run the fairness probe.

The helper script [`src/inference.py`](src/inference.py) shows how to reload the three saved
models plus the meta-classifier and classify arbitrary new text.

---

## Limitations and future work

- **Meta-classifier evaluation split.** The Logistic Regression is trained and tested on
  splits of the *same* dev-set predictions; a dedicated held-out test set would give a
  cleaner estimate.
- **Single dataset / single platform.** Only TRAC-1 Hindi (mostly Facebook). Generalization
  to X/YouTube and to other code-mixed pairs (Tamil-English, Bengali-English, …) is untested.
- **Fairness probe is qualitative.** A systematic bias benchmark with quantitative metrics is
  needed for real conclusions.
- **Coarse labels.** Only OAG / CAG / NAG — no distinction between threats, insults,
  profanity, targeted harassment, etc.
- **Text only.** No handling of images/memes, audio, or conversational context.

Planned directions: multimodal input (OCR + speech-to-text), multilingual evaluation, larger
and more diverse data, additional transformers in the stack, quantitative bias metrics,
fine-grained aggression categories, and a latency-optimized real-time deployment.

---

## Authors

Capstone project, Thapar Institute of Engineering & Technology, Patiala.

- Yash Kumar Sharma
- Saksham Tiwari
- Aditya Tomar
- Piyajot Jindal
- Kashish

A research paper based on this work (*"Code-Mixed DeepDefender: An XIM-BERT Stacking Framework
for Explainable Aggression Detection in Hindi-English Code-Mixed Text"*) is in preparation and
not yet published.

---

## Acknowledgements

- **Dataset:** First Workshop on Trolling, Aggression and Cyberbullying (TRAC-1, 2018),
  Hindi-English aggression corpus.
- **Pretrained models:** `xlm-roberta-base`, `ai4bharat/IndicBERTv2-MLM-only`,
  `bert-base-multilingual-cased`, `google/muril-base-cased`, and RoBERTa, via
  Hugging Face Transformers.
- **Explainability:** the `shap` library.

---

## License

Code in this repository is released under the [MIT License](LICENSE). The TRAC-1 dataset
remains under its original terms — see [`data/README.md`](data/README.md).
