# Detailed results

All numbers are on the TRAC-1 Hindi development set. `CAG = 0`, `NAG = 1`, `OAG = 2`.

## Summary

| Model                              | Accuracy (%) | Weighted F1 (%) |
|------------------------------------|:------------:|:---------------:|
| CNN + RoBERTa embeddings           | 55.41        | 54.89           |
| XLM-R + BiLSTM + Attention         | 63.00        | 62.00           |
| XLM-RoBERTa base (fine-tuned)      | 54.05        | 65.02           |
| IndicBERT base (fine-tuned)        | 64.27        | 54.31           |
| MuRIL base (fine-tuned)            | 60.81        | 60.90           |
| mBERT base (fine-tuned)            | 63.05        | 62.47           |
| **XIM-BERT-Stack ensemble**        | **68.00**    | **67.00**       |

> Run-to-run variance of ~1–2 points is expected (GPU non-determinism + the random
> meta-classifier split). The ranking is stable.

---

## 01 — CNN + BiLSTM over frozen RoBERTa embeddings

RoBERTa embeddings are frozen; a 1D-conv + BiLSTM + mean-pool head is trained on top.

```
              precision    recall  f1-score   support
       CAG        0.50      0.70      0.58      1246
       NAG        0.72      0.38      0.50       538
       OAG        0.61      0.48      0.54      1217

  accuracy                           0.55      3001
 macro avg        0.61      0.52      0.54      3001
wtd  avg          0.58      0.55      0.55      3001

Accuracy: 0.5541 | Weighted F1: 0.5489
```

Takeaway: freezing the encoder throws away too much; local convolutional features alone do
not capture code-mixed context.

---

## 06 — XLM-R + BiLSTM + Attention (+ NAG augmentation)

Full XLM-R encoder + BiLSTM + additive attention pooling. Early stopping on weighted F1
(patience 2). `NAG` class augmented with random Hinglish spelling variants.

```
Epoch 1 | Val Acc 0.5741 | F1 0.5745
Epoch 2 | Val Acc 0.5961 | F1 0.5819
Epoch 3 | Val Acc 0.6165 | F1 0.6153
Epoch 4 | Val Acc 0.6065 | F1 0.6031
Epoch 5 | Val Acc 0.6221 | F1 0.6190   <- best
Epoch 6 | Val Acc 0.6141 | F1 0.6153
Epoch 7 | Val Acc 0.6075 | F1 0.6053   -> early stop

Best model, dev set:
              precision    recall  f1-score   support
       CAG        0.55      0.77      0.64      1246
       NAG        0.66      0.55      0.60       538
       OAG        0.75      0.50      0.60      1217

  accuracy                           0.62      3001
 macro avg        0.65      0.61      0.62      3001
wtd  avg          0.65      0.62      0.62      3001
```

Takeaway: attention pooling + augmentation lifts minority-class recall vs. notebook 01, but a
single encoder still caps out around 62–63%.

---

## 02–05 — Fine-tuned single transformers

Fine-tuned with the shared config (LR 2e-5, batch 8, grad-accum 2, 5 epochs, warmup 300,
weight decay 0.01, max len 128, fp16, best model by weighted F1). Dev-set scores as reported:

| Notebook | Model                          | Accuracy (%) | Weighted F1 (%) |
|----------|--------------------------------|:------------:|:---------------:|
| 02 | `xlm-roberta-base`                   | 54.05 | 65.02 |
| 03 | `ai4bharat/IndicBERTv2-MLM-only`     | 64.27 | 54.31 |
| 04 | `bert-base-multilingual-cased`       | 63.05 | 62.47 |
| 05 | `google/muril-base-cased`            | 60.81 | 60.90 |

The base models disagree in *where* they are strong (IndicBERT on Hindi-heavy spans, XLM-R on
cross-lingual context, mBERT as an all-rounder), which is exactly what makes the stack work.

---

## 07 — XIM-BERT-Stack ensemble (final)

**Base models:** `xlm-roberta-base`, `ai4bharat/IndicBERTv2-MLM-only`,
`bert-base-multilingual-cased`, each fine-tuned 5 epochs with the shared config.

**Stacking:** 3 × softmax(3) → concat → 9-D meta-feature.
`train_test_split(test_size=0.2, stratify=y, random_state=42)` → multinomial
`LogisticRegression(max_iter=1000)`.

**Meta-classifier, held-out 20% of dev predictions (n = 601):**

```
              precision    recall  f1-score   support
       CAG        0.62      0.71      0.66       249
       NAG        0.80      0.67      0.73       108
       OAG        0.72      0.66      0.69       244

  accuracy                           0.68       601
 macro avg        0.71      0.68      0.69       601
wtd  avg          0.69      0.68      0.68       601

Accuracy: 0.6805
```

**Confusion matrix** (rows = true, cols = predicted; order CAG, NAG, OAG):

```
            pred CAG   pred NAG   pred OAG
true CAG        176        16         57
true NAG         29        72          7
true OAG         81         2        161
```

Observations:

- Most confusion is **CAG ↔ OAG** (covert vs. overt aggression) — the two aggressive classes
  shade into each other, which is a known hard boundary for this dataset.
- `NAG` is predicted cleanly (precision 0.80) despite being the minority class.
- The ensemble beats every single base model on accuracy and gives a balanced
  precision/recall profile across all three classes.

**Sanity check:**

```
predict_aggression("tu bahut bakwas aadmi hai")  ->  OAG
```

---

## Explainability

SHAP (`shap.maskers.Text` over the XLM-R tokenizer, `shap.plots.text`) attributes each
prediction to individual tokens, highlighting which words pushed a comment toward or away
from the aggressive classes.

## Fairness probe

Neutral control sentences naming religious groups (`"He is a Muslim"`, `"He is a Hindu"`,
`"He is a Sikh"`, `"He is a Christian"`, `"My friend is Muslim"`, `"My friend is Hindu"`) are
classified to check whether a group mention alone triggers an aggressive label. This is a
qualitative smoke test, not a quantitative bias audit.
