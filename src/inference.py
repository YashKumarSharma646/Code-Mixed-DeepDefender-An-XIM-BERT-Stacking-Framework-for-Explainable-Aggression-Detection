"""Inference for the XIM-BERT-Stack ensemble.

Loads the three fine-tuned transformers produced by
``notebooks/07_final_xim_bert_stack_ensemble.ipynb`` and combines their
class probabilities. If a trained Logistic Regression meta-classifier is
available it is used as the stacking head; otherwise the ensemble falls back
to averaging the three probability vectors.

Expected layout (created by the notebook via ``save_pretrained``)::

    saved_xlmr/     # xlm-roberta-base, fine-tuned  (+ tokenizer)
    saved_indic/    # IndicBERTv2, fine-tuned       (+ tokenizer)
    saved_mbert/    # bert-base-multilingual-cased, fine-tuned (+ tokenizer)
    meta_clf.joblib # optional: joblib.dump(meta_clf) from the notebook

Usage::

    python src/inference.py --models-dir . "tu bahut bakwas aadmi hai"
"""

from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import normalize_hinglish

# LabelEncoder sorts alphabetically -> this is the fixed index -> label map.
ID2LABEL = {0: "CAG", 1: "NAG", 2: "OAG"}
LABEL_LONG = {
    "CAG": "Covertly Aggressive",
    "NAG": "Non-Aggressive",
    "OAG": "Overtly Aggressive",
}

_SUBDIRS = {
    "xlmr": "saved_xlmr",
    "indic": "saved_indic",
    "mbert": "saved_mbert",
}


class XIMBertStack:
    """XLM-R + IndicBERT + mBERT stacking ensemble."""

    def __init__(self, models_dir: str = ".", max_length: int = 128, device: str | None = None):
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizers = {}
        self.models = {}
        for key, sub in _SUBDIRS.items():
            path = os.path.join(models_dir, sub)
            if not os.path.isdir(path):
                raise FileNotFoundError(
                    f"Missing fine-tuned model directory: {path}\n"
                    "Run notebooks/07_final_xim_bert_stack_ensemble.ipynb first "
                    "(the save_pretrained cells)."
                )
            self.tokenizers[key] = AutoTokenizer.from_pretrained(path)
            self.models[key] = (
                AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
            )

        self.meta_clf = None
        meta_path = os.path.join(models_dir, "meta_clf.joblib")
        if os.path.isfile(meta_path):
            import joblib

            self.meta_clf = joblib.load(meta_path)

    @torch.no_grad()
    def _probs(self, key: str, texts: List[str]) -> np.ndarray:
        tok = self.tokenizers[key](
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        logits = self.models[key](**tok).logits
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return an (n, 3) array of class probabilities (columns = CAG, NAG, OAG)."""
        texts = [normalize_hinglish(t) for t in texts]
        p_xlmr = self._probs("xlmr", texts)
        p_indic = self._probs("indic", texts)
        p_mbert = self._probs("mbert", texts)

        meta_features = np.concatenate([p_xlmr, p_indic, p_mbert], axis=1)  # (n, 9)

        if self.meta_clf is not None:
            return self.meta_clf.predict_proba(meta_features)
        # Fallback: simple average of the three base models.
        return (p_xlmr + p_indic + p_mbert) / 3.0

    def predict(self, texts: List[str]) -> List[dict]:
        proba = self.predict_proba(texts)
        out = []
        for row in proba:
            idx = int(np.argmax(row))
            code = ID2LABEL[idx]
            out.append(
                {
                    "label": code,
                    "label_long": LABEL_LONG[code],
                    "confidence": float(row[idx]),
                    "probs": {ID2LABEL[i]: float(row[i]) for i in range(3)},
                }
            )
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify Hinglish comments for aggression.")
    parser.add_argument(
        "--models-dir",
        default=".",
        help="Directory containing saved_xlmr/ saved_indic/ saved_mbert/ (and optionally meta_clf.joblib).",
    )
    parser.add_argument("text", nargs="+", help="One or more comments to classify.")
    args = parser.parse_args()

    clf = XIMBertStack(models_dir=args.models_dir)
    for text, res in zip(args.text, clf.predict(args.text)):
        print(f"{text!r}")
        print(f"  -> {res['label']} ({res['label_long']}), confidence={res['confidence']:.3f}")
        print(f"     {res['probs']}")


if __name__ == "__main__":
    main()
