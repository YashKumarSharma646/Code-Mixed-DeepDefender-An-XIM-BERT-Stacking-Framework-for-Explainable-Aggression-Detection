"""Inference for CodeMix DeepDefender (CDD).

CDD is a soft-voting ensemble over four members, fitted by
``notebooks/08_CodeMix_DeepDefender_Final.ipynb``:

    HingRoBERTa-mixed  (l3cube-pune/hing-roberta-mixed, fine-tuned)
    XLM-R              (xlm-roberta-base, fine-tuned)
    IndicBERTv2        (ai4bharat/IndicBERTv2-MLM-only, fine-tuned)
    TF-IDF             (word 1-2gram + char 2-5gram -> LogisticRegression)

A prediction is the class-wise average of the four members' probabilities,
mirroring the notebook's ``cdd_proba`` function exactly (Section 19, "Load
the ensemble as one function").

Expected layout, as written by the notebook to its artifacts directory
(``MyDrive/xim_v4_final`` in Colab; copy locally to run this script)::

    model_HingRoBERTa-mixed/   # save_pretrained output (model + tokenizer)
    model_XLM-R/
    model_IndicBERTv2/
    tfidf_full.joblib          # joblib.dump of the fitted TF-IDF pipeline

Usage::

    python src/inference.py --models-dir /path/to/xim_v4_final "tu bahut bakwas aadmi hai"
"""

from __future__ import annotations

import argparse
import os
from typing import List

import joblib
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

ENCODER_DIRS = {
    "HingRoBERTa-mixed": "model_HingRoBERTa-mixed",
    "XLM-R": "model_XLM-R",
    "IndicBERTv2": "model_IndicBERTv2",
}
TFIDF_FILE = "tfidf_full.joblib"
MAX_LENGTH = 128


class CodeMixDeepDefender:
    """Soft-voting ensemble: HingRoBERTa-mixed + XLM-R + IndicBERTv2 + TF-IDF."""

    def __init__(self, models_dir: str = ".", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizers = {}
        self.encoders = {}
        for label, subdir in ENCODER_DIRS.items():
            path = os.path.join(models_dir, subdir)
            if not os.path.isdir(path):
                raise FileNotFoundError(
                    f"Missing fine-tuned model directory: {path}\n"
                    "Run notebooks/08_CodeMix_DeepDefender_Final.ipynb first "
                    "(Section 10, the refit-and-save step)."
                )
            self.tokenizers[label] = AutoTokenizer.from_pretrained(path)
            self.encoders[label] = (
                AutoModelForSequenceClassification.from_pretrained(path)
                .to(self.device)
                .eval()
            )

        tfidf_path = os.path.join(models_dir, TFIDF_FILE)
        if not os.path.isfile(tfidf_path):
            raise FileNotFoundError(
                f"Missing TF-IDF pipeline: {tfidf_path}\n"
                "Run notebooks/08_CodeMix_DeepDefender_Final.ipynb first (Section 7)."
            )
        self.tfidf = joblib.load(tfidf_path)

    @torch.no_grad()
    def _encoder_probs(self, label: str, texts: List[str], batch_size: int = 64) -> np.ndarray:
        tok = self.tokenizers[label]
        model = self.encoders[label]
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
            ).to(self.device)
            logits = model(**enc).logits
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(chunks)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return an (n, 3) array of class probabilities (columns CAG, NAG, OAG)."""
        texts = [normalize_hinglish(t) for t in texts]
        probs = [self._encoder_probs(label, texts) for label in ENCODER_DIRS]
        probs.append(self.tfidf.predict_proba(texts))
        return np.mean(probs, axis=0)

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
    parser = argparse.ArgumentParser(
        description="Classify Hinglish comments with CodeMix DeepDefender's soft vote."
    )
    parser.add_argument(
        "--models-dir",
        default=".",
        help="Directory containing model_HingRoBERTa-mixed/, model_XLM-R/, "
        "model_IndicBERTv2/ and tfidf_full.joblib.",
    )
    parser.add_argument("text", nargs="+", help="One or more comments to classify.")
    args = parser.parse_args()

    cdd = CodeMixDeepDefender(models_dir=args.models_dir)
    for text, res in zip(args.text, cdd.predict(args.text)):
        print(f"{text!r}")
        print(f"  -> {res['label']} ({res['label_long']}), confidence={res['confidence']:.3f}")
        print(f"     {res['probs']}")


if __name__ == "__main__":
    main()
