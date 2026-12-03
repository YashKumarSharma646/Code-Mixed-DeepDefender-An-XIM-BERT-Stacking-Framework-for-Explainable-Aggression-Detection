"""Inference for CodeMix DeepDefender (CDD), v1 and v2.1.

Two systems can be loaded:

* **CDD-v2.1 (final, recommended)** — fitted by ``notebooks/10_CDD_v2.1.ipynb``.
  Members are trained on the combined data (TRAC-1 + direct-label corpora + synthetic, without
  label-mapped corpora). The combiner is a logistic-regression **stacker** over the members'
  log-probabilities. It is rebuilt from ``cdd_v21_definition.json``, which the notebook writes
  (a copy is in ``results/v2.1/``). Expected layout, as written to ``MyDrive/cdd_v21`` in Colab::

      models/HingRoBERTa-mixed__ALL__s42/   # save_pretrained output (model + tokenizer)
      models/XLM-R__ALL__s42/
      models/IndicBERTv2__ALL__s42/
      models/TF-IDF__ALL.joblib             # fitted TF-IDF -> LogisticRegression pipeline

* **CDD v1** — the soft vote from ``notebooks/08_CodeMix_DeepDefender_Final.ipynb``. Expected layout
  (``MyDrive/xim_v4_final``)::

      model_HingRoBERTa-mixed/  model_XLM-R/  model_IndicBERTv2/  tfidf_full.joblib

Both mirror the notebooks exactly: text is normalised with ``normalize_hinglish``, encoders use
``max_length=128`` and a softmax over their logits, and the class order is CAG, NAG, OAG.

Usage::

    # CDD-v2.1 (the definition file is read from results/v2.1/ unless --definition is given)
    python src/inference.py --version v2.1 --models-dir /path/to/cdd_v21 "tu bahut bakwas aadmi hai"

    # CDD v1
    python src/inference.py --version v1 --models-dir /path/to/xim_v4_final "tu bahut bakwas aadmi hai"
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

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
MAX_LENGTH = 128
EPS = 1e-7  # probability floor used by the v2.1 stacker (notebook 10, ``EPS``)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_V21_DEFINITION = os.path.join(REPO_ROOT, "results", "v2.1", "cdd_v21_definition.json")

# v1 layout (notebook 08)
V1_ENCODER_DIRS = {
    "HingRoBERTa-mixed": "model_HingRoBERTa-mixed",
    "XLM-R": "model_XLM-R",
    "IndicBERTv2": "model_IndicBERTv2",
}
V1_TFIDF_FILE = "tfidf_full.joblib"


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class _Members:
    """Loads encoders (save_pretrained dirs) and TF-IDF pipelines and returns their probabilities."""

    def __init__(self, paths: Dict[str, str], device: str):
        self.device = device
        self.order = list(paths)
        self.encoders = {}
        self.tfidf = {}
        for name, path in paths.items():
            if path.endswith(".joblib"):
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Missing TF-IDF pipeline: {path}")
                self.tfidf[name] = joblib.load(path)
            else:
                if not os.path.isfile(os.path.join(path, "config.json")):
                    raise FileNotFoundError(f"Missing fine-tuned model directory: {path}")
                tok = AutoTokenizer.from_pretrained(path)
                # weights are stored in fp16; compute in fp32 on CPU, fp16 is fine on GPU
                model = AutoModelForSequenceClassification.from_pretrained(path).float()
                if device == "cuda":
                    model = model.half()
                self.encoders[name] = (tok, model.to(device).eval())

    @torch.no_grad()
    def _encoder_probs(self, name: str, texts: List[str], batch_size: int = 64) -> np.ndarray:
        tok, model = self.encoders[name]
        chunks = []
        for i in range(0, len(texts), batch_size):
            enc = tok(
                texts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
            ).to(self.device)
            logits = model(**enc).logits.float()
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(chunks)

    def probs(self, texts: List[str]) -> List[np.ndarray]:
        """One (n, 3) array per member, in member order."""
        out = []
        for name in self.order:
            if name in self.tfidf:
                out.append(np.asarray(self.tfidf[name].predict_proba(texts), dtype=np.float32))
            else:
                out.append(self._encoder_probs(name, texts))
        return out


class CodeMixDeepDefender:
    """CDD-v2.1 (stacking, default) or CDD v1 (soft vote)."""

    def __init__(
        self,
        models_dir: str = ".",
        version: str = "v2.1",
        definition: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.version = version
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if version == "v1":
            paths = {k: os.path.join(models_dir, v) for k, v in V1_ENCODER_DIRS.items()}
            paths["TF-IDF"] = os.path.join(models_dir, V1_TFIDF_FILE)
            self.members = _Members(paths, device)
            return

        if version != "v2.1":
            raise ValueError("version must be 'v2.1' or 'v1'")
        definition = definition or DEFAULT_V21_DEFINITION
        with open(definition, encoding="utf-8") as f:
            spec = json.load(f)
        if spec.get("combiner") != "stacking":
            raise ValueError(f"{definition}: expected a stacking combiner, got {spec.get('combiner')!r}")
        self.coef = np.asarray(spec["stacking_coef"], dtype=np.float64)  # (3, 3 * n_members)
        self.intercept = np.asarray(spec["stacking_intercept"], dtype=np.float64)  # (3,)
        names = spec["members"]
        if self.coef.shape != (3, 3 * len(names)):
            raise ValueError(f"stacking_coef shape {self.coef.shape} does not match {len(names)} members")
        paths = {
            m: os.path.join(models_dir, "models", m + (".joblib" if m.startswith("TF-IDF") else ""))
            for m in names
        }
        self.members = _Members(paths, device)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return an (n, 3) array of class probabilities (columns CAG, NAG, OAG)."""
        texts = [normalize_hinglish(t) for t in texts]
        P = self.members.probs(texts)
        if self.version == "v1":
            return np.mean(P, axis=0)
        # notebook 10, Stacking._X: concatenated log-probabilities -> multinomial logistic regression
        X = np.concatenate([np.log(np.clip(p, EPS, 1.0)) for p in P], axis=1)
        return _softmax(X @ self.coef.T + self.intercept)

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
    parser = argparse.ArgumentParser(description="Classify Hinglish comments with CodeMix DeepDefender.")
    parser.add_argument("--version", choices=["v2.1", "v1"], default="v2.1")
    parser.add_argument(
        "--models-dir",
        default=".",
        help="v2.1: the notebook-10 artifacts folder (contains models/). "
        "v1: the notebook-08 folder (model_*/ and tfidf_full.joblib).",
    )
    parser.add_argument(
        "--definition",
        default=None,
        help="v2.1 only: path to cdd_v21_definition.json (default: results/v2.1/cdd_v21_definition.json).",
    )
    parser.add_argument("text", nargs="+", help="One or more comments to classify.")
    args = parser.parse_args()

    cdd = CodeMixDeepDefender(models_dir=args.models_dir, version=args.version, definition=args.definition)
    for text, res in zip(args.text, cdd.predict(args.text)):
        print(f"{text!r}")
        print(f"  -> {res['label']} ({res['label_long']}), confidence={res['confidence']:.3f}")
        print(f"     {res['probs']}")


if __name__ == "__main__":
    main()
