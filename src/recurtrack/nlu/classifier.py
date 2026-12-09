"""TF-IDF + Logistic Regression intent classifier (owner: M1).

Why this model:
* **Fast and offline**: under 1 ms per prediction on a laptop, no GPU, no network. It is
  the path that answers most turns and the full fallback when the LLM is unavailable.
* **Probabilities**: Logistic Regression gives a probability per intent, and the hybrid
  policy compares the top probability with a threshold to decide when to ask the LLM.
* **Explainable**: the largest coefficients show which words drive each intent.

Features: word 1-2 grams (phrasing such as "what if", "is actually") plus character 2-5
grams inside word boundaries (robust to typos such as "statment", "nopes"). Text is
masked first (``<merchant> is actually <amount>``) so merchant names and numbers don't
leak into the intent decision.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from recurtrack.nlu.entities import mask_entities, normalise_text
from recurtrack.nlu.intents import Intent
from recurtrack.nlu.merchant_normaliser import MerchantNormaliser, default_normaliser

DEFAULT_TRAIN_PATH = Path(__file__).resolve().parents[3] / "data" / "nlu_train.jsonl"


def load_jsonl(path: Path) -> tuple[list[str], list[str]]:
    """Read ``{"text", "intent"}`` lines into parallel lists.

    Raises:
        ValueError: if a line has an intent that is not in ``Intent``.
    """
    texts, labels = [], []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["intent"] not in Intent.__members__.values():
            raise ValueError(f"{path.name}:{line_no}: unknown intent {row['intent']!r}")
        texts.append(row["text"])
        labels.append(row["intent"])
    return texts, labels


class IntentClassifier:
    """Masking + TF-IDF features + multinomial Logistic Regression."""

    def __init__(self, normaliser: MerchantNormaliser, c: float = 10.0) -> None:
        self.normaliser = normaliser
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                            (
                                "chars",
                                TfidfVectorizer(
                                    analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True
                                ),
                            ),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(C=c, max_iter=2000, random_state=0)),
            ]
        )
        self._fitted = False

    def preprocess(self, text: str) -> str:
        """Normalise and mask slot values (the exact input the model sees)."""
        return mask_entities(normalise_text(text), self.normaliser)

    def fit(self, texts: list[str], labels: list[str]) -> IntentClassifier:
        """Train on raw texts; returns self."""
        self.pipeline.fit([self.preprocess(t) for t in texts], labels)
        self._fitted = True
        return self

    def predict_many(self, texts: list[str]) -> list[tuple[Intent, float]]:
        """(top intent, its probability) per text.

        Raises:
            RuntimeError: if called before ``fit``.
        """
        if not self._fitted:
            raise RuntimeError("IntentClassifier.fit() must be called first")
        probs = self.pipeline.predict_proba([self.preprocess(t) for t in texts])
        classes = self.pipeline.classes_
        return [(Intent(classes[row.argmax()]), float(row.max())) for row in probs]

    def predict(self, text: str) -> tuple[Intent, float]:
        """(top intent, its probability) for one text."""
        return self.predict_many([text])[0]


@lru_cache(maxsize=1)
def default_classifier() -> IntentClassifier:
    """Classifier trained on the bundled training set (trained once per process, < 1 s).

    Training at start-up instead of loading a pickle keeps the repository free of binary
    model files and guarantees the model always matches the training data in git.
    """
    texts, labels = load_jsonl(DEFAULT_TRAIN_PATH)
    return IntentClassifier(default_normaliser()).fit(texts, labels)
