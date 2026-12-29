"""A character classifier built with scikit-learn and an OCR engine based on it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ocredu.edu.features import Glyph, extract, glyphs_from_segments
from ocredu.edu.segment import segment
from ocredu.engines import ENGINES, Engine
from ocredu.types import Word


def make_logreg() -> Any:
    """Create logistic regression with the same regularization in old and new versions of scikit-learn."""
    from sklearn.linear_model import LogisticRegression

    strength = {"alpha": 10.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.1}
    return LogisticRegression(max_iter=1000, **strength)


def make_model(name: str, seed: int = 0) -> Any:
    """Create a scikit-learn model: forest, logreg, knn or tree."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    models = {
        "forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "logreg": make_pipeline(StandardScaler(), make_logreg()),
        "knn": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "tree": DecisionTreeClassifier(criterion="entropy", random_state=seed),
    }
    if name not in models:
        raise ValueError(f"Unknown model {name!r}, available: {sorted(models)}")
    return models[name]


class CharClassifier:
    """Recognizes single characters. Combines a feature method with a classification model.

    With use_size=True the size and position of a character are used as additional features.
    """

    def __init__(
        self,
        model: str | Any = "forest",
        features: str | Callable[[np.ndarray], np.ndarray] = "hog",
        use_size: bool = False,
        size: int = 28,
        seed: int = 0,
    ) -> None:
        self.model = make_model(model, seed) if isinstance(model, str) else model
        self.features = features
        self.use_size = use_size
        self.size = size
        self.name = model if isinstance(model, str) else type(model).__name__

    def __repr__(self) -> str:
        features = self.features if isinstance(self.features, str) else self.features.__name__
        return f"CharClassifier({self.name}, {features}, use_size={self.use_size})"

    def fit(self, glyphs: list[Glyph], labels: Sequence[str]) -> CharClassifier:
        """Train the model on characters with known labels."""
        self.model.fit(extract(glyphs, self.features, self.use_size), np.array(labels))
        return self

    def predict(self, glyphs: list[Glyph]) -> tuple[list[str], np.ndarray]:
        """Return the most probable letter for every character and its probability."""
        if not glyphs:
            return [], np.zeros(0)
        probabilities = self.model.predict_proba(extract(glyphs, self.features, self.use_size))
        return self.model.classes_[probabilities.argmax(axis=1)].tolist(), probabilities.max(axis=1)

    def score(self, glyphs: list[Glyph], labels: Sequence[str]) -> float:
        """Return the share of correctly recognized characters."""
        return float(np.mean(np.array(self.predict(glyphs)[0]) == np.array(labels)))

    def save(self, path: str | Path) -> Path:
        """Save the trained classifier to a file."""
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: str | Path) -> CharClassifier:
        """Load a classifier. Open only files you trust, because loading can run code."""
        import joblib

        if not Path(path).is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        return joblib.load(path)


@ENGINES.add
@dataclass
class EduEngine(Engine):
    """An OCR engine that segments the page and classifies every character.

    The model is a trained CharClassifier or a path to a saved one. Characters with
    probability below min_conf are replaced with the reject character.
    """

    name = "edu"
    model: CharClassifier | str | None = None
    min_conf: float = 0.0
    reject: str = "?"
    gap_ratio: float = 0.25

    def __post_init__(self) -> None:
        if self.model is None:
            raise ValueError("edu: pass a trained model, e.g. edu:model=models/edu.joblib")
        self.classifier = self.model if isinstance(self.model, CharClassifier) else CharClassifier.load(self.model)

    @classmethod
    def available(cls) -> bool:
        """Tell whether scikit-learn is installed."""
        try:
            import sklearn
        except ImportError:
            return False
        return True

    def version(self) -> str:
        """Return the classifier description and the scikit-learn version."""
        import sklearn

        return f"{self.classifier!r} sklearn {sklearn.__version__}"

    def run(self, image: np.ndarray) -> list[Word]:
        """Segment the image, classify all characters and join them into words."""
        lines = segment(image, self.gap_ratio)
        chars, confidences = self.classifier.predict(glyphs_from_segments(image, lines, self.classifier.size))
        chars = [char if conf >= self.min_conf else self.reject for char, conf in zip(chars, confidences)]
        words = []
        start = 0
        for line_number, line in enumerate(lines):
            for word in line.words:
                end = start + len(word.chars)
                if word.chars:
                    conf = float(confidences[start:end].mean())
                    words.append(Word("".join(chars[start:end]), word.bbox, conf, line=line_number))
                start = end
        return words