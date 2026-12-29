"""Running preprocessing, recognition, correction and evaluation as one pipeline."""

from __future__ import annotations

import json
import platform
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np

from ocredu.engines import ENGINES, Engine
from ocredu.images import read_image, write_image
from ocredu.llm import CORRECTORS, Correction, Corrector
from ocredu.metrics import compare_numbers, evaluate, load_reference
from ocredu.preprocess import Step, as_step
from ocredu.types import OcrResult, Reference
from ocredu.viz import draw_words

if TYPE_CHECKING:
    import pandas

TABLE_COLUMNS = ("cer", "wer", "word_recall", "number_recall", "number_precision")


@dataclass
class StepRecord:
    """The image after one step, with OCR results and metrics when they were computed."""

    name: str
    params: dict
    info: dict
    image: np.ndarray
    elapsed_s: float = 0.0
    ocr: OcrResult | None = None
    metrics: dict | None = None

    def summary(self) -> dict:
        """Return everything except the image and the words."""
        return {
            "name": self.name,
            "params": self.params,
            "info": self.info,
            "elapsed_s": self.elapsed_s,
            "mean_confidence": self.ocr.mean_confidence() if self.ocr else None,
            "metrics": self.metrics,
        }


@dataclass
class RunReport:
    """The result of a pipeline run."""

    steps: list[StepRecord]
    environment: dict
    correction: Correction | None = None
    corrected_metrics: dict | None = None
    changed_numbers: dict | None = None

    @property
    def image(self) -> np.ndarray:
        """The image that was given to the OCR engine."""
        return self.steps[-1].image

    @property
    def ocr(self) -> OcrResult:
        """The OCR result for the final image."""
        return self.steps[-1].ocr

    @property
    def metrics(self) -> dict | None:
        """The metrics for the final image, before correction."""
        return self.steps[-1].metrics

    def text(self) -> str:
        """Return the corrected text, or the OCR text when there was no correction."""
        return self.correction.text if self.correction else self.ocr.text()

    def rows(self) -> list[dict]:
        """Return a table with one row for every measured step."""
        measured = [(s.name, s.metrics, s.ocr.mean_confidence()) for s in self.steps if s.metrics]
        if self.corrected_metrics:
            measured.append(("llm", self.corrected_metrics, None))
        return [
            {"step": name, **{key: metrics[key] for key in TABLE_COLUMNS}, "mean_confidence": confidence}
            for name, metrics, confidence in measured
        ]

    def to_dataframe(self) -> pandas.DataFrame:
        """Return the table as a pandas DataFrame."""
        import pandas

        return pandas.DataFrame(self.rows())

    def summary(self) -> dict:
        """Return parameters, versions, times and metrics."""
        data = {
            "engine": self.ocr.engine,
            "ocr_elapsed_s": self.ocr.elapsed_s,
            "word_count": len(self.ocr.words),
            "steps": [s.summary() for s in self.steps],
            "environment": self.environment,
        }
        if self.correction:
            data["correction"] = {
                **asdict(self.correction),
                "metrics": self.corrected_metrics,
                "changed_numbers": self.changed_numbers,
            }
        return data

    def save(self, out_dir: str | Path, step_images: bool = True) -> Path:
        """Write the summary, texts, words and images to a folder."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run.json", self.summary())
        write_json(out / "words.json", [asdict(w) for w in self.ocr.words])
        (out / "text.txt").write_text(self.ocr.text(), encoding="utf-8")
        if self.correction:
            (out / "corrected.txt").write_text(self.correction.text, encoding="utf-8")
        write_image(out / "overlay.png", draw_words(self.image, self.ocr))
        if step_images:
            (out / "steps").mkdir(exist_ok=True)
            for number, step in enumerate(self.steps):
                write_image(out / "steps" / f"{number:02d}_{safe_name(step.name)}.png", step.image)
        return out


class Pipeline:
    """A sequence of steps, an OCR engine and an optional corrector."""

    def __init__(
        self,
        steps: list[Step | str | Callable[[np.ndarray], np.ndarray]] | None = None,
        engine: Engine | str = "tesseract",
        lang: str = "pl",
        corrector: Corrector | str | None = None,
    ) -> None:
        self.steps = [as_step(step) for step in steps or []]
        self.engine = ENGINES.parse(engine, lang=lang) if isinstance(engine, str) else engine
        self.corrector = CORRECTORS.parse(corrector) if isinstance(corrector, str) else corrector

    def run(
        self,
        image: np.ndarray | str | Path,
        reference: Reference | str | Path | None = None,
        measure_each_step: bool = False,
    ) -> RunReport:
        """Process an image. The image and the reference can be objects or file paths."""
        if not isinstance(image, np.ndarray):
            image = read_image(image)
        if reference is not None and not isinstance(reference, Reference):
            reference = load_reference(reference)

        records = [StepRecord("input", {}, {}, image)]
        for step in self.steps:
            start = time.perf_counter()
            output = step.apply(records[-1].image)
            elapsed = time.perf_counter() - start
            records.append(StepRecord(step.name, step.params(), output.info, output.image, elapsed))

        for record in records if measure_each_step else records[-1:]:
            record.ocr = self.engine.recognize(record.image)
            if reference:
                record.metrics = evaluate(record.ocr.text(), reference)

        report = RunReport(records, environment())
        if self.corrector:
            report.correction = self.corrector.correct(report.ocr)
            report.changed_numbers = compare_numbers(report.ocr.text(), report.correction.text)
            if reference:
                report.corrected_metrics = evaluate(report.correction.text, reference)
        return report


def environment() -> dict[str, str]:
    """Return the versions that can affect the results."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }


def safe_name(text: str) -> str:
    """Replace characters that are not allowed in file names."""
    return re.sub(r"[^\w.-]+", "_", text).strip("_") or "step"


def write_json(path: Path, data: dict | list) -> None:
    """Save data as JSON. NumPy values are converted to plain Python values."""
    text = json.dumps(data, ensure_ascii=False, indent=2, default=lambda value: value.tolist())
    path.write_text(text, encoding="utf-8")
