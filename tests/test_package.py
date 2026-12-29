"""Checks of the paper example, segmentation, preprocessing steps, component names and the pipeline."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocredu import Pipeline
from ocredu.edu.segment import cut_wide, find_runs
from ocredu.engines import Engine
from ocredu.llm import Corrector
from ocredu.preprocess import STEPS
from ocredu.types import Reference, Word

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import paper_example


def text_page(angle=0.0):
    """Draw a white page with rows of dark marks, rotated by an angle in degrees."""
    page = np.full((400, 600), 255, np.uint8)
    for y in range(80, 330, 30):
        for x in range(100, 500, 40):
            page[y:y + 10, x:x + 28] = 0
    matrix = cv2.getRotationMatrix2D((300, 200), angle, 1)
    return cv2.warpAffine(page, matrix, (600, 400), borderValue=255)


def test_paper_example():
    """All values of the example equal the hand calculation from the article."""
    results, _ = paper_example.calculate()
    assert results == paper_example.BY_HAND


def test_paper_example_variance():
    """Both variances from the article are correct and the second one is larger."""
    assert paper_example.group_variance(80) == pytest.approx((14, 58, 80, 196.38, 2121.5), abs=0.05)
    assert paper_example.group_variance(130) == pytest.approx((17, 55, 88.82, 200, 2229.3), abs=0.05)


def test_find_runs():
    """Ranges with a gap smaller than min_gap are joined."""
    profile = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1])
    assert find_runs(profile, min_gap=1) == [(1, 3), (4, 5), (8, 9)]
    assert find_runs(profile, min_gap=2) == [(1, 5), (8, 9)]


@pytest.mark.parametrize("width", range(1, 12))
@pytest.mark.parametrize("empty_first", [False, True])
def test_cutting_always_ends(width, empty_first):
    """Small and wide shapes are cut into parts that cover the whole width."""
    region = np.ones((3, width), np.uint8)
    region[:, 0] = 0 if empty_first else 1
    parts = cut_wide(region, (0, 0, width, 3), max_width=0.9)
    assert sum(part[2] for part in parts) == width
    assert all(part[2] > 0 for part in parts)


@pytest.mark.parametrize("method", ["fixed", "otsu", "adaptive", "sauvola"])
def test_binarize(method):
    """Every method gives only black and white and keeps dark marks on white paper."""
    page = text_page()
    binary = STEPS.parse(f"binarize:method={method}").apply(page).image
    assert set(np.unique(binary)) <= {0, 255}
    assert np.mean(binary == page) > 0.99


@pytest.mark.parametrize("angle", [-6, 4])
def test_deskew(angle):
    """The step finds the rotation and removes it."""
    output = STEPS.parse("deskew").apply(text_page(angle))
    assert output.info["angle_deg"] == pytest.approx(-angle, abs=0.3)
    again = STEPS.parse("deskew").apply(output.image)
    assert abs(again.info["angle_deg"]) <= 0.3


def test_perspective_finds_page():
    """The corners of a gray page on a brown table are found."""
    corners = np.array([[150, 100], [480, 130], [520, 700], [100, 680]])
    photo = np.full((800, 600, 3), (60, 120, 180), np.uint8)
    cv2.fillPoly(photo, [corners], (200, 200, 200))
    info = STEPS.parse("perspective").apply(photo).info
    assert info["found_page"]
    assert np.abs(np.array(info["corners"]) - corners).max() <= 8


def test_perspective_without_page():
    """An image without a visible page is not changed."""
    image = np.full((400, 300, 3), 255, np.uint8)
    output = STEPS.parse("perspective").apply(image)
    assert not output.info["found_page"]
    assert np.array_equal(output.image, image)


def test_simple_steps():
    """Grayscale, resize, denoise and invert do what their names say."""
    color = np.full((20, 30, 3), 200, np.uint8)
    assert STEPS.parse("grayscale").apply(color).image.shape == (20, 30)
    assert STEPS.parse("resize:scale=2").apply(color).image.shape == (40, 60, 3)
    assert STEPS.parse("invert:auto=false").apply(color).image.max() == 55
    dotted = np.full((9, 9), 255, np.uint8)
    dotted[4, 4] = 0
    assert STEPS.parse("denoise").apply(dotted).image.min() == 255


def test_component_names():
    """Parameters are read from text, and unknown names and parameters are reported."""
    step = STEPS.parse("binarize:method=sauvola:k=0.3:block_size=15")
    assert (step.method, step.k, step.block_size) == ("sauvola", 0.3, 15)
    with pytest.raises(ValueError):
        STEPS.parse("unknown")
    with pytest.raises(ValueError):
        STEPS.parse("binarize:unknown=1")


@dataclass
class FixedEngine(Engine):
    """An engine that always returns the same three words, the last one uncertain and misread."""

    name = "fixed"

    def run(self, image):
        """Return the words."""
        return [Word("17", (5, 5, 20, 10), 0.9), Word("g", (30, 5, 8, 10), 0.9), Word("sa1t", (45, 5, 30, 10), 0.3)]


@dataclass
class CarelessCorrector(Corrector):
    """A corrector that repairs a word and changes a number."""

    name = "careless"

    def complete(self, system, user):
        """Return the changed text."""
        return user.replace("sa1t", "salt").replace("17", "71")


def darker(image):
    """A preprocessing step written as a plain function."""
    return cv2.convertScaleAbs(image, alpha=0.8)


def test_pipeline(tmp_path):
    """Steps, engine, correction, measures and saving work together."""
    image = np.full((30, 90, 3), 255, np.uint8)
    pipeline = Pipeline(["grayscale", darker], FixedEngine(), corrector=CarelessCorrector())
    report = pipeline.run(image, Reference({"1": "17 g salt"}), measure_each_step=True)

    assert [row["step"] for row in report.rows()] == ["input", "grayscale", "darker", "llm"]
    assert report.image.ndim == 2 and report.image.max() == 204
    assert report.ocr.text() == "17 g sa1t"
    assert report.metrics["cer"] == pytest.approx(1 / 9)
    assert "[[sa1t]]" in report.correction.prompt
    assert report.text() == "71 g salt"
    assert report.corrected_metrics["cer"] == pytest.approx(2 / 9)
    assert report.changed_numbers == {"ok": False, "missing": ["17"], "added": ["71"]}

    folder = report.save(tmp_path / "run")
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert [step["name"] for step in saved["steps"]] == ["input", "grayscale", "darker"]
    assert (folder / "corrected.txt").read_text(encoding="utf-8") == "71 g salt"