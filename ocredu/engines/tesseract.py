"""The Tesseract engine."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ocredu.engines.base import ENGINES, Engine, split_lang
from ocredu.types import Word

LANGUAGE_CODES = {
    "pl": "pol",
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
    "cs": "ces",
    "sk": "slk",
    "uk": "ukr",
    "ru": "rus",
}

WINDOWS_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def find_tesseract(cmd: str | None = None) -> str | None:
    """Look for the program in cmd, OCREDU_TESSERACT, PATH and the usual Windows folders."""
    for path in [cmd, os.environ.get("OCREDU_TESSERACT"), shutil.which("tesseract"), *WINDOWS_PATHS]:
        if path and Path(path).is_file():
            return str(path)
    return None


@ENGINES.add
@dataclass
class TesseractEngine(Engine):
    """Read text with Tesseract. The psm parameter selects the page layout mode."""

    name = "tesseract"
    psm: int = 3
    oem: int = 1
    cmd: str | None = None
    config: str = ""

    def __post_init__(self) -> None:
        import pytesseract

        path = find_tesseract(self.cmd)
        if path is None:
            raise RuntimeError("Tesseract not found. Install it, add it to PATH or set OCREDU_TESSERACT.")
        pytesseract.pytesseract.tesseract_cmd = path
        self.codes = [LANGUAGE_CODES.get(code, code) for code in split_lang(self.lang)]
        missing = sorted(set(self.codes) - set(pytesseract.get_languages()))
        if missing:
            raise RuntimeError(f"Tesseract language data missing: {missing}")

    @classmethod
    def available(cls) -> bool:
        """Tell whether both pytesseract and the Tesseract program are installed."""
        try:
            import pytesseract
        except ImportError:
            return False
        return find_tesseract() is not None

    def version(self) -> str:
        """Return the version of the Tesseract program."""
        import pytesseract

        return str(pytesseract.get_tesseract_version())

    def run(self, image: np.ndarray) -> list[Word]:
        """Read all words with their boxes, confidence, block and line numbers."""
        import pytesseract

        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            image,
            lang="+".join(self.codes),
            config=f"--psm {self.psm} --oem {self.oem} {self.config}",
            output_type=pytesseract.Output.DICT,
        )
        words = []
        blocks: dict = {}
        lines: dict = {}
        for i, text in enumerate(data["text"]):
            conf = float(data["conf"][i])
            if not text.strip() or conf < 0:
                continue
            line_key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            words.append(
                Word(
                    text=text.strip(),
                    bbox=(data["left"][i], data["top"][i], data["width"][i], data["height"][i]),
                    conf=conf / 100,
                    block=blocks.setdefault(line_key[0], len(blocks)),
                    line=lines.setdefault(line_key, len(lines)),
                )
            )
        return words
