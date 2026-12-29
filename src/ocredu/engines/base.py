"""The base class for OCR engines."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ocredu.preprocess import check_image
from ocredu.registry import Component, Registry
from ocredu.types import OcrResult, Word

ENGINES = Registry("engine")


@dataclass
class Engine(Component):
    """An OCR engine. Subclasses implement run()."""

    lang: str = "pl"

    def version(self) -> str:
        """Return the version of the underlying library."""
        return "unknown"

    def run(self, image: np.ndarray) -> list[Word]:
        """Find and read all words in the image."""
        raise NotImplementedError

    def recognize(self, image: np.ndarray) -> OcrResult:
        """Read the image and measure how long it takes."""
        check_image(image, f"{self.name} input")
        start = time.perf_counter()
        words = self.run(image)
        return OcrResult(words, self.describe(), time.perf_counter() - start)

    def describe(self) -> str:
        """Return the name, version and parameters as text."""
        params = ", ".join(f"{key}={value}" for key, value in self.params().items())
        return f"{self.name} {self.version()} ({params})"


def split_lang(lang: str) -> list[str]:
    """Split a language description such as "pl+en" into codes."""
    return [code.strip().lower() for code in lang.replace(",", "+").split("+") if code.strip()]
