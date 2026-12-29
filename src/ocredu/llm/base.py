"""Correction of OCR results with a language model."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace

from ocredu.registry import Component, Registry
from ocredu.types import OcrResult

CORRECTORS = Registry("corrector")

SYSTEM_PROMPT = (
    "You correct the output of an OCR engine. "
    "Fix only characters that were misread by OCR, such as wrong letters, missing diacritics "
    "or split and merged words. "
    "Do not add, remove, reorder or rephrase any content. "
    "Do not complete words or sentences that are cut off. "
    "Keep every number, date, unit and amount exactly as it is unless it is clearly an OCR error of a single character. "
    "Keep the original line breaks and blank lines. "
    "Words in double square brackets were read with low confidence; check them first and remove the brackets. "
    "Answer in the same language as the text. "
    "Return only the corrected text, with no introduction, notes or formatting."
)


@dataclass
class Correction:
    """The corrected text and everything needed to repeat the correction."""

    text: str
    model: str
    params: dict
    prompt: str
    raw_response: str
    elapsed_s: float


@dataclass
class Corrector(Component):
    """A language model that corrects OCR results. Subclasses implement complete()."""

    model: str = ""
    temperature: float = 0.0
    seed: int = 0
    mark: bool = True
    threshold: float = 0.6
    system: str = SYSTEM_PROMPT

    def complete(self, system: str, user: str) -> str:
        """Send the system prompt and the user message to the model and return its answer."""
        raise NotImplementedError

    def correct(self, result: OcrResult) -> Correction:
        """Correct an OCR result. With mark=True uncertain words are pointed out to the model."""
        prompt = mark_uncertain(result, self.threshold) if self.mark else result.text()
        start = time.perf_counter()
        answer = self.complete(self.system, prompt)
        return Correction(
            text=clean_response(answer),
            model=f"{self.name}:{self.model}",
            params=self.params(),
            prompt=prompt,
            raw_response=answer,
            elapsed_s=time.perf_counter() - start,
        )


def mark_uncertain(result: OcrResult, threshold: float) -> str:
    """Return the text with low confidence words in double square brackets."""
    words = [
        replace(w, text=f"[[{w.text}]]") if w.conf is not None and w.conf < threshold else w
        for w in result.words
    ]
    return replace(result, words=words).text()


def clean_response(text: str) -> str:
    """Remove code fences and leftover brackets from the answer of the model."""
    text = text.strip()
    fence = re.match(r"^```[\w-]*\n(.*?)\n?```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    return re.sub(r"\[\[(.*?)\]\]", r"\1", text).strip()
