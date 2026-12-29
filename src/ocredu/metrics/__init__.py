"""Measures of OCR quality."""

from __future__ import annotations

from pathlib import Path

from ocredu.metrics.numbers import compare_numbers, extract_numbers, number_scores
from ocredu.metrics.reference import load_reference, parse_reference, word_recall
from ocredu.metrics.text import DEFAULT, Normalization, cer, confusions, normalize, wer
from ocredu.types import Reference


def evaluate(hyp: str, ref: Reference | str | Path, norm: Normalization = DEFAULT) -> dict:
    """Compute all measures. The reference is a Reference object or a path to a text file."""
    reference = ref if isinstance(ref, Reference) else load_reference(ref)
    text = reference.full_text()
    return {
        "cer": cer(hyp, text, norm),
        "wer": wer(hyp, text, norm),
        "word_recall": word_recall(hyp, text),
        "block_recall": {name: word_recall(hyp, block) for name, block in reference.blocks.items()},
        **number_scores(hyp, text),
        "confusions": confusions(hyp, text, norm=norm),
    }


__all__ = [
    "Normalization",
    "cer",
    "compare_numbers",
    "confusions",
    "evaluate",
    "extract_numbers",
    "load_reference",
    "normalize",
    "number_scores",
    "parse_reference",
    "wer",
    "word_recall",
]
