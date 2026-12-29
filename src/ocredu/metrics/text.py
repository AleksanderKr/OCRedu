"""Text comparison based on edit distance."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein


@dataclass(frozen=True)
class Normalization:
    """Differences that should be ignored when two texts are compared."""

    collapse_whitespace: bool = True
    case_sensitive: bool = True
    strip_punctuation: bool = False


DEFAULT = Normalization()


def normalize(text: str, norm: Normalization = DEFAULT) -> str:
    """Prepare text for comparison. Accented letters always get the same Unicode form."""
    text = unicodedata.normalize("NFC", text)
    if not norm.case_sensitive:
        text = text.lower()
    if norm.strip_punctuation:
        text = "".join(char for char in text if not unicodedata.category(char).startswith("P"))
    if norm.collapse_whitespace:
        text = re.sub(r"\s+", " ", text).strip()
    return text


def cer(hyp: str, ref: str, norm: Normalization = DEFAULT) -> float:
    """Character error rate: edits needed to fix the result, divided by the reference length."""
    hyp, ref = normalize(hyp, norm), normalize(ref, norm)
    return Levenshtein.distance(hyp, ref) / max(1, len(ref))


def wer(hyp: str, ref: str, norm: Normalization = DEFAULT) -> float:
    """Word error rate: the same measure as CER, counted in words."""
    hyp_words, ref_words = normalize(hyp, norm).split(), normalize(ref, norm).split()
    return Levenshtein.distance(hyp_words, ref_words) / max(1, len(ref_words))


def confusions(hyp: str, ref: str, top: int = 10, norm: Normalization = DEFAULT) -> list[tuple[str, str, int]]:
    """Return the most frequent errors as (reference character, result character, count)."""
    hyp, ref = normalize(hyp, norm), normalize(ref, norm)
    counts: Counter = Counter()
    for edit in Levenshtein.editops(ref, hyp):
        expected = "" if edit.tag == "insert" else ref[edit.src_pos]
        found = "" if edit.tag == "delete" else hyp[edit.dest_pos]
        counts[expected, found] += 1
    return [(expected, found, count) for (expected, found), count in counts.most_common(top)]
