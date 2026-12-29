"""Checking whether numbers survived recognition and correction."""

from __future__ import annotations

import re
from collections import Counter

NUMBER = re.compile(r"(?<!\w)\d+(?:[.,/-]\d+)*")


def extract_numbers(text: str) -> list[str]:
    """Find numbers, including dates, fractions and ranges such as 14.03.2026, 1/2 or 8-10."""
    return NUMBER.findall(text.replace("\u2013", "-").replace("\u2212", "-"))


def compare_numbers(before: str, after: str) -> dict:
    """List the numbers that disappeared from a text or were added to it."""
    old, new = Counter(extract_numbers(before)), Counter(extract_numbers(after))
    return {
        "ok": old == new,
        "missing": sorted((old - new).elements()),
        "added": sorted((new - old).elements()),
    }


def number_scores(hyp: str, ref: str) -> dict[str, float]:
    """Return the share of reference numbers that were found and of found numbers that are correct."""
    expected, found = Counter(extract_numbers(ref)), Counter(extract_numbers(hyp))
    matched = (expected & found).total()
    return {
        "number_recall": matched / expected.total() if expected else 1.0,
        "number_precision": matched / found.total() if found else 1.0,
    }
