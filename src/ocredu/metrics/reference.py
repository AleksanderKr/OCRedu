"""Reference texts, optionally divided into blocks."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ocredu.metrics.text import Normalization, normalize
from ocredu.types import Reference

HEADER = re.compile(r"^\[(?:BLOCK|BLOK)\s+([^\]:]+)(?::[^\]]*)?\]$", re.IGNORECASE)


def parse_reference(text: str) -> Reference:
    """Split text at headers such as [BLOCK 1: title]. Text without headers is one block."""
    blocks: dict[str, list[str]] = {}
    current = "1"
    for line in text.splitlines():
        header = HEADER.match(line.strip())
        if header:
            current = header.group(1).strip()
            blocks[current] = []
        elif line.strip() or current in blocks:
            blocks.setdefault(current, []).append(line)
    return Reference({name: "\n".join(lines).strip() for name, lines in blocks.items()})


def load_reference(path: str | Path) -> Reference:
    """Read a reference from a UTF-8 text file."""
    return parse_reference(Path(path).read_text(encoding="utf-8-sig"))


def word_recall(hyp: str, ref: str) -> float:
    """Return the share of reference words present in the result, ignoring order and punctuation."""
    norm = Normalization(strip_punctuation=True)
    expected = Counter(normalize(ref, norm).split())
    found = Counter(normalize(hyp, norm).split())
    return (expected & found).total() / expected.total() if expected else 1.0
