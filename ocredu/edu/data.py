"""Training data: characters drawn with fonts and characters cut out of images."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ocredu.edu.features import Glyph, make_glyph
from ocredu.edu.segment import LineBox, segment
from ocredu.metrics import load_reference
from ocredu.preprocess import ink_mask
from ocredu.types import Reference

POLISH_UPPER = "AĄBCĆDEĘFGHIJKLŁMNŃOÓPQRSŚTUVWXYZŹŻ"
POLISH_LOWER = "aąbcćdeęfghijklłmnńoópqrsśtuvwxyzźż"
DIGITS = "0123456789"
PUNCTUATION = ".,:;!?-()/%"
CHARSET = POLISH_UPPER + POLISH_LOWER + DIGITS + PUNCTUATION

FONT_DIRS = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".fonts",
    Path("/Library/Fonts"),
    Path("/System/Library/Fonts"),
]

FONT_NAMES = [
    "arial.ttf",
    "times.ttf",
    "georgia.ttf",
    "verdana.ttf",
    "calibri.ttf",
    "cour.ttf",
    "DejaVuSans.ttf",
    "DejaVuSerif.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSerif-Regular.ttf",
    "LiberationMono-Regular.ttf",
    "FreeSans.ttf",
    "FreeSerif.ttf",
]


def find_fonts(names: Sequence[str] = FONT_NAMES) -> list[Path]:
    """Find the listed fonts in the system font folders."""
    wanted = {n.lower() for n in names}
    found = {}
    for folder in FONT_DIRS:
        if not folder.is_dir():
            continue
        for path in folder.rglob("*.ttf"):
            key = path.name.lower()
            if key in wanted and key not in found:
                found[key] = path
    return sorted(found.values())


def render_char(char: str, font_path: str | Path, size: int = 28, font_size: int = 64) -> Glyph:
    """Draw one character with a font. The letters "Ajgl" set the height of the text line."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), font_size)

    def draw(text: str) -> np.ndarray:
        canvas = Image.new("L", (font_size * 3, font_size * 2), 255)
        ImageDraw.Draw(canvas).text((font_size // 2, font_size // 4), text, font=font, fill=0)
        return ink_mask(np.array(canvas))

    mask = draw(char)
    return make_glyph(mask, cv2.boundingRect(mask), cv2.boundingRect(draw("Ajgl")), size)


def font_dataset(
    chars: str = CHARSET, fonts: Sequence[str | Path] | None = None, size: int = 28
) -> tuple[list[Glyph], list[str]]:
    """Draw every character with every font. Return characters and labels."""
    fonts = list(fonts) if fonts is not None else find_fonts()
    if not fonts:
        raise RuntimeError("No fonts found. Pass font file paths with fonts=[...]")
    pairs = [(render_char(char, font, size), char) for font in fonts for char in chars]
    return [glyph for glyph, _ in pairs], [char for _, char in pairs]


def label_from_reference(
    image: np.ndarray, reference: Reference | str | Path, lines: list[LineBox] | None = None, size: int = 28
) -> tuple[list[Glyph], list[str], dict]:
    """Cut characters out of an image and label them with the reference text.

    Only words with the right number of characters are used. The last value reports how many that was.
    """
    if not isinstance(reference, Reference):
        reference = load_reference(reference)
    lines = segment(image) if lines is None else lines
    mask = ink_mask(image)
    ref_lines = [line.split() for line in reference.full_text().splitlines() if line.strip()]
    stats = {"lines": len(lines), "ref_lines": len(ref_lines), "words": 0, "words_used": 0, "chars": 0}
    glyphs, labels = [], []
    if len(lines) != len(ref_lines):
        return glyphs, labels, stats
    for line, ref_words in zip(lines, ref_lines):
        stats["words"] += len(ref_words)
        if len(line.words) != len(ref_words):
            continue
        for word, text in zip(line.words, ref_words):
            if len(word.chars) != len(text):
                continue
            stats["words_used"] += 1
            for char, label in zip(word.chars, text):
                glyphs.append(make_glyph(mask, char, line.bbox, size))
                labels.append(label)
    stats["chars"] = len(labels)
    return glyphs, labels, stats
