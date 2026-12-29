"""Teaching module: a small OCR engine built from segmentation, features and a classifier."""

from ocredu.edu.augment import augment, augment_dataset
from ocredu.edu.classifier import CharClassifier, EduEngine
from ocredu.edu.data import CHARSET, find_fonts, font_dataset, label_from_reference, render_char
from ocredu.edu.features import FEATURES, Glyph, extract, glyphs_from_segments
from ocredu.edu.segment import draw_segments, segment

__all__ = [
    "CHARSET",
    "FEATURES",
    "CharClassifier",
    "EduEngine",
    "Glyph",
    "augment",
    "augment_dataset",
    "draw_segments",
    "extract",
    "find_fonts",
    "font_dataset",
    "glyphs_from_segments",
    "label_from_reference",
    "render_char",
    "segment",
]
