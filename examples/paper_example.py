"""The illustrative example from the article: reading the number 17 from an image of 8 by 9 pixels."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from ocredu import Pipeline
from ocredu.edu.classifier import CharClassifier, EduEngine
from ocredu.edu.features import make_glyph, zoning
from ocredu.edu.segment import segment
from ocredu.metrics import compare_numbers
from ocredu.preprocess import ink_mask
from ocredu.types import Reference

BRIGHTNESS = {"#": 80, "+": 130, ".": 200}
IMAGE = [
    ".........",
    "..#.+++#.",
    ".##....#.",
    "..#....#.",
    "..#...#..",
    "..#...#..",
    ".##...#..",
    ".........",
]
TEMPLATES = {
    "1": [".#", "##", ".#", ".#", ".#", ".#"],
    "4": ["#..#", "#..#", "####", "...#", "...#", "...#"],
    "7": ["####", "...#", "...#", "..#.", "..#.", "..#."],
}
SIZE = 10
GAP_RATIO = 0.7


def quarters(image):
    """Return the share of ink in each quarter: top left, top right, bottom left, bottom right."""
    return zoning(image, grid=2)


def ink_counts(glyph):
    """Return the number of ink pixels in each quarter."""
    return np.rint(quarters(glyph.image) * (SIZE // 2) ** 2).astype(int)


def template_glyph(rows):
    """Turn a drawn template into a normalized character."""
    mask = np.array([[255 * (char == "#") for char in row] for row in rows], dtype=np.uint8)
    box = (0, 0, mask.shape[1], mask.shape[0])
    return make_glyph(mask, box, box, SIZE)


def show(step, engine, image):
    """Run one threshold method and print all intermediate results."""
    report = Pipeline([step], engine).run(image, Reference({"1": "17"}))
    binary = report.steps[-1]
    mask = ink_mask(binary.image)
    ink = (mask > 0).astype(int)
    print(f"\n=== {step} ===")
    print("threshold:", binary.info.get("threshold", binary.params["threshold"]))
    print("\n".join("".join("#" if value else "." for value in row) for row in ink))
    print("ink in rows:   ", ink.sum(axis=1).tolist())
    print("ink in columns:", ink.sum(axis=0).tolist())
    for line in segment(binary.image, GAP_RATIO):
        for word in line.words:
            for box in word.chars:
                counts = ink_counts(make_glyph(mask, box, line.bbox, SIZE))
                distances = {
                    label: int(((counts - ink_counts(template_glyph(rows))) ** 2).sum())
                    for label, rows in TEMPLATES.items()
                }
                print(f"character at column {box[0]}: quarters {counts.tolist()}, squared distances {distances}")
    text = report.text()
    print("text:", text)
    print("CER:", report.metrics["cer"], " number recall:", report.metrics["number_recall"])
    print("numbers compared with the reference:", compare_numbers("17", text))


def main():
    """Print the image, the templates and both variants of the example."""
    image = np.array([[BRIGHTNESS[char] for char in row] for row in IMAGE], dtype=np.uint8)
    print(image)
    glyphs = [template_glyph(rows) for rows in TEMPLATES.values()]
    for label, glyph in zip(TEMPLATES, glyphs):
        print(f"template {label}: quarters {ink_counts(glyph).tolist()}")
    classifier = CharClassifier(KNeighborsClassifier(n_neighbors=1), quarters, size=SIZE)
    engine = EduEngine(model=classifier.fit(glyphs, list(TEMPLATES)), gap_ratio=GAP_RATIO)
    for step in ["binarize:method=fixed:threshold=127", "binarize:method=otsu"]:
        show(step, engine, image)


if __name__ == "__main__":
    main()