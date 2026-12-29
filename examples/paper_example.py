"""The illustrative example from the article: reading the number 17 from an image of 8 by 9 pixels."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from ocredu import Pipeline
from ocredu.edu.classifier import CharClassifier, EduEngine
from ocredu.edu.features import make_glyph, zoning
from ocredu.edu.segment import segment
from ocredu.preprocess import ink_mask
from ocredu.types import Reference

BRIGHTNESS = {"#": 80, "+": 130, ".": 200}
ROWS = [
    ".........",
    "..#.+++#.",
    ".##....#.",
    "..#....#.",
    "..#...#..",
    "..#...#..",
    ".##...#..",
    ".........",
]
IMAGE = np.array([[BRIGHTNESS[char] for char in row] for row in ROWS], dtype=np.uint8)
TEMPLATES = {
    "1": [".#", "##", ".#", ".#", ".#", ".#"],
    "4": ["#..#", "#..#", "####", "...#", "...#", "...#"],
    "7": ["####", "...#", "...#", "..#.", "..#.", "..#."],
}
STEPS = {"fixed": "binarize:method=fixed:threshold=127", "Otsu": "binarize:method=otsu"}
SIZE = 10
GAP_RATIO = 0.7

BY_HAND = {
    "fixed": {
        "threshold": 127,
        "ink in columns": [0, 2, 6, 0, 0, 0, 3, 3, 0],
        "quarters": [[1, 3, 1, 3], [0, 3, 3, 0]],
        "distances": [{"1": 1, "4": 11, "7": 3}, {"1": 19, "4": 35, "7": 23}],
        "text": "11",
        "cer": 0.5,
        "number_recall": 0.0,
    },
    "Otsu": {
        "threshold": 130,
        "ink in columns": [0, 2, 6, 0, 1, 1, 4, 3, 0],
        "quarters": [[1, 3, 1, 3], [2, 4, 0, 3]],
        "distances": [{"1": 1, "4": 11, "7": 3}, {"1": 2, "4": 4, "7": 0}],
        "text": "17",
        "cer": 0.0,
        "number_recall": 1.0,
    },
}


def quarters(image):
    """Return the share of ink in each quarter: top left, top right, bottom left, bottom right."""
    return zoning(image, grid=2)


def ink_counts(glyph):
    """Return the number of ink pixels in each quarter."""
    return np.rint(quarters(glyph.image) * (SIZE // 2) ** 2).astype(int).tolist()


def template_glyph(rows):
    """Turn a drawn template into a normalized character."""
    mask = np.array([[255 * (char == "#") for char in row] for row in rows], dtype=np.uint8)
    box = (0, 0, mask.shape[1], mask.shape[0])
    return make_glyph(mask, box, box, SIZE)


def squared_distance(a, b):
    """Return the sum of squared differences between two lists of counts."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


def group_variance(threshold):
    """Divide the pixels at a threshold and return group sizes, means and the variance between groups."""
    ink, paper = IMAGE[IMAGE <= threshold], IMAGE[IMAGE > threshold]
    variance = len(ink) * len(paper) / IMAGE.size**2 * (ink.mean() - paper.mean()) ** 2
    return len(ink), len(paper), float(ink.mean()), float(paper.mean()), float(variance)


def calculate():
    """Run the example with both thresholds and return all intermediate results and binary images."""
    templates = {label: template_glyph(rows) for label, rows in TEMPLATES.items()}
    classifier = CharClassifier(KNeighborsClassifier(n_neighbors=1), quarters, size=SIZE)
    classifier.fit(list(templates.values()), list(templates))
    engine = EduEngine(model=classifier, gap_ratio=GAP_RATIO)
    results, images = {}, {}
    for name, step in STEPS.items():
        report = Pipeline([step], engine).run(IMAGE, Reference({"1": "17"}))
        record = report.steps[-1]
        mask = ink_mask(record.image)
        counts = [
            ink_counts(make_glyph(mask, box, line.bbox, SIZE))
            for line in segment(record.image, GAP_RATIO)
            for word in line.words
            for box in word.chars
        ]
        results[name] = {
            "threshold": int(record.info.get("threshold", record.params["threshold"])),
            "ink in columns": (mask > 0).sum(axis=0).tolist(),
            "quarters": counts,
            "distances": [
                {label: squared_distance(count, ink_counts(glyph)) for label, glyph in templates.items()}
                for count in counts
            ],
            "text": report.text(),
            "cer": report.metrics["cer"],
            "number_recall": report.metrics["number_recall"],
        }
        images[name] = record.image
    return results, images


def main():
    """Print all results and compare them with the values calculated by hand."""
    print(IMAGE)
    results, _ = calculate()
    for name, values in results.items():
        print(f"\n=== {name} threshold ===")
        for key, value in values.items():
            print(f"{key + ':':<16} {value}")
    print("\nSUCCESS: all values equal the hand calculation" if results == BY_HAND else "\nERROR: values differ")


if __name__ == "__main__":
    main()