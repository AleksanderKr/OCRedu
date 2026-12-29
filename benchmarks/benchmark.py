"""Measure preprocessing steps, OCR engines and correction with a language model, and save tables to CSV files.

The parts "edu" and "books" need two files from https://zenodo.org/record/5068735, unpacked in data/old_books.

A part that cannot run on this computer is skipped and its saved results are not changed.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

from ocredu import Pipeline
from ocredu.edu.augment import augment_dataset
from ocredu.edu.classifier import CharClassifier, EduEngine
from ocredu.edu.data import font_dataset
from ocredu.edu.features import FEATURES
from ocredu.images import read_image
from ocredu.metrics import load_reference, parse_reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / "models" / "edu.joblib"
PHOTOS = ("flat", "angle", "rotated", "shadow")
STEPS = ["perspective", "grayscale", "denoise", "binarize:method=sauvola", "deskew"]
BOOK_IMAGES = DATA / "old_books" / "old_books_01_col" / "old_books" / "01_col"
BOOK_TEXTS = DATA / "old_books" / "ground_truth" / "ground_truth" / "old_books_gt"
LLM = "ollama:model=llama3.1:8b"
LLM_PHOTOS = ("angle", "rotated")
MEASURES = ("cer", "wer", "word_recall", "number_recall", "number_precision")


def measures(metrics):
    """Select the measures saved in the tables."""
    return {name: metrics[name] for name in MEASURES}


def load_photos():
    """Read the photos and their common reference text."""
    images = {name: read_image(DATA / f"rye_bread_{name}.jpg") for name in PHOTOS}
    return images, load_reference(DATA / "rye_bread.txt")


def edu_engine():
    """Load the teaching engine, or train it on system fonts when there is no saved model."""
    if not MODEL.is_file():
        print("training the edu engine", flush=True)
        CharClassifier("forest", "hog", use_size=True).fit(*augment_dataset(*font_dataset())).save(MODEL)
    return EduEngine(model=str(MODEL))


def run_edu():
    """Compare features, classifiers and augmentation in the teaching engine.

    The ten book pages used here are different from the pages used in the part "books".
    """
    scans = sorted(BOOK_IMAGES.glob("*.tiff"))
    if not scans:
        raise RuntimeError(f"no scans in {BOOK_IMAGES}")
    pages = [("test", read_image(DATA / "test.png"), load_reference(DATA / "test.txt"))]
    for i in range(EDU_PAGES):
        path = scans[i * len(scans) // EDU_PAGES + 5]
        pages.append((path.stem, read_image(path), parse_reference(read_text(BOOK_TEXTS / f"{path.stem}.txt"))))
    fonts = font_dataset()
    rows = []
    for augmented, (glyphs, labels) in (("no", fonts), ("yes", augment_dataset(*fonts))):
        for model in MODELS:
            for features in FEATURES:
                start = time.perf_counter()
                classifier = CharClassifier(model, features, use_size=True).fit(glyphs, labels)
                train_s = time.perf_counter() - start
                engine = EduEngine(model=classifier)
                for name, image, reference in pages:
                    report = Pipeline([], engine).run(image, reference)
                    rows.append({
                        "image": name,
                        "augmentation": augmented,
                        "model": model,
                        "features": features,
                        "characters": len(labels),
                        **measures(report.metrics),
                        "train_s": train_s,
                        "ocr_s": report.ocr.elapsed_s,
                    })
                books = statistics.median(row["cer"] for row in rows[-EDU_PAGES:])
                clean = rows[-EDU_PAGES - 1]["cer"]
                print(
                    f"edu: augmentation {augmented:<4} {model:<7} {features:<12} "
                    f"CER test {clean:.3f}, books {books:.3f}, training {train_s:.1f} s",
                    flush=True,
                )
    return {"edu": rows}


def run_steps():
    """Measure Tesseract after every preprocessing step."""
    images, reference = load_photos()
    pipeline = Pipeline(STEPS, "tesseract", "en")
    rows = []
    for name, image in images.items():
        print(f"steps: {name}", flush=True)
        report = pipeline.run(image, reference, measure_each_step=True)
        for step in report.steps:
            rows.append({"image": name, "step": step.name, **measures(step.metrics), "ocr_s": step.ocr.elapsed_s})
    return {"steps": rows}


def run_engines():
    """Compare engines on the photos and on a clean page with one column."""
    images, reference = load_photos()
    engines = ("tesseract", "easyocr")
    jobs = [
        (name, image, reference, engine, engine, "en", steps)
        for name, image in images.items()
        for steps in ([], STEPS)
        for engine in engines
    ]
    page, page_reference = read_image(DATA / "test.png"), load_reference(DATA / "test.txt")
    for label, engine in (("tesseract", "tesseract"), ("easyocr", "easyocr"), ("edu", edu_engine())):
        jobs.append(("test", page, page_reference, label, engine, "pl", []))
    rows = []
    for name, image, text, label, engine, lang, steps in jobs:
        print(f"engines: {name}, {label}, {'all steps' if steps else 'no steps'}", flush=True)
        report = Pipeline(steps, engine, lang).run(image, text)
        rows.append({
            "image": name,
            "steps": "all" if steps else "none",
            "engine": label,
            **measures(report.metrics),
            "ocr_s": report.ocr.elapsed_s,
        })
    return {"engines": rows}


def read_text(path):
    """Read a text file in UTF-8 or, when that fails, in the Windows encoding."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252")


def run_books(pages):
    """Compare engines on scanned book pages taken at equal intervals from the whole set."""
    scans = sorted(BOOK_IMAGES.glob("*.tiff"))
    if not scans:
        raise RuntimeError(f"no scans in {BOOK_IMAGES}")
    count = min(pages, len(scans))
    selected = [scans[i * len(scans) // count] for i in range(count)]
    engines = {"tesseract": "tesseract", "easyocr": "easyocr", "edu": edu_engine()}
    rows = []
    for number, path in enumerate(selected, 1):
        print(f"books: page {number} of {count}, {path.stem}", flush=True)
        image = read_image(path)
        reference = parse_reference(read_text(BOOK_TEXTS / f"{path.stem}.txt"))
        for steps in ([], STEPS):
            for label, engine in engines.items():
                report = Pipeline(steps, engine, "en").run(image, reference)
                rows.append({
                    "image": path.stem,
                    "steps": "all" if steps else "none",
                    "engine": label,
                    "words": len(reference.full_text().split()),
                    **measures(report.metrics),
                    "ocr_s": report.ocr.elapsed_s,
                })
    print_summary(rows)
    return {"books": rows}


def print_summary(rows):
    """Print the median of the main measures for every engine, without and with the steps."""
    print(f"{'engine':<10} {'steps':<6} {'cer':>7} {'recall':>7} {'seconds':>8}")
    for engine, steps in dict.fromkeys((row["engine"], row["steps"]) for row in rows):
        group = [row for row in rows if (row["engine"], row["steps"]) == (engine, steps)]
        cer, recall, seconds = (statistics.median(row[key] for row in group) for key in ("cer", "word_recall", "ocr_s"))
        print(f"{engine:<10} {steps:<6} {cer:>7.3f} {recall:>7.3f} {seconds:>8.1f}")


def run_llm():
    """Correct EasyOCR results with a local model and list the changed numbers."""
    images, reference = load_photos()
    pipeline = Pipeline([], "easyocr", "en", LLM)
    rows, numbers = [], []
    for name in LLM_PHOTOS:
        print(f"llm: {name}", flush=True)
        report = pipeline.run(images[name], reference)
        for stage, metrics, text in (
            ("before", report.metrics, report.ocr.text()),
            ("after", report.corrected_metrics, report.correction.text),
        ):
            rows.append({"image": name, "stage": stage, **measures(metrics), "text": text})
        for change in ("missing", "added"):
            numbers += [{"image": name, "change": change, "number": n} for n in report.changed_numbers[change]]
    return {"llm": rows, "llm_numbers": numbers}


def write_csv(path, rows):
    """Save rows as a CSV file with numbers rounded to four decimal places."""
    rows = [{key: round(v, 4) if isinstance(v, float) else v for key, v in row.items()} for row in rows]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


MODELS = ("tree", "knn", "logreg", "forest")
EDU_PAGES = 10
PARTS = ("edu", "steps", "engines", "books", "llm")


def main():
    """Run the selected parts and save their results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--pages", type=int, default=30, help="number of book pages")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    functions = {
        "edu": run_edu,
        "steps": run_steps,
        "engines": run_engines,
        "books": lambda: run_books(args.pages),
        "llm": run_llm,
    }

    for part in args.parts:
        try:
            tables = functions[part]()
        except (RuntimeError, ImportError) as error:
            print(f"SKIPPED {part}: {error}. Saved results were not changed.", flush=True)
            continue
        for name, rows in tables.items():
            if rows:
                write_csv(args.out / f"{name}.csv", rows)
        print(f"DONE {part}: saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()