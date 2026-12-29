"""Tables and figures for the notebook OCRedu_demo.ipynb."""

import difflib
import html
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
ENGINE_COLORS = {"tesseract": "#257de0", "easyocr": "#f47230", "edu": "#00b894"}
ENGINE_NAMES = {"tesseract": "Tesseract", "easyocr": "EasyOCR", "edu": "edu"}
STATES = {"good": "#006c10", "warning": "#8a5a00", "bad": "#b3261e", "saved": "#1757ac"}
NAMES = {
    "image": "Image",
    "engine": "Engine",
    "steps": "Steps",
    "stage": "Correction",
    "cer": "CER",
    "wer": "WER",
    "word_recall": "Word recall",
    "number_recall": "Number recall",
    "number_precision": "Number precision",
    "ocr_s": "Time (s)",
}

plt.rcParams.update({"figure.facecolor": "white", "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold"})


def banner(text, state="good"):
    """Show a result as a large colored line."""
    style = f"background:{STATES[state]};color:white;padding:12px 16px;border-radius:6px;font-size:17px"
    return HTML(f'<div style="{style}"><b>{html.escape(text)}</b></div>')


def table(frame, digits=3):
    """Show a data frame as a table with large text and without row numbers."""
    formats = {name: f"{{:.{digits}f}}" for name in frame.select_dtypes("float")}
    if "Time (s)" in formats:
        formats["Time (s)"] = "{:.1f}"
    style = [{"selector": "th, td", "props": "font-size:15px;padding:6px 14px;text-align:left"}]
    display(frame.style.format(formats).hide(axis="index").set_table_styles(style))


def load(name):
    """Read a table with saved results."""
    return pd.read_csv(OUTPUT / f"{name}.csv", keep_default_na=False)


def saved(name):
    """Tell that the next results come from a file in the repository."""
    display(banner(f"SAVED RESULTS of the authors, read from output/{name}.csv", "saved"))


def compare_live(rows, columns):
    """Show results measured now next to the saved ones."""
    display(banner("MEASURED NOW in this notebook, next to the saved results"))
    table(pd.DataFrame(rows, columns=columns))


def live_photo(name="rotated"):
    """Read one photo with Tesseract after every step and compare CER and word recall with the saved values."""
    from benchmark import STEPS
    from ocredu import Pipeline

    path = ROOT / "data" / f"rye_bread_{name}.jpg"
    report = Pipeline(STEPS, "tesseract", "en").run(path, ROOT / "data" / "rye_bread.txt", measure_each_step=True)
    earlier = load("steps")
    earlier = earlier[earlier["image"] == name].set_index("step")
    rows = [
        (
            step.name,
            step.metrics["cer"], earlier.loc[step.name, "cer"],
            step.metrics["word_recall"], earlier.loc[step.name, "word_recall"],
        )
        for step in report.steps
    ]
    compare_live(rows, ["Step", "CER, now", "CER, saved", "Word recall, now", "Word recall, saved"])


def live_page(name="a006"):
    """Read one book page with Tesseract and compare the measures with the saved values."""
    from ocredu import Pipeline

    path = ROOT / "data" / f"old_book_{name}.png"
    report = Pipeline([], "tesseract", "en").run(path, path.with_suffix(".txt"))
    earlier = load("books")
    earlier = earlier[(earlier["image"] == name) & (earlier["steps"] == "none")].set_index("engine").loc["tesseract"]
    rows = [(NAMES[key], report.metrics[key], earlier[key]) for key in ("cer", "wer", "word_recall")]
    compare_live(rows, ["Measure", "Now", "Saved"])


def environment():
    """Show the versions of the main tools."""
    rows = [("Python", platform.python_version()), ("System", platform.platform()), ("Processor", platform.processor())]
    try:
        from ocredu.engines.tesseract import TesseractEngine

        rows.append(("Tesseract", TesseractEngine(lang="en").version()))
    except (RuntimeError, ImportError):
        rows.append(("Tesseract", "not installed"))
    for package in ("opencv-python-headless", "scikit-learn", "easyocr", "ollama"):
        try:
            rows.append((package, version(package)))
        except PackageNotFoundError:
            rows.append((package, "not installed"))
    table(pd.DataFrame(rows, columns=["Tool", "Version"]))


def draw_pixels(ax, picture, title):
    """Draw a small image with the value of every pixel."""
    ax.imshow(picture, cmap="gray", vmin=0, vmax=255)
    for (y, x), value in np.ndenumerate(picture):
        ax.text(x, y, value, ha="center", va="center", fontsize=9, color="white" if value < 128 else "black")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def example_images(example, images):
    """Show the input image and both binary images."""
    _, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    draw_pixels(axes[0], example.IMAGE, "Input")
    draw_pixels(axes[1], images["fixed"], "Fixed threshold 127")
    draw_pixels(axes[2], images["Otsu"], "Otsu threshold 130")
    plt.tight_layout()
    plt.show()


def example_threshold(example):
    """Show the variance between groups for both possible thresholds."""
    columns = ["Ink up to", "Ink pixels", "Paper pixels", "Mean of ink", "Mean of paper", "Variance"]
    table(pd.DataFrame([(t, *example.group_variance(t)) for t in (80, 130)], columns=columns), digits=2)


def example_columns(results):
    """Show the number of ink pixels in every column."""
    rows = [[name, *values["ink in columns"]] for name, values in results.items()]
    table(pd.DataFrame(rows, columns=["Threshold", *(f"col {i}" for i in range(9))]))


def example_digits(results):
    """Show features, distances and the nearest template of every digit."""
    rows = []
    for name, values in results.items():
        for number, (counts, distances) in enumerate(zip(values["quarters"], values["distances"]), 1):
            rows.append({
                "Threshold": name,
                "Digit": number,
                "Ink in quarters": ", ".join(map(str, counts)),
                **{f"Distance to {label}": value for label, value in distances.items()},
                "Result": min(distances, key=distances.get),
            })
    table(pd.DataFrame(rows))


def example_result(example, results):
    """Show the final texts and compare all values with the hand calculation."""
    rows = [
        {"Threshold": name, "Text": v["text"], "CER": v["cer"], "Number recall": v["number_recall"]}
        for name, v in results.items()
    ]
    table(pd.DataFrame(rows), digits=1)
    if results == example.BY_HAND:
        display(banner("SUCCESS: all values equal the hand calculation from the article"))
    else:
        display(banner("ERROR: some values differ from the hand calculation", "bad"))


def documents():
    """Show the photos, the clean page and, when it was downloaded, one book page."""
    files = {name: ROOT / "data" / f"rye_bread_{name}.jpg" for name in ("flat", "angle", "rotated", "shadow")}
    files["test"] = ROOT / "data" / "test.png"
    files["book page"] = ROOT / "data" / "old_book_a006.png"
    pictures = {name: cv2.imread(str(path)) for name, path in files.items() if path.is_file()}
    _, axes = plt.subplots(1, len(pictures), figsize=(3.3 * len(pictures), 4.6), squeeze=False)
    for ax, (name, picture) in zip(axes[0], pictures.items()):
        scale = min(1, 700 / max(picture.shape[:2]))
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


def verify_measures():
    """Compare CER and WER with a textbook algorithm and with jiwer."""
    import jiwer
    import test_metrics as check

    from ocredu.metrics import cer, wer

    rows = []
    for name, text in check.RESULTS.items():
        words, expected = text.split(), check.TEXT.split()
        rows.append({
            "Change in the recipe": name.replace("_", " "),
            "CER, OCRedu": cer(text, check.TEXT),
            "CER, textbook": check.edit_distance(text, check.TEXT) / len(check.TEXT),
            "CER, jiwer": jiwer.cer(check.TEXT, text),
            "WER, OCRedu": wer(text, check.TEXT),
            "WER, textbook": check.edit_distance(words, expected) / len(expected),
            "WER, jiwer": jiwer.wer(check.TEXT, text),
        })
    frame = pd.DataFrame(rows)
    table(frame)
    same = all(
        np.allclose(frame[f"{name}, OCRedu"], frame[f"{name}, {other}"])
        for name in ("CER", "WER")
        for other in ("textbook", "jiwer")
    )
    if same:
        display(banner("SUCCESS: OCRedu, the textbook algorithm and jiwer give the same values"))
    else:
        display(banner("ERROR: the values differ", "bad"))


def edu_stages():
    """Show the lines, words and characters found on the clean page and the normalized characters of its first line."""
    from ocredu.edu.features import glyphs_from_segments
    from ocredu.edu.segment import draw_segments, segment
    from ocredu.images import read_image

    image = read_image(ROOT / "data" / "test.png")
    lines = segment(image)
    figure, axes = plt.subplots(2, 1, figsize=(13, 6), height_ratios=[4, 1])
    axes[0].imshow(cv2.cvtColor(draw_segments(image, lines), cv2.COLOR_BGR2RGB))
    axes[0].set_title("Segmentation: lines (blue), words (green), characters (red)", loc="left")
    glyphs = [np.pad(glyph.image, 2, constant_values=128) for glyph in glyphs_from_segments(image, lines[:1])[:20]]
    axes[1].imshow(np.hstack(glyphs), cmap="gray")
    axes[1].set_title("Normalized characters, 28 by 28 pixels", loc="left")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


def live_edu():
    """Train the teaching engine on the fonts of this computer and read the clean page."""
    from ocredu import Pipeline
    from ocredu.edu.augment import augment_dataset
    from ocredu.edu.classifier import CharClassifier, EduEngine
    from ocredu.edu.data import find_fonts, font_dataset
    from ocredu.metrics import load_reference

    fonts = find_fonts()
    glyphs, labels = augment_dataset(*font_dataset(fonts=fonts))
    classifier = CharClassifier("forest", "hog", use_size=True).fit(glyphs, labels)
    reference = load_reference(ROOT / "data" / "test.txt")
    report = Pipeline([], EduEngine(model=classifier)).run(ROOT / "data" / "test.png", reference)
    earlier = load("engines")
    earlier = earlier[(earlier["image"] == "test") & (earlier["engine"] == "edu")].iloc[0]
    compare_live(
        [(NAMES[key], report.metrics[key], earlier[key]) for key in ("cer", "wer", "word_recall")],
        ["Measure", "Now", "Saved"],
    )
    printed = [line for line in reference.full_text().splitlines() if line.strip()]
    read = [line for line in report.text().splitlines() if line.strip()]
    if len(printed) == len(read):
        table(pd.DataFrame({"Printed on the page": printed, "Read by edu": read}))
    print(f"Trained on {len(labels)} characters from {len(fonts)} fonts: {', '.join(font.stem for font in fonts)}")


def edu_figure():
    """Show the median CER on book pages for every classifier and feature method, without and with augmentation."""
    frame = load("edu")
    books = frame[frame["image"] != "test"]
    order = dict(index=list(dict.fromkeys(books["model"])), columns=list(dict.fromkeys(books["features"])))
    names = {"tree": "decision tree", "knn": "nearest neighbors", "logreg": "logistic regression", "forest": "random forest"}
    _, axes = plt.subplots(1, 2, figsize=(15, 4.4))
    for ax, augmentation, title in zip(axes, ("no", "yes"), ("Without augmentation", "With augmentation")):
        medians = books[books["augmentation"] == augmentation].groupby(["model", "features"])["cer"].median().unstack()
        heatmap(ax, medians.reindex(**order).rename(index=names), title, low_is_good=True)
    plt.suptitle(f"Median CER on {books['image'].nunique()} book pages (0 is best, darker is better)", fontweight="bold")
    plt.tight_layout()
    plt.show()


def heatmap(ax, frame, title, low_is_good=False):
    """Draw a table with values and with darker cells for better results."""
    values = frame.to_numpy(dtype=float)
    quality = np.clip(1 - values if low_is_good else values, 0, 1)
    ax.imshow(quality, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for (y, x), value in np.ndenumerate(values):
        color = "white" if quality[y, x] > 0.55 else "black"
        ax.text(x, y, f"{value:.3f}", ha="center", va="center", fontsize=13, fontweight="bold", color=color)
    ax.set_xticks(range(frame.shape[1]), frame.columns)
    ax.set_yticks(range(frame.shape[0]), frame.index)
    ax.set_xticks(np.arange(0.5, frame.shape[1] - 1), minor=True)
    ax.set_yticks(np.arange(0.5, frame.shape[0] - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left")


def two_heatmaps(frame, index, columns):
    """Draw CER and word recall as two heatmaps, one under the other."""
    _, axes = plt.subplots(2, 1, figsize=(12, 7.6))
    order = dict(index=list(dict.fromkeys(frame[index])), columns=list(dict.fromkeys(frame[columns])))
    for ax, measure_name, title, low in (
        (axes[0], "cer", "Character error rate (0 is best, darker is better)", True),
        (axes[1], "word_recall", "Word recall (1 is best, darker is better)", False),
    ):
        heatmap(ax, frame.pivot(index=index, columns=columns, values=measure_name).reindex(**order), title, low)
    plt.tight_layout(h_pad=2)
    plt.show()


def steps_figure():
    """Show how CER and word recall change after every preprocessing step."""
    two_heatmaps(load("steps"), "image", "step")


def photos_figure():
    """Compare Tesseract and EasyOCR on the photos, without and with preprocessing."""
    frame = load("engines")
    frame = frame[frame["image"] != "test"].copy()
    steps = frame["steps"].map({"none": "no steps", "all": "all steps"})
    frame["variant"] = frame["engine"].map(ENGINE_NAMES) + "\n" + steps
    frame = frame.sort_values(["engine", "steps"], ascending=False, kind="stable")
    frame["image"] = pd.Categorical(frame["image"], ["flat", "angle", "rotated", "shadow"])
    two_heatmaps(frame.sort_values("image", kind="stable"), "image", "variant")


def clean_page_table():
    """Compare all three engines on the clean page."""
    frame = load("engines")
    frame = frame[frame["image"] == "test"].replace({"engine": ENGINE_NAMES})
    table(frame[["engine", "cer", "wer", "word_recall", "ocr_s"]].rename(columns=NAMES))


def books_table():
    """Show medians over all book pages."""
    frame = load("books")
    pages, words = frame["image"].nunique(), frame.drop_duplicates("image")["words"].sum()
    display(banner(f"{pages} pages, {words:,} words, {len(frame)} recognition runs"))
    groups = frame.groupby(["engine", "steps"], sort=False)
    quartiles = groups["cer"].quantile([0.25, 0.5, 0.75]).unstack()
    quartiles.columns = ["CER, lower quartile", "CER, median", "CER, upper quartile"]
    medians = quartiles.join(groups[["word_recall", "ocr_s"]].median()).reset_index().replace({"engine": ENGINE_NAMES})
    table(medians.rename(columns={**NAMES, "word_recall": "Word recall, median", "ocr_s": "Time (s)"}))


def books_figure():
    """Show CER of every page as a dot and the median of every variant as a line."""
    frame = load("books")
    groups = list(dict.fromkeys(zip(frame["engine"], frame["steps"])))
    groups.sort(key=lambda group: list(ENGINE_COLORS).index(group[0]))
    _, ax = plt.subplots(figsize=(12, 5.5))
    jitter = np.random.default_rng(0)
    for row, (engine, steps) in enumerate(groups):
        values = frame.loc[(frame["engine"] == engine) & (frame["steps"] == steps), "cer"]
        median = values.median()
        heights = row + jitter.uniform(-0.2, 0.2, len(values))
        ax.scatter(values, heights, s=60, color=ENGINE_COLORS[engine], alpha=0.7, edgecolor="white")
        ax.plot([median, median], [row - 0.36, row + 0.36], color="black", linewidth=3)
        ax.text(1.02, row, f"median {median:.3f}", transform=ax.get_yaxis_transform(), va="center", fontweight="bold")
    ax.set_yticks(range(len(groups)), [f"{ENGINE_NAMES[e]}, {'all' if s == 'all' else 'no'} steps" for e, s in groups])
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(left=0)
    ticks = [0, 0.01, 0.03, 0.1, 0.3, 1]
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Character error rate (scale is linear up to 0.01, then logarithmic)")
    ax.set_title("Every dot is one book page, the black line is the median", loc="left")
    ax.grid(axis="x", color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    plt.tight_layout()
    plt.show()


def llm_table():
    """Show the measures before and after correction."""
    frame = load("llm")
    table(frame[["image", "stage", "cer", "word_recall", "number_recall", "number_precision"]].rename(columns=NAMES))


def nearest(line, lines):
    """Return the most similar line, or an empty text."""
    return next(iter(difflib.get_close_matches(line, lines, n=1, cutoff=0.4)), "")


def llm_changes(image="angle"):
    """Show the lines in which the language model changed a number."""
    from ocredu.metrics import extract_numbers, load_reference

    frame = load("llm")
    texts = frame[frame["image"] == image].set_index("stage")["text"]
    reference = load_reference(ROOT / "data" / "rye_bread.txt").full_text().splitlines()
    after = texts["after"].splitlines()
    rows = []
    for line in texts["before"].splitlines():
        corrected = nearest(line, after)
        if line.strip() and extract_numbers(line) != extract_numbers(corrected):
            correct = nearest(line, reference)
            right = extract_numbers(corrected) == extract_numbers(correct)
            rows.append((correct, line, corrected, "right" if right else "WRONG"))
    changes = pd.DataFrame(rows, columns=["Printed on the page", "Read by EasyOCR", "After the language model", "Numbers"])

    def paint(value):
        """Color the verdict."""
        return f"background:{STATES['bad' if value == 'WRONG' else 'good']};color:white;font-weight:bold"

    style = [{"selector": "th, td", "props": "font-size:15px;padding:8px 14px;text-align:left"}]
    display(changes.style.map(paint, subset=["Numbers"]).hide(axis="index").set_table_styles(style))
    wrong = sum(row[3] == "WRONG" for row in rows)
    cer = frame[frame["image"] == image].set_index("stage")["cer"]
    verb = "decreased" if cer["after"] < cer["before"] else "increased"
    display(banner(
        f"FINDING: CER {verb} from {cer['before']:.3f} to {cer['after']:.3f}, but in {wrong} of {len(rows)} lines "
        "with changed numbers the new number is wrong", "warning" if wrong else "good",
    ))
