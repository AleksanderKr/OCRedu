"""The command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

from ocredu.engines import ENGINES
from ocredu.images import read_image
from ocredu.llm import CORRECTORS
from ocredu.metrics import evaluate
from ocredu.pipeline import TABLE_COLUMNS, Pipeline, safe_name
from ocredu.preprocess import STEPS


def split_list(text: str) -> list[str]:
    """Split a comma separated list and skip empty items."""
    return [item.strip() for item in text.split(",") if item.strip()]


def format_table(rows: list[dict]) -> str:
    """Format rows as a text table."""

    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:.4f}"
        return "" if value is None else str(value)

    columns = list(rows[0])
    table = [columns] + [[cell(row[column]) for column in columns] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    table.insert(1, ["-" * width for width in widths])
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(line, widths)) for line in table)


def print_confusions(title: str, metrics: dict) -> None:
    """Print the most frequent character errors, if there are any."""
    if metrics["confusions"]:
        print(f"\n{title}")
        for expected, found, count in metrics["confusions"]:
            print(f"  {expected!r} -> {found!r}: {count}")


def cmd_run(args: argparse.Namespace) -> None:
    """Run a pipeline on one image and print the results."""
    pipeline = Pipeline(split_list(args.steps), args.engine, args.lang, args.llm)
    report = pipeline.run(args.image, args.ref, measure_each_step=args.each_step)
    print(report.ocr.text())
    if report.correction:
        print(f"\ncorrected by {report.correction.model}:\n{report.correction.text}")
        numbers = report.changed_numbers
        if not numbers["ok"]:
            print(f"\nnumbers changed by the corrector: missing {numbers['missing']}, added {numbers['added']}")
    if report.metrics:
        print(f"\n{format_table(report.rows())}")
        print_confusions("confusions (reference -> result):", report.metrics)
        if report.corrected_metrics:
            print_confusions("confusions after correction:", report.corrected_metrics)
    if args.out:
        print(f"\nsaved to {report.save(args.out, step_images=not args.no_step_images)}")


def cmd_compare(args: argparse.Namespace) -> None:
    """Run several engines on the same image and print a table."""
    image = read_image(args.image)
    rows = []
    for spec in split_list(args.engines):
        report = Pipeline(split_list(args.steps), spec, args.lang).run(image, args.ref)
        row = {
            "engine": spec,
            "seconds": report.ocr.elapsed_s,
            "words": len(report.ocr.words),
            "mean_confidence": report.ocr.mean_confidence(),
        }
        if report.metrics:
            row.update({key: report.metrics[key] for key in TABLE_COLUMNS})
        rows.append(row)
        if args.out:
            report.save(Path(args.out) / safe_name(spec), step_images=False)
    if rows:
        print(format_table(rows))


def cmd_eval(args: argparse.Namespace) -> None:
    """Compare a text file with a reference."""
    hyp = Path(args.hyp).read_text(encoding="utf-8-sig")
    print(json.dumps(evaluate(hyp, args.ref), ensure_ascii=False, indent=2))


def cmd_info(args: argparse.Namespace) -> None:
    """List engines, correctors and steps."""
    for title, registry in [("engines", ENGINES), ("correctors", CORRECTORS)]:
        print(f"{title}:")
        for name, cls in registry.classes.items():
            print(f"  {name}: {'available' if cls.available() else 'not available'}")
    print("steps:")
    for name, cls in STEPS.classes.items():
        params = ", ".join(f"{f.name}={f.default}" for f in fields(cls))
        print(f"  {name}: {params}" if params else f"  {name}")


def build_parser() -> argparse.ArgumentParser:
    """Define commands and their options."""
    parser = argparse.ArgumentParser(prog="ocredu", description="Measurable OCR pipeline for teaching and experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("image")
    common.add_argument("--steps", default="", help="e.g. grayscale,deskew:max_angle=30,binarize:method=sauvola")
    common.add_argument("--lang", default="pl")
    common.add_argument("--ref", help="reference text file")
    common.add_argument("--out", help="output directory")

    run = commands.add_parser("run", parents=[common], help="run a pipeline on one image")
    run.add_argument("--engine", default="tesseract", help="e.g. tesseract:psm=6")
    run.add_argument("--llm", help="e.g. ollama:model=llama3.1:8b")
    run.add_argument("--each-step", action="store_true", help="run OCR and metrics after every step")
    run.add_argument("--no-step-images", action="store_true")
    run.set_defaults(func=cmd_run)

    compare = commands.add_parser("compare", parents=[common], help="compare engines on one image")
    compare.add_argument("--engines", default="tesseract", help="e.g. tesseract,easyocr")
    compare.set_defaults(func=cmd_compare)

    ev = commands.add_parser("eval", help="compare a text file with a reference")
    ev.add_argument("hyp")
    ev.add_argument("ref")
    ev.set_defaults(func=cmd_eval)

    info = commands.add_parser("info", help="list engines, correctors and preprocessing steps")
    info.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command given on the command line."""
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
