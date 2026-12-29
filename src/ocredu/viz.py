"""Drawing results on images and showing images in notebooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ocredu.types import OcrResult

if TYPE_CHECKING:
    from ocredu.pipeline import RunReport


def draw_words(image: np.ndarray, result: OcrResult, thickness: int = 2) -> np.ndarray:
    """Draw word boxes: green for high confidence, red for low, gray when unknown."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for w in result.words:
        x, y, width, height = w.bbox
        color = (160, 160, 160) if w.conf is None else (0, int(255 * w.conf), int(255 * (1 - w.conf)))
        cv2.rectangle(canvas, (x, y), (x + width, y + height), color, thickness)
    return canvas


def show_images(images: list[np.ndarray], titles: list[str] | None = None, columns: int = 3, size: float = 4.0) -> None:
    """Show grayscale or BGR images in a grid."""
    import matplotlib.pyplot as plt

    titles = titles or [""] * len(images)
    rows = -(-len(images) // columns)
    ratio = max(image.shape[0] / image.shape[1] for image in images)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * size, rows * (size * ratio + 0.4)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, title in zip(axes.flat, images, titles):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
    fig.tight_layout()


def show(image: np.ndarray, title: str = "", size: float = 8.0) -> None:
    """Show one image."""
    show_images([image], [title], columns=1, size=size)


def show_steps(report: RunReport, columns: int = 2, size: float = 6.0, boxes: bool = False) -> None:
    """Show the image after every step, with CER in the title when it was measured."""
    images = [draw_words(s.image, s.ocr) if boxes and s.ocr else s.image for s in report.steps]
    titles = [f"{s.name}  CER {s.metrics['cer']:.2f}" if s.metrics else s.name for s in report.steps]
    show_images(images, titles, columns, size)


def show_numbers(tables: list[np.ndarray], titles: list[str], size: float = 2.5) -> None:
    """Show small tables of numbers as colored grids, darker for higher values."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tables), figsize=(len(tables) * size, size), squeeze=False)
    for ax, table, title in zip(axes.flat, tables, titles):
        table = np.atleast_2d(table)
        ax.imshow(table, cmap="Blues", vmin=0, vmax=max(1, table.max() * 1.6))
        for (row, column), value in np.ndenumerate(table):
            ax.text(column, row, f"{value:g}", ha="center", va="center")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
