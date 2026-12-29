"""Build a printable A4 page from a reference text, line by line, so print and text match."""

import argparse
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HEADER = re.compile(r"^\[(?:BLOCK|BLOK)\s+(\d+)", re.IGNORECASE)
FONTS = {
    "Serif": "DejaVuSerif.ttf",
    "SerifBold": "DejaVuSerif-Bold.ttf",
    "Sans": "DejaVuSans.ttf",
    "SansBold": "DejaVuSans-Bold.ttf",
}


def read_blocks(path):
    """Return the lines of each numbered block without trailing empty lines."""
    blocks = {}
    current = None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        header = HEADER.match(line)
        if header:
            current = blocks.setdefault(int(header.group(1)), [])
        elif current is not None:
            current.append(line)
    for lines in blocks.values():
        while lines and not lines[-1].strip():
            lines.pop()
    return blocks


def draw_lines(page, lines, x, y, font, size, leading, title=None):
    """Draw lines downwards, with upper case lines in bold and the title larger."""
    for line in lines:
        if line.strip():
            page.setFont(font + "Bold" if line.isupper() else font, size + 3 * (line == title))
            page.drawString(x, y, line)
        y -= leading


def draw_box(page, lines, x, top, width):
    """Draw lines in a rounded frame and return the position of its lower edge."""
    leading = 6.2 * mm
    height = leading * len(lines) + 6 * mm
    page.roundRect(x, top - height, width, height, 3 * mm)
    draw_lines(page, lines, x + 4 * mm, top - 7 * mm, "Sans", 10, leading)
    return top - height


def main():
    """Read the command line and save the page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--fonts", default="/usr/share/fonts/truetype/dejavu")
    args = parser.parse_args()

    for name, file in FONTS.items():
        pdfmetrics.registerFont(TTFont(name, str(Path(args.fonts) / file)))
    blocks = read_blocks(args.source)
    page = canvas.Canvas(args.output, pagesize=A4)
    height = A4[1]
    draw_lines(page, blocks[1], 15 * mm, height - 30 * mm, "Serif", 11, 7 * mm, blocks[1][0])
    bottom = draw_box(page, blocks[2], 139 * mm, height - 60 * mm, 60 * mm)
    draw_box(page, blocks[3], 139 * mm, bottom - 12 * mm, 60 * mm)
    page.save()


if __name__ == "__main__":
    main()
