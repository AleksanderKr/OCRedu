"""OCR engines."""

from ocredu.engines.base import ENGINES, Engine
from ocredu.engines.easyocr import EasyOcrEngine
from ocredu.engines.layout import assign_layout
from ocredu.engines.tesseract import TesseractEngine

__all__ = ["ENGINES", "EasyOcrEngine", "Engine", "TesseractEngine", "assign_layout"]
