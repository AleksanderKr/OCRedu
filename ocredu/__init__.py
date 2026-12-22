"""OCRedu: a measurable OCR pipeline for teaching and experiments."""

from ocredu import edu
from ocredu.engines import ENGINES, Engine
from ocredu.images import read_image, write_image
from ocredu.llm import CORRECTORS, Corrector
from ocredu.metrics import Normalization, cer, evaluate, load_reference, parse_reference, wer
from ocredu.pipeline import Pipeline, RunReport
from ocredu.preprocess import STEPS, Step
from ocredu.types import OcrResult, Reference, StepOutput, Word

__version__ = "0.1.0"

__all__ = [
    "CORRECTORS",
    "ENGINES",
    "STEPS",
    "Corrector",
    "Engine",
    "Normalization",
    "OcrResult",
    "Pipeline",
    "Reference",
    "RunReport",
    "Step",
    "StepOutput",
    "Word",
    "cer",
    "edu",
    "evaluate",
    "load_reference",
    "parse_reference",
    "read_image",
    "wer",
    "write_image",
]
