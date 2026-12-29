# OCRedu: An OCR Engine Built Step by Step

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AleksanderKr/OCRedu/HEAD?urlpath=%2Fdoc%2Ftree%2FOCRedu_demo.ipynb)

OCRedu is a Python package that shows how optical character recognition (OCR) works. Its main part is `edu`, an OCR engine in which every stage can be inspected, changed and calculated by hand: threshold, segmentation, features and classification.

The engine runs in a pipeline with exchangeable preprocessing steps and is evaluated with the same measures as Tesseract and EasyOCR, which serve as a reference. The recognized text can also be corrected with a local language model.

## Table of Contents
* [Demo Notebook](#demo-notebook)
* [Repository Contents](#repository-contents)
* [The edu Engine](#the-edu-engine)
* [Installation](#installation)
* [Input Data](#input-data)
* [Command Line Usage](#command-line-usage)
* [Preprocessing Steps](#preprocessing-steps)
* [Engines and Correctors](#engines-and-correctors)
* [Measures](#measures)
* [Minimal Working Example (Python API)](#minimal-working-example-python-api)
* [Outputs](#outputs)
* [Benchmark](#benchmark)
* [Tests and Reproducibility](#tests-and-reproducibility)
* [Teaching Materials](#teaching-materials)
* [Limitations](#limitations)
* [Data Sources](#data-sources)
* [License](#license)
* [Citation](#citation)

## Demo Notebook

The notebook `OCRedu_demo.ipynb` accompanies the software article. It contains:

1. the example from the article, which can be calculated by hand,
2. the stages of the `edu` engine on a real page and a comparison of features, classifiers and augmentation,
3. the documents used in the measurements,
4. verification of the quality measures,
5. a comparison of `edu` with Tesseract and EasyOCR on a clean page and 30 book pages,
6. the effect of preprocessing steps on photos,
7. correction with a language model and the errors it makes.

[![Launch Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AleksanderKr/OCRedu/HEAD?urlpath=%2Fdoc%2Ftree%2FOCRedu_demo.ipynb)

*(Click the badge above to open the notebook in the browser and select Run, Run All Cells. Building the environment for the first time may take a few minutes.)*

The example, training of the `edu` engine, the verification of the measures, one photo and one book page are calculated when the notebook is run. The other results were measured on the computer of the authors and are read from the folder `output/`. EasyOCR and Ollama are not needed to run the notebook.

To run the notebook locally, complete the [installation](#installation) and execute one of these commands in the root folder of the repository:

* Open it in the browser:
  ```bash
  python -m jupyterlab OCRedu_demo.ipynb
  ```

* Run all cells in the terminal and save the result in `results/`:
  ```bash
  python -m nbconvert --to notebook --execute --output-dir results OCRedu_demo.ipynb
  ```

## Repository Contents

| Path | Contents |
|---|---|
| `OCRedu_demo.ipynb` | the notebook for the article |
| `ocredu/` | the package |
| `examples/paper_example.py` | the example from the article, printed in the terminal |
| `examples/train_edu.py` | training of the `edu` engine |
| `benchmarks/benchmark.py` | all measurements reported in the article |
| `benchmarks/demo.py` | tables and figures for the demo notebook |
| `output/` | saved results of the measurements |
| `tests/` | automatic tests |
| `data/` | images and reference texts |
| `notebooks/` | [teaching materials](#teaching-materials) |
| `binder/` | configuration of MyBinder |

## The edu Engine

| Stage | File in `ocredu/edu/` | What it does |
|---|---|---|
| 1. Segmentation | `segment.py` | finds lines, words and characters with ink profiles and connected regions |
| 2. Features | `features.py` | describes a character with numbers: `pixels`, `projections`, `zoning` or `hog` |
| 3. Training data | `data.py`, `augment.py` | draws characters with system fonts or cuts them out of images, and adds changed copies |
| 4. Classification | `classifier.py` | trains a scikit-learn model (`tree`, `knn`, `logreg`, `forest`) and uses it as an engine |

The threshold is selected with Otsu's method. Other methods can be used as a preprocessing step.

After [installation](#installation), train a model on the fonts of your computer and compare it with Tesseract:

```bash
python examples/train_edu.py
ocredu compare data/test.png --engines "tesseract,edu:model=models/edu.joblib" --ref data/test.txt
```

The same in Python, with other features and another classifier:

```python
from ocredu import Pipeline
from ocredu.edu import CharClassifier, augment_dataset, font_dataset
from ocredu.edu.classifier import EduEngine

glyphs, labels = augment_dataset(*font_dataset())
classifier = CharClassifier("knn", "zoning", use_size=True).fit(glyphs, labels)
report = Pipeline([], EduEngine(model=classifier)).run("data/test.png", "data/test.txt")

print(report.text())
print(report.metrics["cer"])
```

A feature method can also be a function that takes a character image and returns a vector. The result depends on the available fonts. Load only model files that you trust, because loading a file can run code stored in it.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AleksanderKr/OCRedu.git
   cd OCRedu
   ```

2. Ensure you have Python 3.10 or higher installed:
   ```bash
   python --version
   ```

3. Optionally, create and activate a virtual environment:
   ```bash
   python -m venv .venv
   ```
   * Windows: `.venv\Scripts\activate`
   * Linux and macOS: `source .venv/bin/activate`

4. Install the package with the parts used in the notebooks and tests:
   ```bash
   pip install -e ".[tesseract,viz,edu,notebook]"
   pip install pytest jiwer
   ```

5. Install the Tesseract program with English and Polish language data. English is included by default:
   * Windows: use the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and select Polish in the list of additional languages.
   * Ubuntu and Debian:
     ```bash
     sudo apt install tesseract-ocr tesseract-ocr-pol
     ```

6. Check which parts are available:
   ```bash
   ocredu info
   ```

If Tesseract is installed in an unusual folder, set the environment variable `OCREDU_TESSERACT` to the full path of the program.

### Optional Parts

| Name | Adds |
|---|---|
| `tesseract` | the Tesseract engine |
| `easyocr` | the EasyOCR engine |
| `edu` | the `edu` engine |
| `llm` | text correction with a local model in [Ollama](https://ollama.com) |
| `viz` | plots and tables in notebooks |
| `notebook` | JupyterLab |
| `all` | everything above |

## Input Data

### 1. Images
All formats supported by OpenCV can be used, for example PNG and JPEG. Transparent areas are treated as white.

### 2. Reference Texts
A reference is a UTF-8 text file with the correct text of the document. It is needed only for evaluation. By convention it has the same name as the image, for example `data/test.png` and `data/test.txt`.

A document with several columns or boxes can be divided into blocks. Each block starts with a header:

```text
[BLOCK 1: main text]
Text of the first block.

[BLOCK 2: side note]
Text of the second block.
```

A file without headers is treated as one block.

## Command Line Usage

### Running a Pipeline
Reads one image, prints the text and, when a reference is given, the measures.

* Basic use:
  ```bash
  ocredu run data/test.png
  ```

* With preprocessing, evaluation after every step and saved results:
  ```bash
  ocredu run data/test.png --steps "grayscale,denoise,binarize:method=sauvola,deskew" --ref data/test.txt --each-step --out results/run1
  ```

* With text correction by a language model:
  ```bash
  ocredu run data/test.png --ref data/test.txt --llm "ollama:model=llama3.1:8b"
  ```

### Comparing Engines
Runs several engines, or one engine with different settings, on the same image.

```bash
ocredu compare data/test.png --engines "tesseract,tesseract:psm=11" --ref data/test.txt
```

### Evaluating a Text File
Compares any text file with a reference, for example the output of another OCR program.

```bash
ocredu eval results/run1/text.txt data/test.txt
```

### Command Options

| Option | Command | Meaning |
|---|---|---|
| `--steps` | `run`, `compare` | preprocessing steps separated by commas |
| `--lang` | `run`, `compare` | language codes, for example `pl` or `pl+en` (default: `pl`) |
| `--ref` | `run`, `compare` | reference text file |
| `--out` | `run`, `compare` | folder for the results |
| `--engine` | `run` | OCR engine (default: `tesseract`) |
| `--llm` | `run` | language model used for correction |
| `--each-step` | `run` | run OCR and evaluation after every step |
| `--no-step-images` | `run` | do not save the image after every step |
| `--engines` | `compare` | engines separated by commas (default: `tesseract`) |

Steps, engines and correctors are written as a name followed by parameters: `name:parameter=value:parameter=value`. Quotation marks protect characters that have a special meaning in some terminals.

## Preprocessing Steps

| Step | Parameters | Purpose |
|---|---|---|
| `grayscale` | none | convert to grayscale |
| `resize` | `scale` or `char_height` | resize by a factor or to a given character height in pixels |
| `denoise` | `method` (`median`, `gaussian`), `ksize` | remove noise |
| `invert` | `auto` | change light text on a dark background to dark text on a light one |
| `binarize` | `method` (`otsu`, `fixed`, `adaptive`, `sauvola`) and its parameters | separate text from background |
| `deskew` | `max_angle` | rotate the page so that text lines are horizontal |
| `perspective` | `min_area`, `min_solidity` | find a page photographed at an angle and flatten it, or leave the image unchanged when no page is found |

The command `ocredu info` lists all parameters with their default values. The order of steps matters. Use `perspective` before `grayscale`, because color helps to find the page. On images with a shadow, use `binarize` with a local method (`adaptive` or `sauvola`) before `deskew`. Steps that improve difficult photos can give worse results on clean scans, so their effect should be measured with `--each-step`.

## Engines and Correctors

| Name | Type | Description |
|---|---|---|
| `tesseract` | engine | Tesseract, with the page layout mode set by `psm` |
| `easyocr` | engine | EasyOCR, with automatic use of a CUDA graphics card |
| `edu` | engine | the engine from the teaching module, needs a [trained model](#the-edu-engine) |
| `ollama` | corrector | any model installed in Ollama (default: `llama3.1:8b`) |

Before using the corrector, start Ollama and download a model:

```bash
ollama pull llama3.1:8b
```

A language model can also introduce errors that look like correct text. For this reason the corrected text is evaluated separately, and changed numbers are listed.

## Measures

| Measure | Meaning |
|---|---|
| `cer` | character error rate: the number of character edits divided by the length of the reference |
| `wer` | word error rate: the same measure counted in words |
| `word_recall` | share of reference words found in the result, regardless of order and punctuation |
| `block_recall` | `word_recall` for every block of the reference |
| `number_recall` | share of reference numbers found in the result |
| `number_precision` | share of numbers in the result that are present in the reference |
| `confusions` | the most frequent character errors |

Lower values of `cer` and `wer` are better. For the other measures, except `confusions`, higher values are better.

## Minimal Working Example (Python API)

Execute this script from the root folder of the repository:

```python
import cv2

from ocredu import Pipeline

def brighten(image):
    """A custom step is a function that takes and returns an image."""
    return cv2.convertScaleAbs(image, alpha=1.1)

pipeline = Pipeline(
    steps=["grayscale", brighten, "binarize:method=sauvola"],
    engine="tesseract",
    lang="pl",
)
report = pipeline.run("data/test.png", reference="data/test.txt", measure_each_step=True)

print(report.text())
for row in report.rows():
    print(row["step"], row["cer"])
```

New engines and correctors are added as subclasses of `Engine` and `Corrector`.

## Outputs

The option `--out` of the `run` command creates the following files:
* `run.json`: parameters, versions, times and measures.
* `text.txt`: recognized text.
* `words.json`: words with position and confidence.
* `corrected.txt`: text after correction (only with `--llm`).
* `overlay.png`: the image with word boxes, green for high and red for low confidence.
* `steps/`: the image after every step.

The `compare` command creates one folder for every engine, without images of the steps.

## Benchmark

The script `benchmarks/benchmark.py` repeats all measurements and saves them as CSV files in `output/`:

```bash
python benchmarks/benchmark.py
```

| Part | What is measured | Requires |
|---|---|---|
| `edu` | features, classifiers and augmentation in the `edu` engine | downloaded scans |
| `steps` | Tesseract after every preprocessing step on four photos | Tesseract |
| `engines` | engines on the photos and on a clean page | Tesseract, EasyOCR |
| `books` | engines on 30 scanned book pages | Tesseract, EasyOCR, downloaded scans |
| `llm` | changes made by a language model | EasyOCR, Ollama with `llama3.1:8b` |

Install all parts with `pip install -e ".[all]"`. Selected parts can be run with `--parts`, for example:

```bash
python benchmarks/benchmark.py --parts steps books
```

A part that cannot be run is skipped, and its saved results are not changed. The `edu` model is trained when the file `models/edu.joblib` does not exist.

The scans for the parts `edu` and `books` are not stored in the repository. Download `ground_truth.tar.lzma` and `old_books_01_col.tar.lzma` from the [Noisy OCR Dataset](https://zenodo.org/record/5068735) to `data/old_books/` and unpack each file to a folder with the same name:

```python
import tarfile
from pathlib import Path

folder = Path("data/old_books")
for name in ("ground_truth", "old_books_01_col"):
    with tarfile.open(folder / f"{name}.tar.lzma") as archive:
        archive.extractall(folder / name, filter="data")
```

## Tests and Reproducibility

* Run the automatic tests:
  ```bash
  python -m pytest tests -v
  ```
  CER and WER are compared with values calculated by hand, with a textbook algorithm and with the library jiwer.

* Print all intermediate values of the example from the article and compare them with the hand calculation:
  ```bash
  python examples/paper_example.py
  ```

* The file `run.json` stores the parameters and the versions of the main libraries.
* Random operations in the `edu` engine use a fixed seed that can be changed.
* The corrector uses temperature 0 and a fixed seed by default. The prompt and the full answer of the model are saved in `run.json`.
* Results can differ slightly between versions of Tesseract. Results of the `edu` engine depend on the fonts installed on the computer.

## Teaching Materials

This part of the repository is intended for classes and is not needed to repeat the results of the article.

### Notebooks

| Notebook | For whom | Binder |
|---|---|---|
| `notebooks/build_your_own_ocr.ipynb` | students | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AleksanderKr/OCRedu/HEAD?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbuild_your_own_ocr.ipynb) |
| `notebooks/build_your_own_ocr_solutions.ipynb` | teachers, with solutions of the exercises | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AleksanderKr/OCRedu/HEAD?urlpath=%2Fdoc%2Ftree%2Fnotebooks%2Fbuild_your_own_ocr_solutions.ipynb) |

The notebook guides students through all stages of OCR and takes about two hours. Every method starts with an example that can be solved on paper and is then applied to a real image. The solutions are public, so the exercises are meant for learning and not for grading.

To open the notebooks locally:

```bash
python -m jupyterlab notebooks/build_your_own_ocr.ipynb
python -m jupyterlab notebooks/build_your_own_ocr_solutions.ipynb
```

## Limitations

* The `edu` engine reads only printed text in one column. It is meant for learning, not for practical use.
* EasyOCR reports one confidence value for a whole text fragment. All words in the fragment receive this value.
* The list of changed numbers shows what to check. A changed number can also be a corrected OCR error.

## Data Sources

* `data/test.png` contains a fragment of *Pan Tadeusz* by Adam Mickiewicz, a work in the public domain. Source of the edition: [Wolne Lektury](https://wolnelektury.pl/katalog/lektura/pan-tadeusz/).
* `data/rye_bread.pdf`, its text and four photos were prepared by the authors. The Polish recipe `data/chleb_zytni.pdf` was prepared in the same way.
* `data/old_book_a006.png` and its text come from the [Noisy OCR Dataset](https://zenodo.org/record/5068735) (CC BY 4.0), which is based on the [Old Books Dataset](https://github.com/PedroBarcha/old-books-dataset) by Pedro Barcha. The image was converted from TIFF to PNG. The same dataset is the source of all book pages used in the benchmark.

## License

The package is distributed under the MIT license.

## Citation

An article describing the software is in preparation: ARTICLE_DOI_PLACEHOLDER.
