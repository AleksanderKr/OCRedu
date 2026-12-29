"""Checks of the quality measures: by hand, with a textbook algorithm and with jiwer."""

from pathlib import Path

import jiwer
import pytest

from ocredu.metrics import cer, compare_numbers, extract_numbers, load_reference, normalize, number_scores, wer, word_recall

RECIPE = load_reference(Path(__file__).parents[1] / "data" / "rye_bread.txt")
TEXT = normalize(RECIPE.full_text())
RESULTS = {
    "unchanged": TEXT,
    "wrong_characters": TEXT.replace("40 minutes", "AO minutes").replace("salt", "Salt"),
    "missing_words": TEXT.replace("sourdough ", ""),
    "added_words": TEXT.replace("water", "water ; PLN"),
    "blocks_reversed": normalize("\n".join(reversed(list(RECIPE.blocks.values())))),
}


def edit_distance(a, b):
    """Count the edits between two sequences with the textbook table, filled row by row."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


@pytest.mark.parametrize(
    "result, reference, expected",
    [
        ("flour", "flour", 0),
        ("fl0ur", "flour", 1 / 5),
        ("salts", "salt", 1 / 4),
        ("sal", "salt", 1 / 4),
        ("AO", "40", 1),
        ("", "salt", 1),
        ("17  g\nsalt", "17 g salt", 0),
    ],
)
def test_cer_by_hand(result, reference, expected):
    """CER is the number of character edits divided by the reference length."""
    assert cer(result, reference) == pytest.approx(expected)


@pytest.mark.parametrize(
    "result, reference, expected",
    [
        ("17 g salt", "17 g salt", 0),
        ("17 q salt", "17 g salt", 1 / 3),
        ("17 salt", "17 g salt", 1 / 3),
        ("TIP salt", "salt TIP", 1),
    ],
)
def test_wer_by_hand(result, reference, expected):
    """WER is the number of word edits divided by the number of reference words."""
    assert wer(result, reference) == pytest.approx(expected)


def test_word_recall_ignores_order():
    """Changed order raises WER but not word recall."""
    assert word_recall("TIP salt", "salt TIP") == 1
    assert word_recall("17 salt", "17 g salt") == pytest.approx(2 / 3)


def test_numbers_by_hand():
    """Dates, fractions and ranges count as single numbers."""
    assert extract_numbers("40 min at 24-26°C on 14.03.2026, 1/2") == ["40", "24-26", "14.03.2026", "1/2"]
    scores = number_scores("17 g, 20 g", "17 g, 50 g, 8-10 h, 1/2")
    assert scores["number_recall"] == pytest.approx(1 / 4)
    assert scores["number_precision"] == pytest.approx(1 / 2)


def test_changed_numbers():
    """A changed number is listed as missing and as added."""
    assert compare_numbers("bake 40 min", "bake 45 min") == {"ok": False, "missing": ["40"], "added": ["45"]}


@pytest.mark.parametrize("name", RESULTS)
def test_agrees_with_textbook_and_jiwer(name):
    """On the full recipe CER and WER equal the textbook algorithm and jiwer."""
    result = RESULTS[name]
    words, expected_words = result.split(), TEXT.split()
    assert cer(result, TEXT) == pytest.approx(edit_distance(result, TEXT) / len(TEXT))
    assert wer(result, TEXT) == pytest.approx(edit_distance(words, expected_words) / len(expected_words))
    assert cer(result, TEXT) == pytest.approx(jiwer.cer(TEXT, result))
    assert wer(result, TEXT) == pytest.approx(jiwer.wer(TEXT, result))