"""Parsing and structural extraction metrics: CER, WER, page accuracy, boundary F1, hierarchy, offsets."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(predicted: str, gold: str) -> float:
    if not gold:
        return 0.0 if not predicted else 1.0
    return round(_levenshtein(predicted, gold) / len(gold), 4)


def word_error_rate(predicted: str, gold: str) -> float:
    pred_w = predicted.split()
    gold_w = gold.split()
    if not gold_w:
        return 0.0 if not pred_w else 1.0
    return round(_levenshtein(pred_w, gold_w) / len(gold_w), 4)


def section_number_accuracy(pred_sections: List[str], gold_sections: List[str]) -> float:
    if not gold_sections:
        return 1.0
    pred_set = {s.strip().rstrip(".") for s in pred_sections}
    gold_set = {s.strip().rstrip(".") for s in gold_sections}
    hits = len(pred_set & gold_set)
    return round(hits / len(gold_set), 4)


def page_assignment_accuracy(
    pred_section_pages: Dict[str, int],
    gold_section_pages: Dict[str, int],
) -> float:
    if not gold_section_pages:
        return 1.0
    correct = sum(
        1
        for sec, page in gold_section_pages.items()
        if pred_section_pages.get(sec) == page
    )
    return round(correct / len(gold_section_pages), 4)


def offset_validity_rate(
    canonical_text: str,
    spans: List[Tuple[int, int, str]],
) -> float:
    """Fraction of (start, end, expected_text) spans that resolve exactly in canonical_text."""
    if not spans:
        return 1.0
    valid = 0
    for start, end, text in spans:
        if 0 <= start <= end <= len(canonical_text) and canonical_text[start:end] == text:
            valid += 1
    return round(valid / len(spans), 4)


def hierarchy_accuracy(
    pred_parents: Dict[str, str | None],
    gold_parents: Dict[str, str | None],
) -> float:
    if not gold_parents:
        return 1.0
    correct = sum(1 for sec, parent in gold_parents.items() if pred_parents.get(sec) == parent)
    return round(correct / len(gold_parents), 4)
