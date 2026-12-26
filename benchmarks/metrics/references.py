"""Cross-reference and graph resolution metrics."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple


EdgeKey = Tuple[str, str, str]  # (source_section, target_section, ref_type)


def compute_reference_metrics(
    pred_edges: List[Dict[str, object]],
    gold_edges: List[Dict[str, object]],
) -> Dict[str, float | int]:
    pred_set: Set[EdgeKey] = {
        (str(e["source_section"]), str(e["target_section"]), str(e["ref_type"]))
        for e in pred_edges
    }
    gold_set: Set[EdgeKey] = {
        (str(e["source_section"]), str(e["target_section"]), str(e["ref_type"]))
        for e in gold_edges
    }

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set) if pred_set else (1.0 if not gold_set else 0.0)
    recall = tp / len(gold_set) if gold_set else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Broken reference detection
    gold_broken = {
        (str(e["source_section"]), str(e["target_section"]), str(e["ref_type"]))
        for e in gold_edges
        if not bool(e.get("resolved", True))
    }
    pred_broken = {
        (str(e["source_section"]), str(e["target_section"]), str(e["ref_type"]))
        for e in pred_edges
        if not bool(e.get("resolved", True))
    }
    broken_recall = (
        len(gold_broken & pred_broken) / len(gold_broken) if gold_broken else 1.0
    )
    gold_valid = gold_set - gold_broken
    false_broken_rate = (
        len(pred_broken & gold_valid) / len(gold_valid) if gold_valid else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "edge_f1": round(f1, 4),
        "broken_ref_recall": round(broken_recall, 4),
        "false_broken_ref_rate": round(false_broken_rate, 4),
        "gold_count": len(gold_set),
        "pred_count": len(pred_set),
    }
