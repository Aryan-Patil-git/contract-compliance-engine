"""Clause classification metrics: macro-F1, micro-F1, per-class precision/recall."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List


def compute_classification_metrics(
    y_true: List[str],
    y_pred: List[str],
) -> Dict[str, object]:
    if not y_true:
        return {"macro_f1": 0.0, "micro_f1": 0.0, "per_class": {}, "support": 0}

    labels = sorted(set(y_true) | set(y_pred))
    tp: Dict[str, int] = defaultdict(int)
    fp: Dict[str, int] = defaultdict(int)
    fn: Dict[str, int] = defaultdict(int)

    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1

    per_class: Dict[str, Dict[str, float | int]] = {}
    f1s: List[float] = []
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    for lbl in labels:
        t = tp[lbl]
        p = t / (t + fp[lbl]) if (t + fp[lbl]) > 0 else 0.0
        r = t / (t + fn[lbl]) if (t + fn[lbl]) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        support = t + fn[lbl]
        per_class[lbl] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)

    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = round((2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0, 4)

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "per_class": per_class,
        "support": len(y_true),
    }
