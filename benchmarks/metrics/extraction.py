"""Field extraction metrics: exact match, numeric accuracy, span F1, schema validity."""

from __future__ import annotations

from typing import Any, Dict, List


def _normalize_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, list):
        return sorted(_normalize_value(x) for x in val)
    return val


def field_exact_match(
    predicted_fields: List[Dict[str, Any]],
    gold_fields: List[Dict[str, Any]],
) -> Dict[str, float | int]:
    total = 0
    exact = 0
    for pred, gold in zip(predicted_fields, gold_fields):
        for k, g_val in gold.items():
            total += 1
            if k in pred and _normalize_value(pred[k]) == _normalize_value(g_val):
                exact += 1
    return {
        "exact_match": round(exact / total, 4) if total > 0 else 1.0,
        "matched": exact,
        "total": total,
    }


def span_f1(pred_text: str, gold_text: str) -> float:
    p_toks = pred_text.lower().split()
    g_toks = gold_text.lower().split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = len(set(p_toks) & set(g_toks))
    if common == 0:
        return 0.0
    prec = common / len(set(p_toks))
    rec = common / len(set(g_toks))
    return round(2 * prec * rec / (prec + rec), 4)
