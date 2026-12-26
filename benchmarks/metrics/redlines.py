"""Redline quality and automated faithfulness proxy metrics."""

from __future__ import annotations

from typing import Dict, List


def compute_redline_metrics(redlines: List[Dict[str, object]]) -> Dict[str, float | int]:
    """Summarize deterministic verifier pass rate, citation support, and edit minimality."""
    if not redlines:
        return {
            "count": 0,
            "verifier_pass_rate": 1.0,
            "citation_support_rate": 1.0,
            "avg_edit_ratio": 0.0,
        }

    verified = sum(1 for r in redlines if bool(r.get("verifier_passed")))
    cited = sum(1 for r in redlines if bool(r.get("citations")))
    ratios: List[float] = []
    for r in redlines:
        orig = str(r.get("original_text", "")).split()
        prop = str(r.get("proposed_text", "")).split()
        if orig:
            changed = len(set(orig) ^ set(prop)) / max(len(set(orig) | set(prop)), 1)
            ratios.append(changed)

    return {
        "count": len(redlines),
        "verifier_pass_rate": round(verified / len(redlines), 4),
        "citation_support_rate": round(cited / len(redlines), 4),
        "avg_edit_ratio": round(sum(ratios) / len(ratios), 4) if ratios else 0.0,
    }
