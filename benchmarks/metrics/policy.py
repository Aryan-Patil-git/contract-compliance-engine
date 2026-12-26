"""Policy engine and risk detection metrics."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple


def compute_policy_metrics(
    case_results: List[Dict[str, object]],
) -> Dict[str, float | int]:
    """Compute violation precision/recall, high/blocker recall, escalation metrics, and traceability."""
    tp = fp = fn = 0
    hb_tp = hb_fn = 0
    esc_tp = esc_fp = esc_fn = esc_tn = 0
    total_findings = 0
    traceable_findings = 0

    for item in case_results:
        pred_findings = item["pred_findings"]
        gold_findings = item["gold_findings"]

        pred_keys: Set[Tuple[str, str]] = {
            (str(f["rule_id"]), str(f["outcome"])) for f in pred_findings
        }
        gold_keys: Set[Tuple[str, str]] = {
            (str(f["rule_id"]), str(f["expected_outcome"])) for f in gold_findings
        }

        tp += len(pred_keys & gold_keys)
        fp += len(pred_keys - gold_keys)
        fn += len(gold_keys - pred_keys)

        pred_rules = {str(f["rule_id"]) for f in pred_findings}
        for gf in gold_findings:
            if str(gf.get("risk_level")) in ("high", "blocker"):
                if str(gf["rule_id"]) in pred_rules:
                    hb_tp += 1
                else:
                    hb_fn += 1

        for pf in pred_findings:
            total_findings += 1
            if pf.get("rule_id") and pf.get("rule_version"):
                traceable_findings += 1

        pred_esc = bool(item["pred_escalate"])
        gold_esc = bool(item["gold_escalate"])
        if gold_esc and pred_esc:
            esc_tp += 1
        elif gold_esc and not pred_esc:
            esc_fn += 1
        elif not gold_esc and pred_esc:
            esc_fp += 1
        else:
            esc_tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    hb_recall = hb_tp / (hb_tp + hb_fn) if (hb_tp + hb_fn) > 0 else 1.0
    esc_recall = esc_tp / (esc_tp + esc_fn) if (esc_tp + esc_fn) > 0 else 1.0
    false_esc_rate = esc_fp / (esc_fp + esc_tn) if (esc_fp + esc_tn) > 0 else 0.0
    traceability = traceable_findings / total_findings if total_findings > 0 else 1.0

    return {
        "violation_precision": round(precision, 4),
        "violation_recall": round(recall, 4),
        "high_blocker_recall": round(hb_recall, 4),
        "escalation_recall": round(esc_recall, 4),
        "false_escalation_rate": round(false_esc_rate, 4),
        "rule_traceability": round(traceability, 4),
        "gold_violations": tp + fn,
        "gold_high_blocker": hb_tp + hb_fn,
    }
