"""Secondary deterministic/rubric redline judges (always subordinate to human adjudication)."""

from __future__ import annotations

from typing import Dict


def score_redline_rubric(original_text: str, proposed_text: str, rule_id: str) -> Dict[str, object]:
    """Heuristic rubric check for redline faithfulness prior to human legal review."""
    changed = original_text.strip() != proposed_text.strip()
    lower = proposed_text.lower()
    compliant = changed
    if rule_id == "rule-liability-001":
        compliant = "capped" in lower and "uncapped" not in lower
    elif rule_id == "rule-payment-002":
        compliant = "30" in lower or "45" in lower
    elif rule_id == "rule-govlaw-005":
        compliant = "delaware" in lower or "new york" in lower or "california" in lower
    return {
        "rule_id": rule_id,
        "changed": changed,
        "playbook_compliant_heuristic": compliant,
        "requires_human_review": True,
    }
