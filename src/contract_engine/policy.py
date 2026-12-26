"""Deterministic Policy-as-Code compliance engine with versioned playbook."""

from __future__ import annotations

from typing import Dict, List, Set

from .schemas import (
    Clause,
    ClauseType,
    CrossReference,
    PlaybookRule,
    PolicyFinding,
    PolicyOutcome,
    RiskLevel,
)

PLAYBOOK_VERSION = "playbook-v1"

APPROVED_JURISDICTIONS: Set[str] = {
    "delaware",
    "new york",
    "california",
    "england and wales",
}

DEFAULT_PLAYBOOK: Dict[str, PlaybookRule] = {
    "rule-liability-001": PlaybookRule(
        rule_id="rule-liability-001",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.LIMITATION_OF_LIABILITY,
        name="No Uncapped Liability",
        description="Aggregate liability must not be uncapped or unlimited.",
        risk_level=RiskLevel.BLOCKER,
        outcome=PolicyOutcome.ESCALATE,
        standard_position="Aggregate liability capped at 12 months of fees paid or payable.",
        fallback_position="Aggregate liability capped at 2x annual fees or USD 1,000,000.",
        requires_human_signoff=True,
    ),
    "rule-payment-002": PlaybookRule(
        rule_id="rule-payment-002",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.PAYMENT_TERMS,
        name="Payment Terms Limit",
        description="Invoice payment period must not exceed 45 days.",
        risk_level=RiskLevel.HIGH,
        outcome=PolicyOutcome.FLAG,
        standard_position="Invoices payable within Net 30 days.",
        fallback_position="Invoices payable within Net 45 days.",
        requires_human_signoff=True,
    ),
    "rule-autorenew-003": PlaybookRule(
        rule_id="rule-autorenew-003",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.AUTO_RENEWAL,
        name="Auto-Renewal Notice Window",
        description="Auto-renewal opt-out notice window must not exceed 60 days.",
        risk_level=RiskLevel.MEDIUM,
        outcome=PolicyOutcome.FLAG,
        standard_position="No auto-renewal, or 30 days prior written notice to opt out.",
        fallback_position="60 days prior written notice to opt out.",
        requires_human_signoff=False,
    ),
    "rule-termination-004": PlaybookRule(
        rule_id="rule-termination-004",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.TERMINATION,
        name="No Unilateral Vendor Termination for Convenience",
        description="Vendor must not unilaterally terminate for convenience without mutual rights.",
        risk_level=RiskLevel.HIGH,
        outcome=PolicyOutcome.ESCALATE,
        standard_position="Either party may terminate for material breach with 30 days cure period.",
        fallback_position="Mutual termination for convenience with 60 days prior written notice.",
        requires_human_signoff=True,
    ),
    "rule-govlaw-005": PlaybookRule(
        rule_id="rule-govlaw-005",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.GOVERNING_LAW,
        name="Approved Governing Law",
        description="Governing law must be Delaware, New York, California, or England and Wales.",
        risk_level=RiskLevel.MEDIUM,
        outcome=PolicyOutcome.FLAG,
        standard_position="Governed by the laws of the State of Delaware.",
        fallback_position="Governed by the laws of the State of New York or California.",
        requires_human_signoff=False,
    ),
    "rule-missing-dpa-006": PlaybookRule(
        rule_id="rule-missing-dpa-006",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.DATA_PROTECTION,
        name="Mandatory Data Protection Clause",
        description="Contracts processing customer data must include a Data Protection clause.",
        risk_level=RiskLevel.HIGH,
        outcome=PolicyOutcome.ESCALATE,
        standard_position="Include standard Data Protection & Security Incident notification (<= 48 hours).",
        fallback_position="Incorporate Data Processing Addendum by reference.",
        requires_human_signoff=True,
    ),
    "rule-dpa-notice-007": PlaybookRule(
        rule_id="rule-dpa-notice-007",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.DATA_PROTECTION,
        name="Data Breach Notification Window",
        description="Data breach notification must occur within 72 hours.",
        risk_level=RiskLevel.HIGH,
        outcome=PolicyOutcome.FLAG,
        standard_position="Notify Customer within 48 hours of becoming aware of a Data Breach.",
        fallback_position="Notify Customer within 72 hours.",
        requires_human_signoff=True,
    ),
    "rule-missing-lol-008": PlaybookRule(
        rule_id="rule-missing-lol-008",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.LIMITATION_OF_LIABILITY,
        name="Mandatory Limitation of Liability Clause",
        description="Commercial contracts must contain an explicit Limitation of Liability clause.",
        risk_level=RiskLevel.BLOCKER,
        outcome=PolicyOutcome.ESCALATE,
        standard_position="Insert standard 12-month fee cap and consequential damages exclusion.",
        fallback_position="Insert negotiated fixed-dollar cap.",
        requires_human_signoff=True,
    ),
    "rule-broken-ref-009": PlaybookRule(
        rule_id="rule-broken-ref-009",
        version=PLAYBOOK_VERSION,
        clause_type=ClauseType.GENERAL,
        name="Broken Cross-Reference",
        description="All section and exhibit references must resolve to existing targets.",
        risk_level=RiskLevel.MEDIUM,
        outcome=PolicyOutcome.FLAG,
        standard_position="Fix or remove unresolved section/exhibit reference.",
        fallback_position="Attach missing exhibit or clarify section numbering.",
        requires_human_signoff=False,
    ),
}


def evaluate_policies(
    clauses: List[Clause],
    references: List[CrossReference],
    playbook_version: str = PLAYBOOK_VERSION,
) -> List[PolicyFinding]:
    """Deterministically apply playbook rules to classified clauses and references."""
    findings: List[PolicyFinding] = []
    idx = 0

    def add_finding(
        rule_id: str,
        clause: Clause | None,
        rationale: str,
        override_outcome: PolicyOutcome | None = None,
    ) -> None:
        nonlocal idx
        idx += 1
        rule = DEFAULT_PLAYBOOK[rule_id]
        outcome = override_outcome or rule.outcome
        cited_span = (
            {
                "clause_id": clause.clause_id,
                "section_no": clause.section_no,
                "page_number": clause.page_number,
                "start_offset": clause.start_offset,
                "end_offset": clause.end_offset,
            }
            if clause is not None
            else None
        )
        findings.append(
            PolicyFinding(
                finding_id=f"FND-{idx:04d}",
                rule_id=rule.rule_id,
                rule_version=playbook_version,
                clause_id=clause.clause_id if clause else None,
                section_no=clause.section_no if clause else None,
                clause_type=rule.clause_type,
                outcome=outcome,
                risk_level=rule.risk_level,
                rationale=rationale,
                cited_span=cited_span,
                requires_escalation=(outcome == PolicyOutcome.ESCALATE or rule.requires_human_signoff),
            )
        )

    present_types = {c.clause_type for c in clauses}

    for clause in clauses:
        fields = clause.extracted_fields

        if clause.clause_type == ClauseType.LIMITATION_OF_LIABILITY:
            if fields.get("cap_type") == "uncapped":
                add_finding(
                    "rule-liability-001",
                    clause,
                    f"Section {clause.section_no} exposes the party to uncapped/unlimited liability.",
                )

        elif clause.clause_type == ClauseType.PAYMENT_TERMS:
            days = fields.get("payment_days")
            if isinstance(days, int) and days > 45:
                add_finding(
                    "rule-payment-002",
                    clause,
                    f"Section {clause.section_no} specifies payment terms of {days} days, exceeding the 45-day playbook limit.",
                )

        elif clause.clause_type == ClauseType.AUTO_RENEWAL:
            notice = fields.get("notice_days")
            if fields.get("auto_renews") and isinstance(notice, int) and notice > 60:
                add_finding(
                    "rule-autorenew-003",
                    clause,
                    f"Section {clause.section_no} requires {notice} days auto-renewal opt-out notice (limit: 60 days).",
                )

        elif clause.clause_type == ClauseType.TERMINATION:
            if fields.get("unilateral"):
                add_finding(
                    "rule-termination-004",
                    clause,
                    f"Section {clause.section_no} grants unilateral vendor termination for convenience.",
                )

        elif clause.clause_type == ClauseType.GOVERNING_LAW:
            juris = fields.get("jurisdiction")
            if isinstance(juris, str) and juris.lower() not in APPROVED_JURISDICTIONS:
                add_finding(
                    "rule-govlaw-005",
                    clause,
                    f"Section {clause.section_no} specifies non-approved governing law '{juris}'.",
                )

        elif clause.clause_type == ClauseType.DATA_PROTECTION:
            hrs = fields.get("breach_notice_hours")
            if isinstance(hrs, int) and hrs > 72:
                add_finding(
                    "rule-dpa-notice-007",
                    clause,
                    f"Section {clause.section_no} allows {hrs} hours for data breach notification (limit: 72 hours).",
                )

    # Missing mandatory clauses check (only when document looks like a multi-section commercial contract)
    if len(clauses) >= 3:
        if ClauseType.LIMITATION_OF_LIABILITY not in present_types:
            add_finding(
                "rule-missing-lol-008",
                None,
                "Contract is missing a mandatory Limitation of Liability clause.",
            )
        if ClauseType.DATA_PROTECTION not in present_types:
            add_finding(
                "rule-missing-dpa-006",
                None,
                "Contract is missing a mandatory Data Protection clause.",
            )

    # Broken cross-reference check
    clauses_by_id = {c.clause_id: c for c in clauses}
    for ref in references:
        if not ref.resolved:
            src_clause = clauses_by_id.get(ref.source_clause_id)
            add_finding(
                "rule-broken-ref-009",
                src_clause,
                f"Section {ref.source_section} references unresolved target '{ref.target_label}'.",
            )

    return findings
