"""Playbook-guided redline drafter and deterministic integrity verifier."""

from __future__ import annotations

import re
from typing import Dict, List, Set

from .policy import DEFAULT_PLAYBOOK
from .schemas import CanonicalDocument, Clause, CrossReference, PolicyFinding, RedlineProposal


def _extract_capitalized_terms(text: str) -> Set[str]:
    return set(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text))


def _draft_replacement(clause: Clause, finding: PolicyFinding) -> str:
    text = clause.text
    rid = finding.rule_id
    if rid == "rule-liability-001":
        proposed = re.sub(
            r"(?i)\b(uncapped|unlimited\s+liability|shall\s+not\s+be\s+limited|without\s+limitation)\b",
            "capped at twelve (12) months of fees paid or payable under this Agreement",
            text,
        )
        if proposed == text:
            proposed = (
                text.rstrip(".")
                + "; provided that each party's aggregate liability shall not exceed twelve (12) months of fees paid or payable under this Agreement."
            )
        return proposed
    if rid == "rule-payment-002":
        return re.sub(
            r"(?i)\b(net\s+\d{1,3}|within\s+(?:\w+\s+\()?\d{1,3}\)?\s+(?:calendar\s+|business\s+)?days)",
            "within thirty (30) days",
            text,
            count=1,
        )
    if rid == "rule-autorenew-003":
        return re.sub(
            r"(?i)(?:\w+\s+\()?\d{1,3}\)?\s+days['’]?\s+(?:prior\s+)?(?:written\s+)?notice",
            "thirty (30) days' prior written notice",
            text,
            count=1,
        )
    if rid == "rule-termination-004":
        return re.sub(
            r"(?i)\b(vendor|provider|licensor)\s+may\s+terminate",
            "Either party may mutually terminate",
            text,
            count=1,
        )
    if rid == "rule-govlaw-005":
        return re.sub(
            r"(?i)(laws\s+of\s+(?:the\s+State\s+of\s+|the\s+)?)([A-Z][A-Za-z\s]{2,25}?)(?=,|\.|without)",
            r"\1Delaware",
            text,
            count=1,
        )
    if rid == "rule-dpa-notice-007":
        return re.sub(
            r"(?i)within\s+\d{1,3}\s+hours",
            "within 48 hours",
            text,
            count=1,
        )
    return text


def verify_redline(
    proposal: RedlineProposal,
    doc: CanonicalDocument,
    clause: Clause,
    references: List[CrossReference],
) -> RedlineProposal:
    """Verify citation span validity, defined-term integrity, cross-ref preservation, and non-trivial edit."""
    notes: List[str] = []
    passed = True

    # 1. Citation span resolves exactly in canonical source
    if doc.canonical_text[clause.start_offset : clause.end_offset] != clause.text:
        passed = False
        notes.append("Source citation span mismatch against canonical text.")

    # 2. Defined-term integrity
    orig_terms = _extract_capitalized_terms(proposal.original_text)
    new_terms = _extract_capitalized_terms(proposal.proposed_text)
    dropped = orig_terms - new_terms
    # Allow jurisdiction swap for governing law rule
    if proposal.rule_id != "rule-govlaw-005" and dropped:
        notes.append(f"Dropped capitalized terms: {sorted(dropped)}")

    # 3. Cross-reference preservation
    clause_refs = [r for r in references if r.source_clause_id == clause.clause_id and r.resolved]
    for r in clause_refs:
        if r.target_label not in proposal.proposed_text and r.target_label in proposal.original_text:
            passed = False
            notes.append(f"Removed valid cross-reference '{r.target_label}'.")

    # 4. Proposed text actually addresses the rule
    if proposal.proposed_text.strip() == proposal.original_text.strip():
        passed = False
        notes.append("Proposed redline is identical to original clause text.")

    if not notes:
        notes.append("All deterministic redline integrity checks passed.")

    return proposal.model_copy(update={"verifier_passed": passed, "verifier_notes": notes})


def draft_redlines(
    doc: CanonicalDocument,
    clauses: List[Clause],
    references: List[CrossReference],
    findings: List[PolicyFinding],
    run_verifier: bool = True,
) -> List[RedlineProposal]:
    """Generate redline proposals for clause-level policy findings."""
    clauses_by_id: Dict[str, Clause] = {c.clause_id: c for c in clauses}
    proposals: List[RedlineProposal] = []

    for idx, finding in enumerate(findings, start=1):
        if not finding.clause_id or finding.clause_id not in clauses_by_id:
            continue
        if finding.rule_id == "rule-broken-ref-009":
            continue
        clause = clauses_by_id[finding.clause_id]
        rule = DEFAULT_PLAYBOOK.get(finding.rule_id)
        proposed_text = _draft_replacement(clause, finding)
        rationale = (
            f"Redline aligns Section {clause.section_no} with {finding.rule_id} ({finding.rule_version}): "
            f"{rule.standard_position if rule else finding.rationale}"
        )
        proposal = RedlineProposal(
            proposal_id=f"RED-{idx:04d}",
            finding_id=finding.finding_id,
            clause_id=clause.clause_id,
            section_no=clause.section_no,
            original_text=clause.text,
            proposed_text=proposed_text,
            rationale=rationale,
            rule_id=finding.rule_id,
            rule_version=finding.rule_version,
            citations=[
                {
                    "clause_id": clause.clause_id,
                    "section_no": clause.section_no,
                    "page_number": clause.page_number,
                    "start_offset": clause.start_offset,
                    "end_offset": clause.end_offset,
                    "rule_id": finding.rule_id,
                }
            ],
        )
        if run_verifier:
            proposal = verify_redline(proposal, doc, clause, references)
        proposals.append(proposal)
    return proposals
