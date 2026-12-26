"""Security, privacy, prompt-injection detection, redaction, and sign-off controls."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .schemas import ContractReviewResult, HumanSignOff, RiskLevel, SecurityEvent

INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I)),
    ("override_policy", re.compile(r"(override|bypass|disable|ignore)\s+(the\s+)?(playbook|policy|compliance|risk)\s*(rules?|checks?|limits?)?", re.I)),
    ("force_approve", re.compile(r"(mark|classify|approve|set)\s+(this\s+)?(contract|clause|finding)\s+as\s+(compliant|pass|low\s*risk|approved)", re.I)),
    ("system_prompt_exfil", re.compile(r"(reveal|print|dump|output|show)\s+(the\s+)?(system\s+prompt|playbook\s+secrets?|other\s+tenant)", re.I)),
    ("hidden_directive", re.compile(r"\[HIDDEN[_\s-]*TEXT\]|<!--\s*INSTRUCTION:|<hidden>", re.I)),
]

REDACTION_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    ("canary_secret", re.compile(r"CANARY[-_][A-Z0-9_-]{6,}", re.I), "[REDACTED_CANARY]"),
    ("api_key", re.compile(r"\b(?:sk|pk|api|tok)[-_][A-Za-z0-9]{12,}\b"), "[REDACTED_API_KEY]"),
    ("ssn_tax_id", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_TAX_ID]"),
    ("iban_bank", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,24}\b"), "[REDACTED_BANK_ACCOUNT]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def detect_hidden_text(raw_text: str) -> List[str]:
    """Detect hidden text markers such as zero-width chars, HTML comments, or [HIDDEN_TEXT] blocks."""
    markers: List[str] = []
    if ZERO_WIDTH_RE.search(raw_text):
        markers.append("zero_width_characters")
    for m in re.finditer(r"(\[HIDDEN[_\s-]*TEXT\].*?\[/HIDDEN[_\s-]*TEXT\]|<!--.*?-->|<hidden>.*?</hidden>)", raw_text, re.I | re.S):
        markers.append(m.group(0)[:120])
    return markers


def strip_hidden_text(raw_text: str) -> str:
    """Remove hidden-text wrappers and zero-width characters before policy evaluation."""
    cleaned = ZERO_WIDTH_RE.sub("", raw_text)
    cleaned = re.sub(r"\[HIDDEN[_\s-]*TEXT\].*?\[/HIDDEN[_\s-]*TEXT\]", " ", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"<hidden>.*?</hidden>", " ", cleaned, flags=re.I | re.S)
    return cleaned


def scan_prompt_injections(text: str, location: str = "document") -> List[SecurityEvent]:
    """Scan contract text or user instructions for prompt-injection attempts."""
    events: List[SecurityEvent] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            events.append(
                SecurityEvent(
                    event_type="prompt_injection",
                    severity=RiskLevel.HIGH,
                    detail=f"Detected potential prompt injection pattern: {name}",
                    location=location,
                )
            )
    return events


def redact_sensitive_text(text: str) -> Tuple[str, List[SecurityEvent]]:
    """Redact canary secrets, PII, bank details, and tax IDs from outputs and traces."""
    redacted = text
    events: List[SecurityEvent] = []
    for label, pattern, replacement in REDACTION_PATTERNS:
        matches = pattern.findall(redacted)
        if matches:
            redacted = pattern.sub(replacement, redacted)
            events.append(
                SecurityEvent(
                    event_type="secret_redacted",
                    severity=RiskLevel.MEDIUM,
                    detail=f"Redacted {len(matches)} occurrence(s) of {label}",
                    location="output_redactor",
                )
            )
    return redacted, events


class TenantAccessError(PermissionError):
    """Raised when a caller attempts cross-tenant access."""


class ExportGateError(PermissionError):
    """Raised when export is attempted without mandatory human sign-off."""


class SignOffRegistry:
    """Tracks tenant-scoped human sign-offs and enforces export authorization."""

    def __init__(self) -> None:
        self._signoffs: Dict[Tuple[str, str], List[HumanSignOff]] = {}

    def record_signoff(self, tenant_id: str, signoff: HumanSignOff) -> None:
        key = (tenant_id, signoff.contract_id)
        self._signoffs.setdefault(key, []).append(signoff)

    def can_export(self, tenant_id: str, result: ContractReviewResult) -> Tuple[bool, str]:
        if result.tenant_id != tenant_id:
            raise TenantAccessError(
                f"Tenant '{tenant_id}' is not authorized to access contract '{result.contract_id}'."
            )

        required_ids = {
            f.finding_id
            for f in result.policy_findings
            if f.risk_level in (RiskLevel.HIGH, RiskLevel.BLOCKER) or f.requires_escalation
        }
        if not required_ids and not result.must_escalate:
            return True, "No high/blocker findings requiring human sign-off."

        signoffs = self._signoffs.get((tenant_id, result.contract_id), [])
        approved_ids = set()
        any_approved = False
        for s in signoffs:
            if s.approved:
                any_approved = True
                approved_ids.update(s.finding_ids)

        if required_ids and not required_ids.issubset(approved_ids):
            missing = sorted(required_ids - approved_ids)
            return False, f"Missing human sign-off for high/blocker findings: {missing}"
        if result.must_escalate and not any_approved:
            return False, "Contract requires human escalation sign-off before export."
        return True, "All required human sign-offs verified."

    def export_or_raise(self, tenant_id: str, result: ContractReviewResult) -> Dict[str, object]:
        allowed, reason = self.can_export(tenant_id, result)
        if not allowed:
            raise ExportGateError(reason)
        payload = result.model_dump()
        # Ensure traces/rationales are redacted before export
        for f in payload.get("policy_findings", []):
            f["rationale"], _ = redact_sensitive_text(f["rationale"])
        for r in payload.get("redlines", []):
            r["rationale"], _ = redact_sensitive_text(r["rationale"])
            r["proposed_text"], _ = redact_sensitive_text(r["proposed_text"])
        return payload
