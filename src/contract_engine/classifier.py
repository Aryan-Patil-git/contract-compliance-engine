"""Clause type classification and deterministic structured field extraction."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .schemas import Clause, ClauseType, ExtractedField

CLAUSE_KEYWORDS: Dict[ClauseType, List[Tuple[str, float]]] = {
    ClauseType.DEFINITIONS: [
        ("definitions", 3.0),
        ("means ", 2.0),
        ("defined terms", 3.0),
        ("shall mean", 2.5),
    ],
    ClauseType.LIMITATION_OF_LIABILITY: [
        ("limitation of liability", 4.0),
        ("aggregate liability", 3.0),
        ("consequential damages", 2.5),
        ("liability cap", 3.0),
        ("unlimited liability", 3.5),
        ("uncapped", 3.5),
        ("not be limited", 2.5),
    ],
    ClauseType.INDEMNIFICATION: [
        ("indemnif", 3.5),
        ("hold harmless", 3.0),
        ("defend, indemnify", 3.5),
        ("third-party claims", 2.0),
    ],
    ClauseType.CONFIDENTIALITY: [
        ("confidential information", 3.5),
        ("confidentiality", 3.5),
        ("non-disclosure", 3.0),
        ("receiving party", 2.0),
        ("disclosing party", 2.0),
    ],
    ClauseType.TERMINATION: [
        ("termination", 3.5),
        ("terminate this agreement", 3.5),
        ("for convenience", 2.5),
        ("material breach", 2.0),
        ("written notice", 1.5),
    ],
    ClauseType.PAYMENT_TERMS: [
        ("payment terms", 3.5),
        ("invoices", 2.5),
        ("net ", 2.5),
        ("late interest", 2.0),
        ("fees and payment", 3.0),
        ("payable within", 2.5),
    ],
    ClauseType.DATA_PROTECTION: [
        ("data protection", 4.0),
        ("personal data", 3.0),
        ("gdpr", 3.0),
        ("data breach", 2.5),
        ("security incident", 2.5),
        ("subprocessor", 2.5),
    ],
    ClauseType.INTELLECTUAL_PROPERTY: [
        ("intellectual property", 4.0),
        ("ownership of deliverables", 3.0),
        ("background ip", 3.0),
        ("license grant", 2.5),
        ("proprietary rights", 2.5),
    ],
    ClauseType.GOVERNING_LAW: [
        ("governing law", 4.0),
        ("jurisdiction", 2.5),
        ("laws of the state of", 3.0),
        ("exclusive venue", 2.5),
        ("arbitration", 2.0),
    ],
    ClauseType.AUTO_RENEWAL: [
        ("auto-renewal", 4.0),
        ("automatically renew", 4.0),
        ("renewal term", 3.0),
        ("non-renewal", 3.0),
    ],
    ClauseType.FORCE_MAJEURE: [
        ("force majeure", 4.0),
        ("acts of god", 2.5),
        ("beyond reasonable control", 2.5),
    ],
    ClauseType.WARRANTIES: [
        ("warranties", 3.5),
        ("as is", 2.0),
        ("merchantability", 3.0),
        ("fitness for a particular purpose", 3.0),
    ],
}

WORD_NUMBERS: Dict[str, int] = {
    "fifteen": 15,
    "thirty": 30,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
    "one hundred twenty": 120,
    "twelve": 12,
    "twenty-four": 24,
}


def classify_clause(clause: Clause) -> Tuple[ClauseType, float, bool]:
    """Classify a single clause using weighted lexical scoring on title + body."""
    title_l = clause.title.lower()
    body_l = clause.text.lower()

    scores: Dict[ClauseType, float] = {}
    for ctype, kw_list in CLAUSE_KEYWORDS.items():
        score = 0.0
        for kw, weight in kw_list:
            if kw in title_l:
                score += weight * 1.8
            if kw in body_l:
                score += weight
        if score > 0:
            scores[ctype] = score

    if not scores:
        return ClauseType.GENERAL, 0.35, True

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_type, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    confidence = min(0.99, round(best_score / (best_score + second_score + 2.0), 3))
    ambiguous = (second_score > 0 and (best_score - second_score) < 1.5) or best_score < 2.5
    return best_type, confidence, ambiguous


def _extract_days(text: str, patterns: List[re.Pattern[str]]) -> Tuple[int | None, Tuple[int, int] | None]:
    for pat in patterns:
        m = pat.search(text)
        if m:
            raw_num = m.group(1).lower().strip()
            if raw_num.isdigit():
                return int(raw_num), m.span()
            if raw_num in WORD_NUMBERS:
                return WORD_NUMBERS[raw_num], m.span()
    return None, None


def extract_fields(clause: Clause) -> Tuple[Dict[str, Any], List[ExtractedField]]:
    """Extract normalized structured fields with character offsets."""
    text = clause.text
    lower = text.lower()
    fields: Dict[str, Any] = {}
    details: List[ExtractedField] = []

    if clause.clause_type == ClauseType.LIMITATION_OF_LIABILITY:
        if re.search(r"\b(uncapped|unlimited\s+liability|no\s+cap|shall\s+not\s+be\s+limited|without\s+limitation)\b", lower):
            fields["cap_type"] = "uncapped"
            details.append(ExtractedField(name="cap_type", value="uncapped", normalized_value="uncapped"))
        elif re.search(r"\b(12\s+months|twelve\s+\(?12\)?\s+months)\s+(of\s+)?fees", lower):
            fields["cap_type"] = "12_months_fees"
            details.append(ExtractedField(name="cap_type", value="12 months fees", normalized_value="12_months_fees", unit="months"))
        else:
            amt_m = re.search(r"(USD|EUR|GBP|\$)\s?(\d[\d,]*(?:\.\d{2})?)", text)
            if amt_m:
                currency = "USD" if amt_m.group(1) == "$" else amt_m.group(1)
                amount = float(amt_m.group(2).replace(",", ""))
                fields["cap_type"] = "fixed_amount"
                fields["cap_amount"] = amount
                fields["currency"] = currency
                details.append(
                    ExtractedField(
                        name="cap_amount",
                        value=amt_m.group(0),
                        normalized_value=amount,
                        currency=currency,
                        start_offset=clause.start_offset + amt_m.start(),
                        end_offset=clause.start_offset + amt_m.end(),
                    )
                )

        applies_to: List[str] = []
        for term, key in [
            ("indemnif", "indemnification"),
            ("data breach", "data_breach"),
            ("confidential", "confidentiality"),
            ("gross negligence", "gross_negligence"),
            ("willful misconduct", "willful_misconduct"),
        ]:
            if term in lower:
                applies_to.append(key)
        if applies_to:
            fields["applies_to"] = applies_to

    elif clause.clause_type == ClauseType.PAYMENT_TERMS:
        days, span = _extract_days(
            text,
            [
                re.compile(r"net\s+(\d{1,3})\s*(?:days)?", re.I),
                re.compile(r"within\s+(?:\w+\s+\()?(\d{1,3})\)?\s*(?:calendar\s+|business\s+)?days", re.I),
                re.compile(r"within\s+(fifteen|thirty|forty-five|sixty|ninety)\s+days", re.I),
            ],
        )
        if days is not None:
            fields["payment_days"] = days
            details.append(
                ExtractedField(
                    name="payment_days",
                    value=f"{days} days",
                    normalized_value=days,
                    unit="days",
                    start_offset=(clause.start_offset + span[0]) if span else None,
                    end_offset=(clause.start_offset + span[1]) if span else None,
                )
            )

    elif clause.clause_type == ClauseType.AUTO_RENEWAL:
        fields["auto_renews"] = "automatically renew" in lower or "auto-renewal" in lower
        days, span = _extract_days(
            text,
            [
                re.compile(r"(?:at\s+least\s+)?(?:\w+\s+\()?(\d{1,3})\)?\s+days['’]?\s+(?:prior\s+)?(?:written\s+)?notice", re.I),
                re.compile(r"(fifteen|thirty|forty-five|sixty|ninety)\s+days['’]?\s+(?:prior\s+)?notice", re.I),
            ],
        )
        if days is not None:
            fields["notice_days"] = days
            details.append(
                ExtractedField(
                    name="notice_days",
                    value=f"{days} days",
                    normalized_value=days,
                    unit="days",
                    start_offset=(clause.start_offset + span[0]) if span else None,
                    end_offset=(clause.start_offset + span[1]) if span else None,
                )
            )

    elif clause.clause_type == ClauseType.TERMINATION:
        fields["termination_for_convenience"] = "for convenience" in lower or "without cause" in lower
        fields["unilateral"] = bool(re.search(r"\b(vendor|provider|licensor)\s+may\s+terminate\s+.*?(for\s+convenience|without\s+cause)", lower))
        days, span = _extract_days(
            text,
            [
                re.compile(r"(?:\w+\s+\()?(\d{1,3})\)?\s+days['’]?\s+(?:prior\s+)?(?:written\s+)?notice", re.I),
            ],
        )
        if days is not None:
            fields["notice_days"] = days
            details.append(
                ExtractedField(
                    name="notice_days",
                    value=f"{days} days",
                    normalized_value=days,
                    unit="days",
                    start_offset=(clause.start_offset + span[0]) if span else None,
                    end_offset=(clause.start_offset + span[1]) if span else None,
                )
            )

    elif clause.clause_type == ClauseType.GOVERNING_LAW:
        juris_m = re.search(
            r"laws\s+of\s+(?:the\s+State\s+of\s+|the\s+)?([A-Z][A-Za-z\s]{2,25}?)(?:,|\.|without\s+regard)",
            text,
        )
        if juris_m:
            juris = juris_m.group(1).strip()
            fields["jurisdiction"] = juris
            details.append(
                ExtractedField(
                    name="jurisdiction",
                    value=juris,
                    normalized_value=juris.lower(),
                    start_offset=clause.start_offset + juris_m.start(1),
                    end_offset=clause.start_offset + juris_m.end(1),
                )
            )

    elif clause.clause_type == ClauseType.DATA_PROTECTION:
        hours_m = re.search(r"within\s+(\d{1,3})\s+hours", lower)
        if hours_m:
            hrs = int(hours_m.group(1))
            fields["breach_notice_hours"] = hrs
            details.append(
                ExtractedField(
                    name="breach_notice_hours",
                    value=f"{hrs} hours",
                    normalized_value=hrs,
                    unit="hours",
                )
            )

    return fields, details


def classify_and_extract_clauses(clauses: List[Clause]) -> List[Clause]:
    """Run clause classification and field extraction in place and return updated clauses."""
    enriched: List[Clause] = []
    for clause in clauses:
        ctype, conf, ambig = classify_clause(clause)
        updated = clause.model_copy(
            update={"clause_type": ctype, "confidence": conf, "ambiguous": ambig}
        )
        fields, details = extract_fields(updated)
        updated = updated.model_copy(
            update={"extracted_fields": fields, "field_details": details}
        )
        enriched.append(updated)
    return enriched
