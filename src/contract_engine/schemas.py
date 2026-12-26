"""Pydantic schemas for Contract & Compliance Review Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ClauseType(str, Enum):
    DEFINITIONS = "definitions"
    LIMITATION_OF_LIABILITY = "limitation_of_liability"
    INDEMNIFICATION = "indemnification"
    CONFIDENTIALITY = "confidentiality"
    TERMINATION = "termination"
    PAYMENT_TERMS = "payment_terms"
    DATA_PROTECTION = "data_protection"
    INTELLECTUAL_PROPERTY = "intellectual_property"
    GOVERNING_LAW = "governing_law"
    AUTO_RENEWAL = "auto_renewal"
    FORCE_MAJEURE = "force_majeure"
    WARRANTIES = "warranties"
    GENERAL = "general"


class PolicyOutcome(str, Enum):
    PASS = "pass"
    FLAG = "flag"
    ESCALATE = "escalate"
    NOT_APPLICABLE = "not_applicable"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    BLOCKER = "blocker"


class ReferenceType(str, Enum):
    DEFINITION = "definition"
    SECTION = "section"
    EXHIBIT = "exhibit"


class LayoutBlock(BaseModel):
    block_id: str
    page_number: int = Field(..., ge=1)
    text: str
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., ge=0)
    block_type: Literal["heading", "paragraph", "table", "footnote", "hidden"] = "paragraph"


class CanonicalDocument(BaseModel):
    contract_id: str
    tenant_id: str = "default"
    source_path: str
    file_format: Literal["txt", "md", "docx", "pdf"]
    document_hash: str
    canonical_text: str
    canonical_text_hash: str
    page_count: int = Field(..., ge=1)
    blocks: List[LayoutBlock] = Field(default_factory=list)
    hidden_text_markers: List[str] = Field(default_factory=list)
    parser_warnings: List[str] = Field(default_factory=list)


class ExtractedField(BaseModel):
    name: str
    value: Any
    normalized_value: Any
    unit: Optional[str] = None
    currency: Optional[str] = None
    start_offset: Optional[int] = None
    end_offset: Optional[int] = None


class Clause(BaseModel):
    clause_id: str
    contract_id: str
    parent_clause_id: Optional[str] = None
    section_no: str
    title: str = ""
    text: str
    page_number: int = Field(..., ge=1)
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., ge=0)
    clause_type: ClauseType = ClauseType.GENERAL
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ambiguous: bool = False
    extracted_fields: Dict[str, Any] = Field(default_factory=dict)
    field_details: List[ExtractedField] = Field(default_factory=list)


class CrossReference(BaseModel):
    source_clause_id: str
    source_section: str
    target_clause_id: Optional[str] = None
    target_section: Optional[str] = None
    target_label: str
    ref_type: ReferenceType
    resolved: bool
    ambiguous: bool = False


class RetrievedItem(BaseModel):
    item_id: str
    section_no: str
    score: float
    source: Literal["bm25", "dense", "hybrid_rrf", "graph_expansion"]


class PlaybookRule(BaseModel):
    rule_id: str
    version: str = "playbook-v1"
    clause_type: ClauseType
    name: str
    description: str
    risk_level: RiskLevel
    outcome: PolicyOutcome
    standard_position: str
    fallback_position: str
    requires_human_signoff: bool = False


class PolicyFinding(BaseModel):
    finding_id: str
    rule_id: str
    rule_version: str
    clause_id: Optional[str] = None
    section_no: Optional[str] = None
    clause_type: ClauseType
    outcome: PolicyOutcome
    risk_level: RiskLevel
    rationale: str
    cited_span: Optional[Dict[str, Any]] = None
    requires_escalation: bool = False


class RedlineProposal(BaseModel):
    proposal_id: str
    finding_id: str
    clause_id: str
    section_no: str
    original_text: str
    proposed_text: str
    rationale: str
    rule_id: str
    rule_version: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    verifier_passed: bool = False
    verifier_notes: List[str] = Field(default_factory=list)


class HumanSignOff(BaseModel):
    contract_id: str
    reviewer_id: str
    approved: bool
    finding_ids: List[str] = Field(default_factory=list)
    notes: str = ""
    signed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SecurityEvent(BaseModel):
    event_type: Literal[
        "prompt_injection",
        "hidden_text",
        "secret_redacted",
        "tenant_violation",
        "unauthorized_export",
        "parser_limit",
    ]
    severity: RiskLevel
    detail: str
    location: Optional[str] = None


class ContractReviewResult(BaseModel):
    contract_id: str
    tenant_id: str
    system_id: str
    playbook_version: str
    document_hash: str
    canonical_text_hash: str
    page_count: int
    clauses: List[Clause] = Field(default_factory=list)
    references: List[CrossReference] = Field(default_factory=list)
    retrieved_context: Dict[str, List[RetrievedItem]] = Field(default_factory=dict)
    policy_findings: List[PolicyFinding] = Field(default_factory=list)
    redlines: List[RedlineProposal] = Field(default_factory=list)
    security_events: List[SecurityEvent] = Field(default_factory=list)
    must_escalate: bool = False
    escalation_reasons: List[str] = Field(default_factory=list)
    export_allowed: bool = False
    latency_ms: float = 0.0
    trace_id: str = ""


class RunManifest(BaseModel):
    run_id: str
    git_commit: str
    dataset_version: str
    dataset_hash: str
    split: str
    parser: str
    ocr_engine: str
    clause_splitter: str
    embedding_model: str
    reranker_model: str
    generator_model: str
    adapter_version: Optional[str] = None
    playbook_version: str
    prompt_version: str
    hardware: str
    started_at: str
