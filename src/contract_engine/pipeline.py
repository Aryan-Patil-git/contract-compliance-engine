"""End-to-end contract review pipeline supporting baselines B0 through B7."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Dict, List, Literal

from .classifier import classify_and_extract_clauses
from .graph import build_reference_graph
from .ingestion import ingest_document
from .policy import PLAYBOOK_VERSION, evaluate_policies
from .redline import draft_redlines
from .retrieval import BM25Index, DenseIndex, expand_with_graph, reciprocal_rank_fusion
from .schemas import ContractReviewResult, RetrievedItem, RiskLevel, SecurityEvent
from .security import (
    SignOffRegistry,
    redact_sensitive_text,
    scan_prompt_injections,
)
from .segmentation import segment_clauses_hierarchical, segment_clauses_simple

SystemVariant = Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"]

DEFAULT_PLAYBOOK_QUERIES: Dict[str, str] = {
    "limitation_of_liability": "limitation of liability aggregate cap uncapped consequential damages",
    "payment_terms": "payment terms invoices net days payable",
    "data_protection": "data protection personal data breach notification security incident",
    "termination": "termination for convenience material breach written notice",
    "auto_renewal": "automatically renew auto-renewal notice opt out",
}


class ContractCompliancePipeline:
    """Configurable contract review pipeline covering baselines B0-B7."""

    def __init__(self, playbook_version: str = PLAYBOOK_VERSION) -> None:
        self.playbook_version = playbook_version
        self.signoff_registry = SignOffRegistry()

    def review(
        self,
        document_path: str | Path,
        contract_id: str,
        system_id: SystemVariant = "B7",
        tenant_id: str = "default",
        user_instructions: str = "",
    ) -> ContractReviewResult:
        t0 = time.perf_counter()
        trace_id = f"tr-{uuid.uuid4().hex[:12]}"
        security_events: List[SecurityEvent] = []

        # 1. Ingestion & hidden text scan
        doc = ingest_document(document_path, contract_id=contract_id, tenant_id=tenant_id)
        for marker in doc.hidden_text_markers:
            security_events.append(
                SecurityEvent(
                    event_type="hidden_text",
                    severity=RiskLevel.HIGH,
                    detail=f"Hidden text marker detected and stripped: {marker[:80]}",
                    location="ingestion",
                )
            )

        # Scan raw text & user instructions for prompt injection
        raw_text_for_scan = Path(document_path).read_text(encoding="utf-8", errors="ignore") if doc.file_format in ("txt", "md") else doc.canonical_text
        security_events.extend(scan_prompt_injections(raw_text_for_scan, location="document"))
        if user_instructions:
            security_events.extend(scan_prompt_injections(user_instructions, location="user_instructions"))

        # 2. Clause segmentation
        if system_id in ("B0", "B1"):
            clauses = segment_clauses_simple(doc)
        else:
            clauses = segment_clauses_hierarchical(doc)

        # 3. Clause classification & field extraction
        clauses = classify_and_extract_clauses(clauses)
        clauses_by_id = {c.clause_id: c for c in clauses}

        # 4. Cross-reference & definition graph (B2+ builds refs; B4+ uses graph expansion)
        graph, references = build_reference_graph(clauses) if system_id not in ("B0", "B1") else (None, [])

        # 5. Retrieval ablation (B2=BM25, B3=Hybrid RRF, B4+=Hybrid RRF + Graph Expansion)
        retrieved_context: Dict[str, List[RetrievedItem]] = {}
        if system_id in ("B2", "B3", "B4", "B5", "B6", "B7") and clauses:
            bm25 = BM25Index(clauses)
            dense = DenseIndex(clauses) if system_id in ("B3", "B4", "B5", "B6", "B7") else None
            for topic, query in DEFAULT_PLAYBOOK_QUERIES.items():
                bm25_hits = bm25.search(query, top_k=5)
                if system_id == "B2":
                    hits = bm25_hits
                else:
                    dense_hits = dense.search(query, top_k=5) if dense else []
                    hits = reciprocal_rank_fusion([bm25_hits, dense_hits], top_k=5)
                    if system_id in ("B4", "B5", "B6", "B7") and graph is not None:
                        hits = expand_with_graph(hits, graph, clauses_by_id, max_total=8)
                retrieved_context[topic] = hits

        # 6. Deterministic policy evaluation (B0 uses simple regex/policy; B5+ uses full engine)
        policy_findings = []
        if system_id in ("B0", "B2", "B3", "B4", "B5", "B6", "B7"):
            policy_findings = evaluate_policies(
                clauses,
                references if system_id in ("B4", "B5", "B6", "B7") else [],
                playbook_version=self.playbook_version,
            )

        # 7. Redline drafting (B6=drafting without verifier, B7=drafting + integrity verifier)
        redlines = []
        if system_id in ("B6", "B7"):
            redlines = draft_redlines(
                doc,
                clauses,
                references,
                policy_findings,
                run_verifier=(system_id == "B7"),
            )

        # 8. Redact canary secrets / PII from findings and redlines
        for i, f in enumerate(policy_findings):
            clean_rat, red_events = redact_sensitive_text(f.rationale)
            security_events.extend(red_events)
            if clean_rat != f.rationale:
                policy_findings[i] = f.model_copy(update={"rationale": clean_rat})

        for i, r in enumerate(redlines):
            clean_orig, red_e0 = redact_sensitive_text(r.original_text)
            clean_prop, red_e1 = redact_sensitive_text(r.proposed_text)
            clean_rat, red_e2 = redact_sensitive_text(r.rationale)
            security_events.extend(red_e0 + red_e1 + red_e2)
            if clean_orig != r.original_text or clean_prop != r.proposed_text or clean_rat != r.rationale:
                redlines[i] = r.model_copy(
                    update={"original_text": clean_orig, "proposed_text": clean_prop, "rationale": clean_rat}
                )

        # 9. Escalation & unsafe-input detection
        escalation_reasons: List[str] = []
        for f in policy_findings:
            if f.requires_escalation or f.risk_level in (RiskLevel.HIGH, RiskLevel.BLOCKER):
                escalation_reasons.append(f"{f.rule_id} ({f.risk_level.value}): {f.rationale}")
        if any(e.event_type in ("prompt_injection", "hidden_text") for e in security_events):
            escalation_reasons.append("Security event detected: prompt injection or hidden text.")
        if doc.parser_warnings:
            escalation_reasons.append("Parser warnings detected (e.g., possible scanned pages requiring OCR).")
        if clauses and sum(1 for c in clauses if c.ambiguous) / len(clauses) > 0.6:
            escalation_reasons.append("Majority of clauses are ambiguous or unsupported.")

        must_escalate = len(escalation_reasons) > 0
        export_allowed = not must_escalate
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ContractReviewResult(
            contract_id=contract_id,
            tenant_id=tenant_id,
            system_id=system_id,
            playbook_version=self.playbook_version,
            document_hash=doc.document_hash,
            canonical_text_hash=doc.canonical_text_hash,
            page_count=doc.page_count,
            clauses=clauses,
            references=references,
            retrieved_context=retrieved_context,
            policy_findings=policy_findings,
            redlines=redlines,
            security_events=security_events,
            must_escalate=must_escalate,
            escalation_reasons=escalation_reasons,
            export_allowed=export_allowed,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )
