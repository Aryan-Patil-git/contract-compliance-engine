"""Baseline runner evaluating B0..B7 on a given contract benchmark split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from contract_engine.ingestion import ingest_document
from contract_engine.pipeline import ContractCompliancePipeline, SystemVariant
from benchmarks.metrics.clause_classification import compute_classification_metrics
from benchmarks.metrics.extraction import field_exact_match
from benchmarks.metrics.parsing import offset_validity_rate, page_assignment_accuracy, section_number_accuracy
from benchmarks.metrics.performance import compute_latency_metrics
from benchmarks.metrics.policy import compute_policy_metrics
from benchmarks.metrics.redlines import compute_redline_metrics
from benchmarks.metrics.references import compute_reference_metrics


def load_split_cases(datasets_dir: Path, split: str) -> List[Dict[str, Any]]:
    path = datasets_dir / split / "cases.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_system(
    benchmarks_dir: Path,
    split: str,
    system_id: SystemVariant,
) -> Dict[str, Any]:
    cases = load_split_cases(benchmarks_dir / "datasets", split)
    pipeline = ContractCompliancePipeline()

    y_true_cls: List[str] = []
    y_pred_cls: List[str] = []
    pred_fields_list: List[Dict[str, Any]] = []
    gold_fields_list: List[Dict[str, Any]] = []
    all_pred_refs: List[Dict[str, Any]] = []
    all_gold_refs: List[Dict[str, Any]] = []
    policy_cases: List[Dict[str, Any]] = []
    all_redlines: List[Dict[str, Any]] = []
    latencies: List[float] = []
    offset_rates: List[float] = []
    sec_accs: List[float] = []
    page_accs: List[float] = []
    schema_valid = 0

    for case in cases:
        doc_path = benchmarks_dir / case["document_path"]
        doc = ingest_document(doc_path, contract_id=case["contract_id"])
        res = pipeline.review(
            document_path=doc_path,
            contract_id=case["contract_id"],
            system_id=system_id,
        )
        # Validate Pydantic round-trip
        res.model_validate(res.model_dump())
        schema_valid += 1
        latencies.append(res.latency_ms)

        # Offset validity
        spans = [(c.start_offset, c.end_offset, c.text) for c in res.clauses]
        offset_rates.append(offset_validity_rate(doc.canonical_text, spans))

        pred_by_sec = {c.section_no: c for c in res.clauses}
        gold_clauses = case["expected"]["clauses"]
        sec_accs.append(
            section_number_accuracy(
                [c.section_no for c in res.clauses],
                [gc["section_no"] for gc in gold_clauses],
            )
        )
        page_accs.append(
            page_assignment_accuracy(
                {c.section_no: c.page_number for c in res.clauses},
                {gc["section_no"]: gc["page_number"] for gc in gold_clauses},
            )
        )

        for gc in gold_clauses:
            sec = gc["section_no"]
            y_true_cls.append(gc["clause_type"])
            pc = pred_by_sec.get(sec)
            y_pred_cls.append(pc.clause_type.value if pc else "missing")
            if gc.get("expected_fields"):
                gold_fields_list.append(gc["expected_fields"])
                pred_fields_list.append(pc.extracted_fields if pc else {})

        all_pred_refs.extend([r.model_dump(mode="json") for r in res.references])
        all_gold_refs.extend(case["expected"]["references"])

        policy_cases.append(
            {
                "pred_findings": [f.model_dump(mode="json") for f in res.policy_findings],
                "gold_findings": case["expected"]["policy_findings"],
                "pred_escalate": res.must_escalate,
                "gold_escalate": case["expected"]["must_escalate"],
            }
        )
        all_redlines.extend([r.model_dump(mode="json") for r in res.redlines])

    cls_metrics = compute_classification_metrics(y_true_cls, y_pred_cls)
    ext_metrics = field_exact_match(pred_fields_list, gold_fields_list)
    ref_metrics = compute_reference_metrics(all_pred_refs, all_gold_refs) if system_id not in ("B0", "B1") else None
    pol_metrics = compute_policy_metrics(policy_cases) if system_id != "B1" else None
    red_metrics = compute_redline_metrics(all_redlines) if system_id in ("B6", "B7") else None
    perf_metrics = compute_latency_metrics(latencies)

    return {
        "system_id": system_id,
        "split": split,
        "case_count": len(cases),
        "schema_validity_rate": round(schema_valid / max(len(cases), 1), 4),
        "parsing": {
            "offset_validity_rate": round(sum(offset_rates) / max(len(offset_rates), 1), 4),
            "section_number_accuracy": round(sum(sec_accs) / max(len(sec_accs), 1), 4),
            "page_assignment_accuracy": round(sum(page_accs) / max(len(page_accs), 1), 4),
        },
        "classification": cls_metrics,
        "extraction": ext_metrics,
        "references": ref_metrics,
        "policy": pol_metrics,
        "redlines": red_metrics,
        "performance": perf_metrics,
    }
