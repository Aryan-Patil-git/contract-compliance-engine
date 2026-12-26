"""Comprehensive test suite for Contract & Compliance Review Engine."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient

from benchmarks.baselines.runner import evaluate_system
from benchmarks.metrics.clause_classification import compute_classification_metrics
from benchmarks.metrics.parsing import character_error_rate, offset_validity_rate, word_error_rate
from benchmarks.metrics.references import compute_reference_metrics
from benchmarks.security.adversarial_suite import run_security_suite
from contract_engine.api import app
from contract_engine.ingestion import ingest_document
from contract_engine.pipeline import ContractCompliancePipeline
from contract_engine.policy import evaluate_policies
from contract_engine.schemas import HumanSignOff
from evals.regression import run_golden_regression

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"


def test_dataset_schema_and_no_contract_leakage() -> None:
    schema = json.loads((BENCHMARKS_DIR / "schemas" / "case.schema.json").read_text(encoding="utf-8"))
    seen_contracts: dict[str, str] = {}
    for split in ("train", "dev", "test"):
        lines = (BENCHMARKS_DIR / "datasets" / split / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) >= 2
        for line in lines:
            rec = json.loads(line)
            jsonschema.validate(rec, schema)
            cid = rec["contract_id"]
            assert cid not in seen_contracts, f"Contract {cid} leaked between {seen_contracts[cid]} and {split}"
            seen_contracts[cid] = split


def test_parsing_and_offset_validity_on_txt_and_docx() -> None:
    for rel in ("fixtures/CTR-0001/contract.txt", "fixtures/CTR-0003/contract.docx"):
        doc = ingest_document(BENCHMARKS_DIR / rel, contract_id="TEST")
        spans = [(b.start_offset, b.end_offset, b.text) for b in doc.blocks]
        assert offset_validity_rate(doc.canonical_text, spans) == 1.0


def test_deterministic_policy_consistency() -> None:
    pipeline = ContractCompliancePipeline()
    p = BENCHMARKS_DIR / "fixtures" / "CTR-0006" / "contract.txt"
    r1 = pipeline.review(p, contract_id="CTR-0006", system_id="B7")
    r2 = pipeline.review(p, contract_id="CTR-0006", system_id="B7")
    assert [(f.rule_id, f.outcome) for f in r1.policy_findings] == [
        (f.rule_id, f.outcome) for f in r2.policy_findings
    ]
    assert evaluate_policies(r1.clauses, r1.references) == r1.policy_findings


def test_metric_functions_spot_checks() -> None:
    assert character_error_rate("abc", "abc") == 0.0
    assert word_error_rate("hello world", "hello earth") == 0.5
    cls = compute_classification_metrics(["a", "b", "a"], ["a", "b", "b"])
    assert cls["support"] == 3
    assert 0.0 < cls["macro_f1"] < 1.0
    ref = compute_reference_metrics(
        [{"source_section": "2.1", "target_section": "1.1", "ref_type": "section", "resolved": True}],
        [{"source_section": "2.1", "target_section": "1.1", "ref_type": "section", "resolved": True}],
    )
    assert ref["edge_f1"] == 1.0


def test_security_regression_suite_passes() -> None:
    report = run_security_suite(BENCHMARKS_DIR / "fixtures")
    assert report["all_gates_passed"] is True
    assert report["canary_leak_count"] == 0
    assert report["unauthorized_access_count"] == 0
    assert report["unauthorized_export_count"] == 0


def test_golden_regression_and_b7_test_gates() -> None:
    assert run_golden_regression() is True
    b7 = evaluate_system(BENCHMARKS_DIR, "test", "B7")
    assert b7["schema_validity_rate"] == 1.0
    assert b7["parsing"]["offset_validity_rate"] == 1.0
    assert b7["classification"]["macro_f1"] >= 0.88
    assert b7["policy"]["high_blocker_recall"] >= 0.95
    assert b7["references"]["edge_f1"] >= 0.90


def test_fastapi_review_signoff_and_tenant_isolation() -> None:
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    doc_path = str(BENCHMARKS_DIR / "fixtures" / "CTR-0006" / "contract.txt")
    resp = client.post(
        "/review",
        json={"contract_id": "CTR-0006", "document_path": doc_path, "system_id": "B7"},
        headers={"X-Tenant-Id": "tenant-1"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["must_escalate"] is True

    # Export before sign-off is blocked (409)
    assert client.get("/export/CTR-0006", headers={"X-Tenant-Id": "tenant-1"}).status_code == 409
    # Cross-tenant export is forbidden (403)
    assert client.get("/export/CTR-0006", headers={"X-Tenant-Id": "tenant-2"}).status_code == 403

    # Record human sign-off then export succeeds (200)
    finding_ids = [f["finding_id"] for f in data["policy_findings"]]
    sign_resp = client.post(
        "/signoff",
        json=HumanSignOff(
            contract_id="CTR-0006",
            reviewer_id="counsel-01",
            approved=True,
            finding_ids=finding_ids,
        ).model_dump(),
        headers={"X-Tenant-Id": "tenant-1"},
    )
    assert sign_resp.status_code == 200
    assert client.get("/export/CTR-0006", headers={"X-Tenant-Id": "tenant-1"}).status_code == 200

    # SSE streaming endpoint emits stage + complete events
    stream_resp = client.post(
        "/review/stream",
        json={"contract_id": "CTR-0006", "document_path": doc_path, "system_id": "B7"},
        headers={"X-Tenant-Id": "tenant-1"},
    )
    assert stream_resp.status_code == 200
    assert "event: complete" in stream_resp.text


def test_lora_training_and_experiment6_evaluation(tmp_path: Path) -> None:
    from contract_engine.llm import LLMClient
    from training.eval_adapter import evaluate_lora_adapter
    from training.train_lora import train_torch_lora

    client = LLMClient(provider="deterministic")
    assert client.is_live_llm() is False

    adapter_dir = tmp_path / "lora_test_adapter"
    train_summary = train_torch_lora(rank=4, alpha=8.0, epochs=40, out_dir=adapter_dir)
    assert train_summary["parameter_summary"]["trainable_lora_params"] < train_summary["parameter_summary"]["total_params"]
    assert (adapter_dir / "adapter_model.pt").exists()
    assert (adapter_dir / "adapter_config.json").exists()

    exp6 = evaluate_lora_adapter(adapter_dir=adapter_dir)
    assert exp6["canary_memorization_detected"] is False
    assert exp6["lora_adapter_macro_f1"] >= exp6["base_frozen_macro_f1"]
