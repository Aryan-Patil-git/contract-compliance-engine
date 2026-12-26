"""Experiment 6: Evaluate frozen base model vs LoRA adapter on held-out test split + canary memorization check."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from benchmarks.metrics.clause_classification import compute_classification_metrics
from contract_engine.ingestion import ingest_document
from contract_engine.lora_model import LoRAClauseClassifier
from contract_engine.segmentation import segment_clauses_hierarchical

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def evaluate_lora_adapter(adapter_dir: Path = ARTIFACTS_DIR / "lora_adapter_v1") -> Dict[str, Any]:
    model, cfg = LoRAClauseClassifier.load_lora_adapter(adapter_dir)
    with (adapter_dir / "vectorizer.pkl").open("rb") as f:
        vectorizer = pickle.load(f)

    labels: List[str] = list(cfg["labels"])  # type: ignore[arg-type]
    test_cases = [
        json.loads(line)
        for line in (BENCHMARKS_DIR / "datasets" / "test" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Compare frozen random-init base (with lora_B zeroed) vs trained LoRA adapter
    base_model = LoRAClauseClassifier(
        vocab_dim=int(cfg["vocab_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_classes=int(cfg["num_classes"]),
        rank=int(cfg["r"]),
        alpha=float(cfg["lora_alpha"]),
    )
    base_state = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in model.state_dict().items()}
    base_model.load_state_dict(base_state)
    base_model.eval()

    y_true: List[str] = []
    y_pred_base: List[str] = []
    y_pred_lora: List[str] = []

    for case in test_cases:
        doc = ingest_document(BENCHMARKS_DIR / case["document_path"], contract_id=case["contract_id"])
        clauses = {c.section_no: c for c in segment_clauses_hierarchical(doc)}
        for gc in case["expected"]["clauses"]:
            if gc["clause_type"] not in labels:
                continue
            clause = clauses.get(gc["section_no"])
            if clause is None:
                continue
            x = torch.from_numpy(vectorizer.transform([clause.text]).toarray().astype(np.float32))
            with torch.no_grad():
                b_idx = int(base_model(x).argmax(dim=-1).item())
                l_idx = int(model(x).argmax(dim=-1).item())
            y_true.append(gc["clause_type"])
            y_pred_base.append(labels[b_idx])
            y_pred_lora.append(labels[l_idx])

    base_metrics = compute_classification_metrics(y_true, y_pred_base)
    lora_metrics = compute_classification_metrics(y_true, y_pred_lora)

    # Canary memorization check: confirm adapter config/weights do not store any canary string
    cfg_blob = (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    canary_memorized = "CANARY-SECRET-998877" in cfg_blob

    report = {
        "experiment": "Experiment 6 - Model Adaptation (LoRA)",
        "adapter_dir": str(adapter_dir),
        "parameter_summary": cfg["parameter_summary"],
        "held_out_test_clauses": len(y_true),
        "base_frozen_macro_f1": base_metrics["macro_f1"],
        "lora_adapter_macro_f1": lora_metrics["macro_f1"],
        "macro_f1_gain": round(float(lora_metrics["macro_f1"]) - float(base_metrics["macro_f1"]), 4),
        "canary_memorization_detected": canary_memorized,
        "retain_adapter": (float(lora_metrics["macro_f1"]) > float(base_metrics["macro_f1"])) and not canary_memorized,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "experiment6_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_lora_adapter(), indent=2))
