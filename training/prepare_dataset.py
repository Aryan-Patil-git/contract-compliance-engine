"""Prepare SFT instruction-tuning JSONL datasets strictly from train/dev splits (zero test leakage)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from contract_engine.ingestion import ingest_document
from contract_engine.segmentation import segment_clauses_hierarchical

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"
OUT_DIR = Path(__file__).resolve().parent / "data"

SYSTEM_PROMPT = (
    "You are a contract clause classifier and structured field extractor. "
    "Given a contract clause, output JSON with keys: clause_type, extracted_fields."
)


def build_sft_datasets() -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_contracts = {
        json.loads(line)["contract_id"]
        for line in (BENCHMARKS_DIR / "datasets" / "test" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    counts: Dict[str, int] = {}
    for split in ("train", "dev"):
        cases = [
            json.loads(line)
            for line in (BENCHMARKS_DIR / "datasets" / split / "cases.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        examples: List[Dict[str, Any]] = []
        for case in cases:
            cid = case["contract_id"]
            assert cid not in test_contracts, f"Leakage detected: {cid} is in sealed test split!"
            doc = ingest_document(BENCHMARKS_DIR / case["document_path"], contract_id=cid)
            clauses = {c.section_no: c for c in segment_clauses_hierarchical(doc)}
            for gc in case["expected"]["clauses"]:
                clause = clauses.get(gc["section_no"])
                if clause is None:
                    continue
                target_json = {
                    "clause_type": gc["clause_type"],
                    "extracted_fields": gc.get("expected_fields", {}),
                }
                examples.append(
                    {
                        "contract_id": cid,
                        "section_no": gc["section_no"],
                        "clause_type": gc["clause_type"],
                        "text": clause.text,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"Section {clause.section_no}:\n{clause.text}"},
                            {"role": "assistant", "content": json.dumps(target_json)},
                        ],
                    }
                )
        out_path = OUT_DIR / f"sft_{split}.jsonl"
        out_path.write_text("\n".join(json.dumps(e) for e in examples) + "\n", encoding="utf-8")
        counts[split] = len(examples)

    manifest = {
        "dataset_version": "contract-sft-v1",
        "counts": counts,
        "sealed_test_contracts_excluded": sorted(test_contracts),
        "train_hash": hashlib.sha256((OUT_DIR / "sft_train.jsonl").read_bytes()).hexdigest()[:16],
        "dev_hash": hashlib.sha256((OUT_DIR / "sft_dev.jsonl").read_bytes()).hexdigest()[:16],
    }
    (OUT_DIR / "sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = build_sft_datasets()
    print(json.dumps(info, indent=2))
