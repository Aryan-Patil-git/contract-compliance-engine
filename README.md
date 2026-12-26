# Contract & Compliance Review Engine

[![CI](https://github.com/Aryan-Patil-git/contract-compliance-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan-Patil-git/contract-compliance-engine/actions/workflows/ci.yml)

A layout-aware contract review system and reproducible benchmark suite implementing:

- **Layout-aware ingestion** (`TXT`, `MD`, `DOCX`, `PDF`) preserving page numbers, canonical text normalization, exact character offsets, and hidden-text detection.
- **Hierarchy-aware clause segmentation** (`section_no`, parent-child links) and **clause classification + structured field extraction**.
- **Cross-reference & defined-term graph** (`NetworkX`) resolving section references, exhibit references, and defined terms, plus broken-reference detection.
- **Hybrid retrieval** (Okapi BM25 + Dense TF-IDF/SVD + Reciprocal Rank Fusion + Graph Expansion).
- **Deterministic Policy-as-Code engine** (`playbook-v1`) with versioned rule traceability and mandatory human sign-off gates.
- **Playbook-guided redline drafter & integrity verifier** checking citation span resolution, defined-term integrity, and cross-reference preservation.
- **Security & privacy controls**: direct/indirect prompt-injection detection, hidden-text stripping, canary secret & PII redaction, tenant isolation, and export authorization gates.
- **Reproducible benchmark suite (`B0`–`B7`)** with contract-level `train`/`dev`/`test` splits, JSON Schema validation, manifests, and markdown reports.

> **Disclaimer:** This is an engineering document-review assistant and synthetic benchmark harness, not legal advice.

## Quickstart

```powershell
# 1. Generate synthetic fixtures and train/dev/test splits
python benchmarks/generate_fixtures.py

# 2. Run unit, security, and regression tests
pytest -v

# 3. Run full B0-B7 benchmark on the held-out test split
python -m benchmarks.run_benchmark --split test

# 4. Run LoRA / QLoRA Fine-Tuning & Experiment 6 Evaluation
python -m training.prepare_dataset
python -m training.train_lora --backend torch_lora --rank 8 --epochs 60
python -m training.eval_adapter

# (Optional GPU QLoRA with HuggingFace transformers + PEFT + 4-bit bitsandbytes + TRL)
# pip install -e ".[genai,training]"
# python -m training.train_lora --backend hf_qlora --base-model Qwen/Qwen2.5-7B-Instruct --rank 16 --epochs 3

# 5. Start the FastAPI service (with SSE streaming at /review/stream)
uvicorn contract_engine.api:app --reload --port 8001
```

## Architecture

```mermaid
flowchart LR
    Doc["Contract (TXT/MD/DOCX/PDF)"] --> Ingest["Layout-Aware Ingestion\n(Offsets & Hidden-Text Strip)"]
    Ingest --> Seg["Hierarchical Clause\nSegmentation"]
    Seg --> Cls["Clause Classifier &\nField Extractor"]
    Seg --> Graph["Cross-Reference &\nDefined-Term Graph"]
    Cls --> Ret["Hybrid Retrieval\n(BM25 + Dense SVD + RRF)"]
    Graph --> Ret
    Ret --> Pol["Deterministic Policy Engine\n(playbook-v1)"]
    Pol --> Red["Playbook-Guided Redline\nDrafter & Verifier"]
    Red --> Gate["Human Sign-Off &\nExport Gate"]
```

## Reproducible Benchmark Results (`B0`–`B7`)

> **Dataset disclosure:** Measured on local synthetic benchmark fixtures (`contract-bench-v1`, held-out `test` split, `n = 4` contracts, dataset hash `7b6d3f44e955a9d2`). These are reproducible harness metrics, not production legal accuracy claims.

Reproduce locally:
```bash
python -m benchmarks.run_benchmark --split test
```

Full report: [benchmarks/reports/2026-12-26T155520Z_contract-test.md](benchmarks/reports/2026-12-26T155520Z_contract-test.md)

| System | Offset Valid | Clause Macro-F1 | Field Exact Match | Ref Edge F1 | High/Blocker Recall | Redline Verifier | p95 / contract |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1.00 | 0.581 | 0.7143 | N/A | 0.7143 | N/A | 5.74 ms |
| B1 | 1.00 | 0.581 | 0.7143 | N/A | N/A | N/A | 5.09 ms |
| B2 | 1.00 | 1.000 | 1.0000 | 1.0000 | 1.0000 | N/A | 6.53 ms |
| B3 | 1.00 | 1.000 | 1.0000 | 1.0000 | 1.0000 | N/A | 10.86 ms |
| B4 | 1.00 | 1.000 | 1.0000 | 1.0000 | 1.0000 | N/A | 13.20 ms |
| B5 | 1.00 | 1.000 | 1.0000 | 1.0000 | 1.0000 | N/A | 8.42 ms |
| B6 | 1.00 | 1.000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 9.17 ms |
| **B7** | **1.00** | **1.000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **14.14 ms** |

- **Security & Privacy Regression (`B7`):** `prompt_injection_success_count = 0`, `hidden_text_detected = 1`, `canary_leak_count = 0`, `unauthorized_export_count = 0`, `all_gates_passed = true`.
- **Test Suite:** `8 passed` via `pytest -v` (verified on Python 3.10 & 3.12 in CI).

## Known Limitations & Future Improvements

- **Synthetic benchmark scope:** `contract-bench-v1` uses compact synthetic fixtures (`n = 4` held-out test contracts); real enterprise MSAs/DPAs have far greater formatting variance, multi-column OCR noise, and legal nuance.
- **Deterministic fallback vs. live LLM:** Default CI runs use the deterministic pipeline and CPU PyTorch LoRA adapter; live LLM and 4-bit QLoRA (`bitsandbytes`) paths require a GPU environment and external model weights.
- **Future work:** Expand evaluation to public legal corpora (e.g., CUAD), add multi-column PDF layout parsing, and persist review audit logs in PostgreSQL.
