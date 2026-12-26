# Contract & Compliance Review Engine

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
