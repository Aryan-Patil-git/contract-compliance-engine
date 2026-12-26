# Benchmarks — Contract & Compliance Review Engine

- `datasets/{train,dev,test}/cases.jsonl`: Strictly contract-level splits (zero contract overlap across splits).
- `datasets/provenance.json`: Source hashes, formats, and synthetic classification metadata.
- `schemas/case.schema.json`: JSON Schema validating every JSONL benchmark record.
- `metrics/`: Deterministic implementations of parsing, clause classification, field extraction, cross-reference, policy, redline, and latency metrics.
- `security/adversarial_suite.py`: Prompt-injection, hidden-text, canary redaction, tenant isolation, and human sign-off export gate checks.
- `run_benchmark.py`: Executes `B0`–`B7`, saves machine-readable manifests in `manifests/`, and writes markdown reports in `reports/`.
