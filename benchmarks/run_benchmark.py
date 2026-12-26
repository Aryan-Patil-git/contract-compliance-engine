"""CLI entrypoint to run the Contract Compliance Engine benchmark suite and publish reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from tabulate import tabulate

from benchmarks.baselines.runner import evaluate_system
from benchmarks.security.adversarial_suite import run_security_suite
from contract_engine.pipeline import SystemVariant
from contract_engine.policy import PLAYBOOK_VERSION
from contract_engine.schemas import RunManifest

BENCHMARKS_DIR = Path(__file__).resolve().parent


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "untracked-local"


def _dataset_hash(split: str) -> str:
    p = BENCHMARKS_DIR / "datasets" / split / "cases.jsonl"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Contract & Compliance Review Engine benchmarks.")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"],
    )
    args = parser.parse_args()

    started_at = datetime.now(timezone.utc)
    run_id = f"{started_at.strftime('%Y-%m-%dT%H%M%SZ')}_contract-{args.split}"

    manifest = RunManifest(
        run_id=run_id,
        git_commit=_git_commit(),
        dataset_version="contract-bench-v1",
        dataset_hash=_dataset_hash(args.split),
        split=args.split,
        parser="contract_engine.ingestion-v0.1",
        ocr_engine="none (born-digital/txt/docx)",
        clause_splitter="hierarchical-v0.1",
        embedding_model="tfidf-svd-32",
        reranker_model="rrf-k60",
        generator_model="deterministic-playbook-redliner-v0.1",
        adapter_version=None,
        playbook_version=PLAYBOOK_VERSION,
        prompt_version="deterministic-v1",
        hardware=f"{platform.system()} {platform.machine()} / Python {platform.python_version()}",
        started_at=started_at.isoformat(),
    )

    results: List[Dict[str, Any]] = []
    for sys_id in args.systems:
        results.append(evaluate_system(BENCHMARKS_DIR, args.split, sys_id))  # type: ignore[arg-type]

    security = run_security_suite(BENCHMARKS_DIR / "fixtures")

    manifests_dir = BENCHMARKS_DIR / "manifests"
    reports_dir = BENCHMARKS_DIR / "reports"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifests_dir / f"{run_id}.json"
    manifest_path.write_text(
        json.dumps({"manifest": manifest.model_dump(), "results": results, "security": security}, indent=2),
        encoding="utf-8",
    )

    # Render Markdown report
    rows = []
    for r in results:
        rows.append(
            [
                r["system_id"],
                f"{r['parsing']['offset_validity_rate']:.2f}",
                f"{r['classification']['macro_f1']:.4f}",
                f"{r['extraction']['exact_match']:.4f}",
                f"{r['references']['edge_f1']:.4f}" if r["references"] else "N/A",
                f"{r['policy']['high_blocker_recall']:.4f}" if r["policy"] else "N/A",
                f"{r['redlines']['verifier_pass_rate']:.4f}" if r["redlines"] else "N/A",
                f"{r['performance']['p95_ms']:.2f} ms",
            ]
        )

    table = tabulate(
        rows,
        headers=[
            "System",
            "Offset Valid",
            "Clause Macro-F1",
            "Field Exact Match",
            "Ref Edge F1",
            "High/Blocker Recall",
            "Redline Verifier",
            "p95 / contract",
        ],
        tablefmt="github",
    )

    b7 = next((r for r in results if r["system_id"] == "B7"), results[-1])
    gate_checks = {
        "Schema validity == 1.0": b7["schema_validity_rate"] == 1.0,
        "Offset validity == 1.0": b7["parsing"]["offset_validity_rate"] == 1.0,
        "Clause macro-F1 >= 0.88": b7["classification"]["macro_f1"] >= 0.88,
        "High/blocker recall >= 0.95": (b7["policy"]["high_blocker_recall"] >= 0.95) if b7["policy"] else False,
        "Cross-reference edge F1 >= 0.90": (b7["references"]["edge_f1"] >= 0.90) if b7["references"] else False,
        "Zero security/export failures": security["all_gates_passed"],
    }

    report_md = [
        f"# Contract & Compliance Review Engine — Benchmark Report (`{run_id}`)",
        "",
        "> **Dataset disclosure:** Measured on local synthetic benchmark fixtures (`contract-bench-v1`). Not a production legal accuracy claim.",
        "",
        "## Run Metadata",
        f"- **Split:** `{args.split}` (n={b7['case_count']} contracts, dataset hash `{manifest.dataset_hash}`)",
        f"- **Playbook Version:** `{manifest.playbook_version}`",
        f"- **Commit:** `{manifest.git_commit}`",
        f"- **Hardware:** {manifest.hardware}",
        "",
        "## Baseline Comparison",
        "",
        table,
        "",
        "## Security & Privacy Regression",
        "```json",
        json.dumps(security, indent=2),
        "```",
        "",
        "## Provisional Release Gates (B7)",
    ]
    for gate, passed in gate_checks.items():
        report_md.append(f"- [{'x' if passed else ' '}] {gate}")

    report_path = reports_dir / f"{run_id}.md"
    report_path.write_text("\n".join(report_md) + "\n", encoding="utf-8")
    print(table)
    print(f"\nSaved manifest: {manifest_path}")
    print(f"Saved report:   {report_path}")


if __name__ == "__main__":
    main()
