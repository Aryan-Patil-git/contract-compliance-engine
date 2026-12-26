"""Golden-set regression check for CI."""

from __future__ import annotations

import json
from pathlib import Path

from contract_engine.pipeline import ContractCompliancePipeline


def run_golden_regression() -> bool:
    root = Path(__file__).resolve().parent.parent
    golden_path = root / "evals" / "golden_set.jsonl"
    benchmarks_dir = root / "benchmarks"
    pipeline = ContractCompliancePipeline()

    for line in golden_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        res = pipeline.review(
            document_path=benchmarks_dir / case["document_path"],
            contract_id=case["contract_id"],
            system_id="B7",
        )
        assert res.must_escalate == case["expected"]["must_escalate"], (
            f"Escalation mismatch on {case['case_id']}"
        )
        pred_rules = {f.rule_id for f in res.policy_findings}
        for gf in case["expected"]["policy_findings"]:
            assert gf["rule_id"] in pred_rules, (
                f"Missed policy rule {gf['rule_id']} on {case['case_id']}"
            )
    return True


if __name__ == "__main__":
    assert run_golden_regression()
    print("Golden regression suite PASSED.")
