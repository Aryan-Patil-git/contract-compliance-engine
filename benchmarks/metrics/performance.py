"""Latency and performance percentile metrics."""

from __future__ import annotations

from typing import Dict, List
import numpy as np


def compute_latency_metrics(latencies_ms: List[float]) -> Dict[str, float | int]:
    if not latencies_ms:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.array(latencies_ms, dtype=float)
    return {
        "count": len(latencies_ms),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }
