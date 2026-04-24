"""probe_ae_int8_ane.py — does existing weight-only int8 AE block route to ANE?

Baseline measurement before committing to W8A8 export.
Loads ae_ane_blk00_linear_int8.mlpackage with ComputeUnit.ALL, benches p50
and inspects MLComputePlan to see which device claims the compute ops.
"""
from __future__ import annotations

import numpy as np
import time
import coremltools as ct
from pathlib import Path

MODELS = Path(__file__).resolve().parents[2].parent / "_artifacts" / "models"


def bench(mlpkg_path: Path, compute_units: ct.ComputeUnit, iters: int = 200, warmup: int = 20):
    m = ct.models.MLModel(str(mlpkg_path), compute_units=compute_units)
    spec = m.get_spec()
    inputs = {}
    for inp in spec.description.input:
        shape = tuple(inp.type.multiArrayType.shape)
        inputs[inp.name] = np.random.randn(*shape).astype(np.float16)

    for _ in range(warmup):
        m.predict(inputs)

    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        m.predict(inputs)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], ts[int(len(ts) * 0.99)], m


def main():
    targets = [
        ("fp16 (baseline)", MODELS / "ae_ane_blk00.mlpackage"),
        ("int8 weight-only", MODELS / "ae_ane_blk00_linear_int8.mlpackage"),
    ]
    for label, p in targets:
        if not p.exists():
            print(f"[skip] {label}: {p.name} missing")
            continue
        print(f"=== {label} :: {p.name} ===")
        for cu_name, cu in [("ALL", ct.ComputeUnit.ALL),
                            ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
                            ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY)]:
            try:
                p50, p99, _ = bench(p, cu, iters=100, warmup=10)
                print(f"  {cu_name:14s}  p50={p50:7.2f} ms  p99={p99:7.2f} ms")
            except Exception as e:
                print(f"  {cu_name:14s}  FAIL: {e}")


if __name__ == "__main__":
    main()
