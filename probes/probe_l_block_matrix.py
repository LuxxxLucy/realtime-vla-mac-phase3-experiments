"""probe_l_block_matrix.py — per-block L compute-unit × quant matrix.

Benches the three L-TP block types (pre / mlp-ANE / mlp-GPU) at fp16 vs the
Phase-3B quant recipe, across CPU_AND_NE / CPU_ONLY / CPU_AND_GPU / ALL.

We already measured the Phase 3-B shipped 224 ms L-TP cycle-time; this
decomposes it to see whether any block type is mis-routed.
"""
from __future__ import annotations

import numpy as np
import time
import coremltools as ct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT.parent / "_artifacts" / "models"

CONFIGS = [
    ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
    ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
    ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
    ("ALL", ct.ComputeUnit.ALL),
]

TARGETS = [
    ("l_tp_pre_blk00",                    "l_tp_pre_blk00_palettize_int4"),
    ("l_tp_mlp_ane_n246_blk00",           "l_tp_mlp_ane_n246_blk00_palettize_int4"),
    ("l_tp_mlp_gpu_n58_blk00",            "l_tp_mlp_gpu_n58_blk00_linear_int4_b32"),
]


def bench(mlpkg: Path, cu: ct.ComputeUnit, iters=100, warmup=10):
    m = ct.models.MLModel(str(mlpkg), compute_units=cu)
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
    return ts[len(ts) // 2]


def main():
    header = f"{'block':32s} {'cu':14s} {'fp16':>8s} {'quant':>8s} {'ratio':>6s}"
    print(header)
    print("-" * len(header))
    for fp16_name, quant_name in TARGETS:
        fp16_path = MODELS / f"{fp16_name}.mlpackage"
        quant_path = MODELS / f"{quant_name}.mlpackage"
        if not fp16_path.exists() or not quant_path.exists():
            print(f"  [skip] {fp16_name} / {quant_name} missing")
            continue
        for cu_name, cu in CONFIGS:
            try:
                fp16_ms = bench(fp16_path, cu)
                quant_ms = bench(quant_path, cu)
                ratio = fp16_ms / quant_ms if quant_ms > 0 else 0.0
                print(f"{fp16_name:32s} {cu_name:14s} {fp16_ms:7.2f}  {quant_ms:7.2f}  {ratio:5.2f}x")
            except Exception as e:
                print(f"{fp16_name:32s} {cu_name:14s} FAIL: {e}")


if __name__ == "__main__":
    main()
