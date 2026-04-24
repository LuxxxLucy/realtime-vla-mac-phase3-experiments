"""probe_ae_gpu.py — AE on GPU under int4 per_block b=32 (Apple's flagship GPU recipe).

Phase 1 measured AE-GPU = 887 ms fp16 (too slow). Under weight-only int4,
small-matmul GPU kernels might flip viable.

Quantize ae_ane_blk00 with linear_int4_b32, bench on CPU_AND_GPU.
"""
from __future__ import annotations

import shutil
import time
import numpy as np
import coremltools as ct
import coremltools.optimize.coreml as cto
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT.parent / "_artifacts" / "models"


def quantize_int4_b32(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    m = ct.models.MLModel(str(src), compute_units=ct.ComputeUnit.CPU_ONLY)
    cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int4",
            granularity="per_block", block_size=32,
        )
    )
    mq = cto.linear_quantize_weights(m, cfg)
    mq.save(str(dst))


def bench(mlpkg: Path, cu, iters=80, warmup=10):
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
    fp16 = MODELS / "ae_ane_blk00.mlpackage"
    int8 = MODELS / "ae_ane_blk00_linear_int8.mlpackage"
    int4_gpu = MODELS / "ae_ane_blk00_linear_int4_b32.mlpackage"

    if not int4_gpu.exists():
        print(f"[quant] exporting {int4_gpu.name} ...")
        t0 = time.perf_counter()
        quantize_int4_b32(fp16, int4_gpu)
        print(f"  done in {time.perf_counter()-t0:.1f}s")

    CUS = [
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("ALL", ct.ComputeUnit.ALL),
    ]
    targets = [("fp16", fp16), ("int8-per-channel", int8), ("int4-per-block", int4_gpu)]

    header = f"{'variant':22s} {'cu':14s} {'p50 ms':>8s} {'×18 est':>8s}"
    print(header)
    print("-" * len(header))
    for variant, p in targets:
        if not p.exists():
            continue
        for cu_name, cu in CUS:
            try:
                p50 = bench(p, cu)
                print(f"{variant:22s} {cu_name:14s} {p50:7.2f}  {p50*18*10:7.0f}")  # ×180 block calls in full AE
            except Exception as e:
                print(f"{variant:22s} {cu_name:14s} FAIL: {str(e)[:30]}")


if __name__ == "__main__":
    main()
