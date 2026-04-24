"""probe_l_full304.py — Apple flagship recipe on full-304 L block.

Take l_kv_blk00.mlpackage (full 304-token L, from Phase 1 export), apply
linear_quantize_weights dtype=int4 per_block b=32 (Apple Llama-3.1 recipe),
bench across compute_units. Decide whether full-304 GPU int4 beats our TP scheme.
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

CONFIGS = [
    ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
    ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
    ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
    ("ALL", ct.ComputeUnit.ALL),
]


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


def quantize_palettize_int4(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    m = ct.models.MLModel(str(src), compute_units=ct.ComputeUnit.CPU_ONLY)
    cfg = cto.OptimizationConfig(
        global_config=cto.OpPalettizerConfig(
            nbits=4, mode="kmeans",
            granularity="per_grouped_channel", group_size=16,
        )
    )
    mq = cto.palettize_weights(m, cfg)
    mq.save(str(dst))


def bench(mlpkg: Path, cu, iters=50, warmup=5):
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
    fp16 = MODELS / "l_kv_blk00.mlpackage"
    int4_gpu = MODELS / "l_kv_blk00_linear_int4_b32.mlpackage"
    int4_ane = MODELS / "l_kv_blk00_palettize_int4.mlpackage"

    if not int4_gpu.exists():
        print(f"[quant] exporting {int4_gpu.name} ...")
        t0 = time.perf_counter()
        quantize_int4_b32(fp16, int4_gpu)
        print(f"  done in {time.perf_counter()-t0:.1f}s")
    if not int4_ane.exists():
        print(f"[quant] exporting {int4_ane.name} ...")
        t0 = time.perf_counter()
        quantize_palettize_int4(fp16, int4_ane)
        print(f"  done in {time.perf_counter()-t0:.1f}s")

    print()
    header = f"{'variant':30s} {'cu':14s} {'p50 ms':>8s}"
    print(header)
    print("-" * len(header))
    for variant, path in [("fp16", fp16), ("int4-per-block (GPU)", int4_gpu),
                          ("palettize-int4 (ANE)", int4_ane)]:
        for cu_name, cu in CONFIGS:
            try:
                p50 = bench(path, cu)
                print(f"{variant:30s} {cu_name:14s} {p50:7.2f}")
            except Exception as e:
                print(f"{variant:30s} {cu_name:14s} FAIL: {str(e)[:40]}")


if __name__ == "__main__":
    main()
