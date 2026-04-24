"""probe_ae_palettize_sweep.py — AE palettize-int4 ANE group-size sweep.

Current best AE = int8 per_channel on CPU_AND_NE at 0.86 ms/block → ~155 ms.
If AE is bandwidth-bound on ANE (Gemma-300M small shapes are likely BW-bound),
int4 palettize (4× weight compression vs int8's 2×) could undercut int8.

Group sizes to try: 4, 8, 16, 32, per_channel. Smaller g = more LUTs (closer
to per_channel) but more scale params; larger g = less BW savings but fewer tables.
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


def quantize_palettize(src: Path, dst: Path, nbits: int, group_size: int | None):
    if dst.exists():
        shutil.rmtree(dst)
    m = ct.models.MLModel(str(src), compute_units=ct.ComputeUnit.CPU_ONLY)
    if group_size is None:
        gran = "per_channel"
        kwargs = dict(granularity=gran)
    else:
        gran = "per_grouped_channel"
        kwargs = dict(granularity=gran, group_size=group_size)
    cfg = cto.OptimizationConfig(
        global_config=cto.OpPalettizerConfig(nbits=nbits, mode="kmeans", **kwargs)
    )
    mq = cto.palettize_weights(m, cfg)
    mq.save(str(dst))
    return mq


def bench(mlpkg: Path, cu, iters=150, warmup=15):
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
    variants = []
    # int8 baseline
    variants.append(("int8-per-ch",
                     MODELS / "ae_ane_blk00_linear_int8.mlpackage"))
    # palettize int4 at different group sizes
    for g in [4, 8, 16, 32]:
        dst = MODELS / f"ae_ane_blk00_palettize_int4_g{g}.mlpackage"
        if not dst.exists():
            print(f"[quant] palettize nbits=4 group_size={g}")
            quantize_palettize(fp16, dst, nbits=4, group_size=g)
        variants.append((f"palettize-int4-g{g}", dst))
    # per_channel palettize int4
    dst = MODELS / "ae_ane_blk00_palettize_int4_pc.mlpackage"
    if not dst.exists():
        print(f"[quant] palettize nbits=4 per_channel")
        quantize_palettize(fp16, dst, nbits=4, group_size=None)
    variants.append(("palettize-int4-pc", dst))
    # palettize int3 and int2 (extreme BW save)
    for nb in [3, 2]:
        dst = MODELS / f"ae_ane_blk00_palettize_int{nb}_g16.mlpackage"
        if not dst.exists():
            print(f"[quant] palettize nbits={nb} group_size=16")
            quantize_palettize(fp16, dst, nbits=nb, group_size=16)
        variants.append((f"palettize-int{nb}-g16", dst))
    # joint: palettize-int4 + int8 weights (not sure this is valid but try)
    variants.append(("fp16", fp16))

    print()
    header = f"{'variant':25s} {'p50 (CPU_AND_NE)':>18s} {'×180 est':>10s}"
    print(header)
    print("-" * len(header))
    for label, p in variants:
        try:
            p50 = bench(p, ct.ComputeUnit.CPU_AND_NE, iters=100, warmup=15)
            print(f"{label:25s} {p50:17.3f}  {p50 * 180:9.0f}")
        except Exception as e:
            print(f"{label:25s} FAIL: {str(e)[:50]}")


if __name__ == "__main__":
    main()
