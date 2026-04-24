"""probe_l_mlp_w8a8.py — W8A8 smoke on L-TP MLP-ANE block (remaining L lever).

Checks whether M4 ANE delivers int8 compute speedup at Gemma-1-2B MLP shape
(n=246, hidden=2048, ffn=6912). If yes → scale to all 18 blocks, L drops from
224 → ~130 ms. If no → W8A8 is not a lever for L on this hardware.

Calibration: 32 random samples matching the fp16-plausible activation range
(post-RMSNorm LLM hidden activations are typically |x| < ~10). Smoke uses
synthetic calibration — production gate would re-calibrate on real rollouts.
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


def make_calibration(model: ct.models.MLModel, n_samples: int = 32, scale: float = 5.0):
    """Synthesize n calibration samples matching model.input shapes.

    post-RMSNorm LLM hidden activations typically have max|x| ~ 5-10.
    Use Gaussian(0, scale/3) so |x| ~ up to scale.
    """
    spec = model.get_spec()
    samples = []
    rng = np.random.default_rng(0)
    for _ in range(n_samples):
        d = {}
        for inp in spec.description.input:
            shape = tuple(inp.type.multiArrayType.shape)
            d[inp.name] = (rng.standard_normal(shape) * (scale / 3)).astype(np.float16)
        samples.append(d)
    return samples


def quantize_w8a8(src: Path, dst: Path, n_calib: int = 32):
    if dst.exists():
        shutil.rmtree(dst)
    print(f"[w8a8] loading {src.name}")
    m = ct.models.MLModel(str(src), compute_units=ct.ComputeUnit.CPU_ONLY)

    # step 1: activation quant
    print(f"[w8a8] calibrating activations with {n_calib} samples")
    t0 = time.perf_counter()
    act_cfg = cto.OptimizationConfig(
        global_config=cto.experimental.OpActivationLinearQuantizerConfig(
            mode="linear_symmetric",
        )
    )
    samples = make_calibration(m, n_samples=n_calib)
    m_a = cto.linear_quantize_activations(m, act_cfg, samples)
    print(f"  activation quant done in {time.perf_counter()-t0:.1f}s")

    # step 2: weight quant
    print(f"[w8a8] quantizing weights int8 per_channel")
    t0 = time.perf_counter()
    w_cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel",
        )
    )
    m_w8a8 = cto.linear_quantize_weights(m_a, w_cfg)
    print(f"  weight quant done in {time.perf_counter()-t0:.1f}s")

    m_w8a8.save(str(dst))
    return m_w8a8


def bench(mlpkg: Path, cu, iters=200, warmup=20):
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
    # L-TP MLP-ANE (n=246 tokens of 304, hidden=2048, ffn=6912)
    fp16 = MODELS / "l_tp_mlp_ane_n246_blk00.mlpackage"
    palettize = MODELS / "l_tp_mlp_ane_n246_blk00_palettize_int4.mlpackage"
    w8a8 = MODELS / "l_tp_mlp_ane_n246_blk00_w8a8.mlpackage"

    if not w8a8.exists():
        quantize_w8a8(fp16, w8a8, n_calib=32)

    CUS = [
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("ALL", ct.ComputeUnit.ALL),
    ]
    targets = [("fp16", fp16), ("palettize-int4", palettize), ("W8A8", w8a8)]

    header = f"{'variant':22s} {'cu':14s} {'p50 ms':>8s} {'×18 est':>10s}"
    print(header)
    print("-" * len(header))
    for variant, p in targets:
        if not p.exists():
            continue
        for cu_name, cu in CUS:
            try:
                p50 = bench(p, cu, iters=60, warmup=10)
                # The L-TP cycle is ANE-MLP + GPU-MLP in parallel + pre (attn). Pre ≈ 2.8 ms, GPU ≈ 5.4 ms.
                # Total per block ≈ max(p50_ane_mlp, 5.4) + 2.8.
                per_block = max(p50, 5.4) + 2.8
                total = per_block * 18
                print(f"{variant:22s} {cu_name:14s} {p50:7.2f}  {total:9.0f}")
            except Exception as e:
                print(f"{variant:22s} {cu_name:14s} FAIL: {str(e)[:40]}")


if __name__ == "__main__":
    main()
