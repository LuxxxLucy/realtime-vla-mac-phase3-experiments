"""probe_ae_full_chain.py — full AE latency on chosen compute_units.

Benches the complete AE flow (10 Euler × 18 blocks + embed_suffix + out) under
a given compute_units setting, to verify whether existing int8-weight-only
models reach the projected ~155 ms on CPU_AND_NE (vs Phase 3-B's 245 ms on CPU).

Random inputs — latency only. Correctness validation is a separate script.
"""
from __future__ import annotations

import argparse
import numpy as np
import time
import coremltools as ct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT.parent / "_artifacts" / "models"
MODELS_Q = ROOT.parent / "_artifacts" / "models_q"

NUM_STEPS = 10


def load_ae_chain(models_dir: Path, compute_units: ct.ComputeUnit):
    embed = ct.models.MLModel(str(models_dir / "ae_ane_embed_suffix.mlpackage"),
                              compute_units=compute_units)
    out = ct.models.MLModel(str(models_dir / "ae_ane_out.mlpackage"),
                            compute_units=compute_units)
    blocks = [
        ct.models.MLModel(str(models_dir / f"ae_ane_blk{b:02d}.mlpackage"),
                          compute_units=compute_units)
        for b in range(18)
    ]
    return embed, blocks, out


def make_random_inputs():
    state = np.random.randn(1, 32).astype(np.float16)
    noise = np.random.randn(1, 50, 32).astype(np.float16)
    # prefix_k / prefix_v come from L — 18 blocks × (1, 304, 1, 256) fp16
    pk = [np.random.randn(1, 304, 1, 256).astype(np.float16) for _ in range(18)]
    pv = [np.random.randn(1, 304, 1, 256).astype(np.float16) for _ in range(18)]
    return state, noise, pk, pv


def run_ae_full(embed, blocks, out, state, noise, pk, pv):
    dt = np.float16(-1.0 / NUM_STEPS)
    x_t = noise.copy()
    time_scalar = np.array([1.0], dtype=np.float16)
    while time_scalar[0] >= -float(dt) / 2:
        suffix = embed.predict({
            "state_workaround": state,
            "noisy_actions": x_t,
            "time": time_scalar,
        })["suffix_embs"]
        h = suffix
        for b in range(18):
            h = blocks[b].predict({
                "suffix_hidden": h,
                "prefix_k": pk[b],
                "prefix_v": pv[b],
            })["y"]
        v_t = out.predict({"suffix_out": h})["v_t"]
        x_t = x_t + dt * v_t
        time_scalar = time_scalar + dt
    return x_t


def bench(models_dir: Path, cu_name: str, compute_units: ct.ComputeUnit,
          iters: int = 20, warmup: int = 3):
    print(f"=== {models_dir.name} :: compute_units={cu_name} ===")
    embed, blocks, out = load_ae_chain(models_dir, compute_units)
    state, noise, pk, pv = make_random_inputs()

    for _ in range(warmup):
        run_ae_full(embed, blocks, out, state, noise, pk, pv)

    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run_ae_full(embed, blocks, out, state, noise, pk, pv)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    p50 = ts[len(ts) // 2]
    p99 = ts[int(len(ts) * 0.99)] if len(ts) >= 100 else ts[-1]
    print(f"  full AE  p50={p50:7.2f} ms  p99={p99:7.2f} ms  ({iters} iters)")
    return p50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--skip-fp16", action="store_true")
    args = ap.parse_args()

    configs = [
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("ALL", ct.ComputeUnit.ALL),
    ]

    print("### fp16 baseline (models/) ###")
    if not args.skip_fp16:
        for name, cu in configs:
            bench(MODELS, name, cu, iters=args.iters)

    print()
    print("### int8 weight-only via models_q/ ###")
    for name, cu in configs:
        bench(MODELS_Q, name, cu, iters=args.iters)


if __name__ == "__main__":
    main()
