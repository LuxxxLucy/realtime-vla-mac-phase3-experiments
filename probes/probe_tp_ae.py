"""probe_tp_ae.py — empirical TP-AE upper bound.

TP-AE intuition: split AE work between ANE and GPU per block.
Empirical upper bound: dispatch ANE + GPU concurrently (threads), measure
whether ANE wall-time is preserved when GPU is also running (no contention) —
that's the upper bound for a TP-AE split that pipelines work to GPU.

If ANE slows when GPU is busy, TP-AE can't even match ANE-alone.
If ANE keeps 1.12 ms/block while GPU also runs, then work pushed to GPU
is "free" until GPU latency-per-block exceeds ANE latency-per-block
(=5× more work would need to go to GPU, which is 5× slower).
"""
from __future__ import annotations

import threading
import time
import numpy as np
import coremltools as ct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT.parent / "_artifacts" / "models"


def make_inputs(model):
    spec = model.get_spec()
    inputs = {}
    for inp in spec.description.input:
        shape = tuple(inp.type.multiArrayType.shape)
        inputs[inp.name] = np.random.randn(*shape).astype(np.float16)
    return inputs


def bench(model, inputs, iters=200, warmup=20):
    for _ in range(warmup):
        model.predict(inputs)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(inputs)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def run_loop(model, inputs, n_iters, out_list, idx):
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model.predict(inputs)
    out_list[idx] = (time.perf_counter() - t0) * 1000.0


def main():
    p = MODELS / "ae_ane_blk00.mlpackage"

    ane = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_NE)
    gpu = ct.models.MLModel(str(p), compute_units=ct.ComputeUnit.CPU_AND_GPU)
    inp_ane = make_inputs(ane)
    inp_gpu = make_inputs(gpu)

    # Solo
    p50_ane_solo = bench(ane, inp_ane, iters=80, warmup=15)
    p50_gpu_solo = bench(gpu, inp_gpu, iters=80, warmup=15)
    print(f"solo ANE : {p50_ane_solo:6.3f} ms/block")
    print(f"solo GPU : {p50_gpu_solo:6.3f} ms/block")

    # Concurrent: both engines loop at the same time, measure each thread's per-call average.
    N = 60
    out = [0.0, 0.0]
    tA = threading.Thread(target=run_loop, args=(ane, inp_ane, N, out, 0))
    tG = threading.Thread(target=run_loop, args=(gpu, inp_gpu, N, out, 1))
    tA.start(); tG.start()
    tA.join(); tG.join()
    avg_ane = out[0] / N
    avg_gpu = out[1] / N
    print(f"concurrent ANE : {avg_ane:6.3f} ms/block  (inflation {avg_ane/p50_ane_solo:.2f}×)")
    print(f"concurrent GPU : {avg_gpu:6.3f} ms/block  (inflation {avg_gpu/p50_gpu_solo:.2f}×)")
    print()
    # Full AE extrapolation under TP-AE sharing (assume perfect token-split utilization):
    # effective block time = max(ANE fraction × ane_time, GPU fraction × gpu_time)
    # pick optimal fraction f (ANE fraction) minimizing max() → gpu_time * (1-f) = ane_time * f
    # → f = gpu_time / (ane_time + gpu_time)
    opt_f = p50_gpu_solo / (p50_ane_solo + p50_gpu_solo)
    eff = opt_f * p50_ane_solo
    full_ae = eff * 180
    print(f"optimal split f={opt_f:.2f} (ANE fraction)  eff={eff:.3f} ms/block  full-AE (180 calls) = {full_ae:.0f} ms")
    print(f"vs ANE-alone full-AE = {p50_ane_solo * 180:.0f} ms")


if __name__ == "__main__":
    main()
