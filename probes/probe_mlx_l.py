"""probe_mlx_l.py — MLX lower-bound latency for L (Gemma-1-2B, 18 blocks, 304 tokens).

Not numerically correct vs pi0 — uses random weights. Purpose is to measure
whether MLX Metal int4 GEMM + fused SDPA gives a faster L-path than our
CoreML L-TP at 224 ms.

Shape: hidden=2048, ffn=6912 (Gemma-1-2B SwiGLU uses 2048*3/2=6912 I believe),
num_heads=8, head_dim=256, seq=304.

If this comes in under ~180 ms standalone, MLX-L is the new Tier 1 winner for L.
"""
from __future__ import annotations

import argparse
import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map


class GemmaMLP(nn.Module):
    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.gelu(self.gate_proj(x)) * self.up_proj(x))


class GemmaBlock(nn.Module):
    def __init__(self, hidden=2048, ffn=16384, num_heads=8, head_dim=256):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.norm1 = nn.RMSNorm(hidden)
        self.norm2 = nn.RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.mlp = GemmaMLP(hidden, ffn)

    def __call__(self, x):
        B, S, H = x.shape
        xn = self.norm1(x)
        q = self.q_proj(xn).reshape(B, S, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(xn).reshape(B, S, 1, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(xn).reshape(B, S, 1, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, S, self.num_heads * self.head_dim)
        x = x + self.o_proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class GemmaStack(nn.Module):
    def __init__(self, num_blocks=18, hidden=2048, ffn=16384, num_heads=8, head_dim=256):
        super().__init__()
        self.blocks = [GemmaBlock(hidden, ffn, num_heads, head_dim) for _ in range(num_blocks)]

    def __call__(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def bench(model: nn.Module, x: mx.array, iters: int, warmup: int, label: str):
    for _ in range(warmup):
        y = model(x)
        mx.eval(y)

    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = model(x)
        mx.eval(y)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    p50 = ts[len(ts) // 2]
    p99 = ts[int(len(ts) * 0.99)] if len(ts) >= 100 else ts[-1]
    print(f"{label:30s} p50={p50:7.2f} ms  p99={p99:7.2f} ms  ({iters} iters)")
    return p50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seq", type=int, default=304)
    args = ap.parse_args()

    mx.set_default_device(mx.gpu)
    x = mx.random.normal((1, args.seq, 2048), dtype=mx.float16)
    mx.eval(x)

    print(f"=== MLX L-stack lower-bound (random weights, seq={args.seq}) ===")

    # fp16 and bf16 baselines
    for dtype_label, dtype in [("fp16", mx.float16), ("bf16", mx.bfloat16)]:
        model = GemmaStack()
        model.set_dtype(dtype)
        mx.eval(model.parameters())
        x_cast = x.astype(dtype)
        mx.eval(x_cast)
        bench(model, x_cast, args.iters, args.warmup, f"{dtype_label} 18 blocks")

    # Quantized sweeps
    for bits, gs in [(4, 32), (4, 64), (4, 128), (3, 64), (2, 64), (8, 128)]:
        model = GemmaStack()
        model.set_dtype(mx.float16)
        nn.quantize(model, group_size=gs, bits=bits,
                    class_predicate=lambda path, m: isinstance(m, nn.Linear))
        mx.eval(model.parameters())
        bench(model, x, args.iters, args.warmup, f"int{bits} g={gs} 18 blocks")


if __name__ == "__main__":
    main()
