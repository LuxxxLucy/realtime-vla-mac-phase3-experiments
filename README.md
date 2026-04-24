# realtime-vla-mac-phase3-experiments

Ceiling probes behind phase 3 of [realtime-vla-mac-phase3](https://github.com/LuxxxLucy/realtime-vla-mac-phase3).

Phase 3 ship: weight-only quantization (palettize int4 on V and L-ANE, linear per-block int4 on L-GPU, linear per-channel int8 on AE-CPU) plus async-slack retune → 280 ms / 3.57 Hz on a base M4 MacBook Air.

| probe | stage | finding |
|---|---|---|
| `probes/probe_ae_int8_ane.py` | AE | int8 routes to ANE (0.85 ms/block on `CPU_AND_NE` vs 1.41 on `CPU_ONLY`). BNNS has no int8 compute path. |
| `probes/probe_ae_full_chain.py` | AE | AE on `CPU_AND_NE` wins standalone (172 vs 290 ms) but contends with L-TP under concurrent schedule. |
| `probes/probe_ae_gpu.py` | AE | AE on GPU ~310 ms; Gemma-300M shapes do not amortise MPS kernel launches. |
| `probes/probe_ae_palettize_sweep.py` | AE | Palettize int4 ≈ int8 on ANE at AE shape. |
| `probes/probe_tp_ae.py` | AE | TP-AE token-split net-negative after contention + dispatch overhead. |
| `probes/probe_l_block_matrix.py` | L | L-TP ANE side is compute-bound (palettize int4 is 1.09× over fp16, the ceiling). |
| `probes/probe_l_full304.py` | L | Apple Llama-3.1 GPU int4 per-block b=32 on full-304 L: 471 ms, loses to ANE palettize 283 ms. |
| `probes/probe_l_mlp_w8a8.py` | L | W8A8 on L-MLP-ANE: 6× slower. Q/DQ pairs do not route to ANE int8 at this shape. |
| `probes/probe_mlx_l.py` | L | MLX-GPU L at real ffn=16384: 413 ms fp16, 2× slower than CoreML L-TP. |

## Running

These probes expect [`realtime-vla-mac-phase3`](https://github.com/LuxxxLucy/realtime-vla-mac-phase3) to be built and its `models/` + `models_q/` artefact dirs populated. From phase3's root:

```bash
uv run --with coremltools --with scikit-learn \
  python ../realtime-vla-mac-phase3-experiments/probes/<probe>.py
```
