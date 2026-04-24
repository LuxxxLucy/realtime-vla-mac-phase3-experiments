# Phase 3 experiments

Ceiling-probe scripts for Phase 3-C of the realtime-vla-mac-macbook project.

All scripts expect `realtime-vla-mac-phase3/` (sibling) to be built and `_artifacts/models/` + `_artifacts/models_q/` populated. Run from phase3's root:

```
cd ../realtime-vla-mac-phase3
uv run --with coremltools --with scikit-learn python ../realtime-vla-mac-phase3-experiments/probes/<probe>.py
```

## Probes

| script | stage | question | result |
|---|---|---|---|
| `probes/probe_ae_int8_ane.py` | AE | Does the existing int8 AE block route to ANE? | Yes — `CPU_AND_NE` gives 0.85 ms/block vs `CPU_ONLY` 1.41 ms (fp16-equivalent). Confirms BNNS has no int8 compute. |
| `probes/probe_ae_full_chain.py` | AE | AE standalone on CPU_AND_NE vs CPU_ONLY. | 172 ms vs 290 ms — 1.55× win standalone. Contends with L-TP under concurrent schedule → AE stays on CPU. |
| `probes/probe_ae_gpu.py` | AE | AE-GPU viable under int4 per_block? | No — 310 ms extrapolated; Gemma-300M shapes don't amortise GPU kernel launch. |
| `probes/probe_ae_palettize_sweep.py` | AE | AE palettize-int4 group-size sweep. | Int4 per_block ≈ int8 on ANE; palettize int4 not a win over int8. |
| `probes/probe_tp_ae.py` | AE | TP-AE token-split upper bound. | Net negative after ANE+GPU concurrent inflation (2×) + dispatch overhead at AE shape. |
| `probes/probe_l_block_matrix.py` | L | L-TP per-block fp16 vs palettize across compute_units. | L-TP ANE side at compute-bound ceiling (palettize 1.09× over fp16). |
| `probes/probe_l_full304.py` | L | Apple Llama-3.1 flagship GPU int4 per_block b=32 on full-304 L. | 26.18 ms/block on CPU_AND_GPU → 471 ms full L, loses to ANE palettize 283 ms. |
| `probes/probe_l_mlp_w8a8.py` | L | W8A8 on L-MLP-ANE via coremltools 9.0. | 70 ms/block, 6× SLOWER than fp16. W8A8 does not route to ANE int8 compute on M4. |
| `probes/probe_mlx_l.py` | L | MLX-GPU L lower bound at real ffn=16384. | 413 ms fp16, 2× slower than CoreML L-TP 222 ms; MLX int4 slower than MLX fp16 at seq=304. |

Full findings context: `../status.md` § Current Focus and § Open levers not pursued.
