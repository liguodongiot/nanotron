# MOE EXAMPLE — Agent Guide

**Generated:** 2026-07-01
**Scope:** `/Users/liguodong/work/github/lgd/nanotron/examples/moe/`
**Root:** `/Users/liguodong/work/github/lgd/nanotron/AGENTS.md`

## OVERVIEW

Full reference implementation of **LLaMA with Mixture-of-Experts FFN** (similar to Mixtral / LLaMoE). Uses standard `DistributedTrainer` from core (not a custom trainer). Demonstrates ExpertParallel via all-to-all, mixed dense/sparse computation with STK topology, and dropless MoE routing. Fully self-contained outside `src/nanotron/models/`.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `README.md` | — | Quickstart, install megablocks, config generation, training command |
| `llamoe.py` | ~993 | **Complete LlaMoE model** — `LlaMoEForTraining`(extends `NanotronModel`), `LlaMoEModel`, `CausalSelfAttention`(GQA+KV cache+RoPE), `LlaMoEDecoderLayer`, `Embedding`, `Loss`, `get_flops`. Full PP graph. |
| `moe.py` | ~513 | **dMoE stack** — `dMoE`, `LearnedRouter`, `ParallelDroplessMLP`(all-to-all EP), `SparseMLP`(multi-expert), `MLP`(single-expert), `ExpertParallel` wrapper, `ScaleGradient`. STK sparse topologies. |
| `config_llamoe.py` | 171 | `LlaMoEConfig` dataclass — adds `moe_num_experts`, `num_experts_per_tok`, `moe_capacity_factor`. Generates `config_llamoe.yaml` on `__main__`. |
| `train_moe.py` | 40 | Entry — instantiates `DistributedTrainer(config_file, model_config_class=LlaMoEConfig, model_class=LlaMoEForTraining)`, calls `trainer.train(dataloader)`. No custom trainer. |
| `requirements.txt` | 2 | `stanford-stk>=0.0.6`, `megablocks==0.5.1` |

**NO tests** in this example (unlike `doremi/`).

## PUBLIC API

- **Model entry**: `LlaMoEForTraining` in `llamoe.py` — compatible with `DistributedTrainer`'s `model_class=` kwarg
- **Config entry**: `LlaMoEConfig` in `config_llamoe.py` — passed as `model_config_class=` to `DistributedTrainer`
- **Training**: `python config_llamoe.py && CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=4 train_moe.py --config-file config_llamoe.yaml`

## CONVENTIONS

- MoE FFNs replace **every other** decoder layer's MLP (not all layers), controlled by `LlaMoEDecoderLayer.is_moe_layer` flag
- Expert parallelism via `all_to_all` in `ParallelDroplessMLP` — routes tokens to correct expert rank, computes, routes back. `ExpertParallel` wrapper handles `ScaleGradient` and sharded parameter marking
- Sparse MLP uses `stk.Matrix` topologies (`stk.ops.sdd` / `stk.ops.dsd`) constructed from routing assignments. `SparseMLP` holds multiple `ExpertParallel`-wrapped `TensorParallel*Linear` weight sets
- Dense MLP path uses standard `TensorParallelColumnLinear` + `TensorParallelRowLinear` wrapped in `ExpertParallel` (one expert per rank)
- Config validation in `LlaMoEConfig.__post_init__`: `num_experts_per_tok <= moe_num_experts`
- Config serialization/deserialization marker: `is_llamoe_config: bool = True` differentiates from other model configs in YAML round-trips
- FLOP counting: `get_flops()` in `llamoe.py` computes model flops (excluding hardware flops marked TODO)

## ANTI-PATTERNS

- **Do NOT import from `examples/moe/` inside core `src/nanotron/`** — this example lives outside the library; it consumes core APIs, not the reverse
- **Megablocks import gating** — `moe.py` lines 25-29 wrap `import megablocks.ops` and `from megablocks.layers.all_to_all import all_to_all` in try/except; failures degrade to warning, not hard error. Gate consumers of these symbols appropriately
- **STK version sensitivity** — `stanford-stk>=0.0.6` may not be compatible with all CUDA versions. Pin exact version if deploying
- **No EP fallback** — if `expert_parallel_size=1`, EP wrappers are no-ops but still allocate. Profile memory for single-expert configs
- **No sequence parallelism** — `dMoE.forward` explicitly flags TODO for SP support (line 69 of `moe.py`). Long-context training requires manual adaptation
