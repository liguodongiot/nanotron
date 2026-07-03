# AGENTS.md — `src/nanotron/nn/`

**Neural network module** — pure computation (no distributed logic). TP/PP wrappers live in `parallel/tensor_parallel/nn.py` and `parallel/pipeline_parallel/block.py`. Consumed by `models/` to build architectures.

## OVERVIEW

10 files, 4601 lines total. Zero exports from `__init__.py` (empty file). All consumers import directly from submodules. Contains attention backends (flash, flex, ring, SDPA), Triton-accelerated normalization, activation registry, rotary embeddings, and MoE routing. The 3 ring attention files are large but architecturally isolated (0 coupling to the rest of nanotron). All files are pure computation — no `ParallelContext`, no process groups, no distributed state.

## STRUCTURE

```
__init__.py                  # Empty — no exports
activations.py          (250 lines) — ACT2FN dict, PytorchGELUTanh, NewGELUActivation,
                                      QuickGELUActivation, SiLUActivation + 10 more
attention.py            (238 lines) — ALL_ATTENTION_FUNCTIONS dict, AttentionImplementation,
                                      flex_attention_forward, flash_attention_forward,
                                      sdpa_attention_forward — abstraction over 6 backends
flex_attention.py       (403 lines) — PyTorch FlexAttention kernel wrapper. mask builders,
                                      score mods, block mask caching. 0 nanotron imports
layer_norm.py           ( 74 lines) — TritonLayerNorm, TritonRMSNorm, LlamaRMSNorm.
                                      Triton-accelerated. 0 nanotron imports
llama3_ring_attention.py (810 lines) — llama3_flash_attn_varlen_qkvpacked_func. Llama3
                                      specific ring attention with QKV packed. 0 nanotron imports
moe.py                  (212 lines) — Router, GroupedMLP, Qwen2MoELayer. MoE routing + grouped
                                      GEMM + shared expert. Imports from nanotron.config, dist, nn
ring_attention.py       (592 lines) — ring_flash_attn_varlen_func. Ring attention for context
                                      parallelism. 0 nanotron imports
ring_attention_lucidrain.py (1802 LARGEST) — ring_flash_attn_cuda. Third-party port from
                                      lucidrain. 0 nanotron imports (uses torch.distributed)
rotary.py               (220 lines) — RotaryEmbedding, FlashRotaryEmbedding. RoPE + flash var.
                                      Imports nanotron.logging for warn_once
```

## PUBLIC API

| Symbol | File | Kind | Role |
|--------|------|------|------|
| `ALL_ATTENTION_FUNCTIONS` | `attention.py` | dict | Registry mapping names to forward funcs: flash_attention_2, flex_attention, sdpa, ring, ring_flash_triton, llama3_ring_attention |
| `AttentionImplementation` | `attention.py` | `Literal` | Type alias: `Literal["flash_attention_2", "flex_attention", "sdpa", "ring_flash_triton", "ring", "llama3_ring_attention"]` |
| `flex_attention_forward` | `attention.py` | function | Routes to PyTorch FlexAttention via `flex_attention.py` |
| `flash_attention_forward` | `attention.py` | function | Routes to flash-attn v2 (optional dep) |
| `sdpa_attention_forward` | `attention.py` | function | Falls back to PyTorch SDPA |
| `get_ring_flash_attn_cuda()` | `attention.py` | function | Lazy loader for `ring_attention_lucidrain` |
| `ACT2FN` | `activations.py` | `ClassInstantier` | Activation function registry: gelu, relu, silu, swiglu... |
| `ACT2CLS` | `activations.py` | dict | Class->name mapping for `ClassInstantier` |
| `PytorchGELUTanh` | `activations.py` | class | GELU with tanh approximation |
| `NewGELUActivation` | `activations.py` | class | GPT-2/JAX GELU |
| `QuickGELUActivation` | `activations.py` | class | sergey's GELU |
| `SiLUActivation` | `activations.py` | class | SiLU (Swish) |
| `TritonLayerNorm` | `layer_norm.py` | class | Triton-accelerated LayerNorm |
| `TritonRMSNorm` | `layer_norm.py` | class | Triton-accelerated RMSNorm |
| `LlamaRMSNorm` | `layer_norm.py` | class | PyTorch-only RMSNorm fallback |
| `RotaryEmbedding` | `rotary.py` | class | Standard RoPE |
| `FlashRotaryEmbedding` | `rotary.py` | class | Flash-attention variant RoPE |
| `Router` | `moe.py` | class | MoE token-to-expert router |
| `GroupedMLP` | `moe.py` | class | Grouped GEMM MLP for MoE |
| `Qwen2MoELayer` | `moe.py` | class | Full MoE layer: router + experts + shared expert |
| `ring_flash_attn_varlen_func` | `ring_attention.py` | function | Ring attention with varlen support |
| `llama3_flash_attn_varlen_qkvpacked_func` | `llama3_ring_attention.py` | function | Llama3 ring attention (QKV packed) |
| `ring_flash_attn_cuda` | `ring_attention_lucidrain.py` | function | Third-party CUDA ring attention |
| `create_softcapped_causal_score_mod` | `flex_attention.py` | function | Score modifier for softcapped attention |
| `get_block_mask_from_type` | `flex_attention.py` | function | Block mask factory for flex attention |
| `get_attention_mod_from_type` | `flex_attention.py` | function | Score mod factory for flex attention |

## CONVENTIONS

- **All imports direct** — `__init__.py` is empty, consumers import from submodules explicitly
- **Pure computation only** — no `ParallelContext`, no process group, no `dist.barrier()` in this directory
- **Triton kernels** preferred for performance-critical layers (norm, attention)

## ANTI-PATTERNS

- `ring_attention_lucidrain.py` is the ONLY file with `from __future__ import annotations` (line 2)
- `ring_attention_lucidrain.py` is the ONLY file with bare `except:` (line 729)
- The 3 ring attention files are large but architecturally clean (0 coupling) — leave them alone unless bugs surface
- `flex_attention.py`, `llama3_ring_attention.py`, `ring_attention.py`, `layer_norm.py` have zero nanotron imports — pure PyTorch/einops
- `rotary.py` and `activations.py` import only `nanotron.logging` for `warn_once` / `log_rank` — no distributed logic
- `moe.py` is the only file here with distributed awareness (`nanotron.distributed`, `ParallelismArgs`), but the dist calls are limited to `all_to_all` for expert routing, not parallelism abstractions
