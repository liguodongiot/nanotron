# AGENTS.md — `src/nanotron/fp8/`

**Experimental FP8 training module** — not wired into training, excluded from `make test`. Depends on optional `transformer_engine` (NVIDIA) for CUDA FP8 GEMM via `tex.te_gemm`. Status: "on our roadmap" per README. Mostly authored by `@xrsrke` (~15 TODO markers — feature incomplete).

## OVERVIEW

9 files, 420 lines total. Exports 4 public symbols from `__init__.py`. Provides FP8-quantized tensor, parameter, linear layer, and matmul autograd function built on Transformer Engine. Uses `torch.int8` (E4M3) and `torch.uint8` (E5M2) as FP8 storage types (not native `torch.fp8e4m3`/`fp8e5m2` — those are commented out in `constants.py`). Quantization metadata (amax, scale, inverse_scale) carried by `FP8Meta` dataclass. Scaling factor computed via power-of-2 exponent shift (from MS-AMP).

## STRUCTURE

```
__init__.py      ( 12 lines) — Exports: DTypes, FP8Linear, FP8Parameter, FP8Tensor. Warns if TE missing
constants.py     ( 18 lines) — FP8_GPU_NAMES, INITIAL_AMAX, INITIAL_SCALING_FACTOR, FP8_DTYPES mappings
dtypes.py        (  7 lines) — DTypes enum: FP8E4M3, FP8E5M2, KFLOAT16
kernel.py        ( 70 lines) — fp8_matmul_kernel: TE-based FP8 GEMM, transpose + bias handling
linear.py        (112 lines) — FP8Linear (nn.Linear subclass) + _FP8Matmul autograd Function
meta.py          ( 40 lines) — FP8Meta dataclass: amax, scale, dtype → te_dtype, fp8_max, inverse_scale
parameter.py     ( 43 lines) — FP8Parameter (nn.Parameter subclass): wraps FP8Tensor as param
tensor.py        (105 lines) — FP8Tensor (torch.Tensor subclass) + convert/scaling helpers
utils.py         ( 13 lines) — is_fp8_available(): GPU name check for H100/RTX 4090
```

## PUBLIC API

| Symbol | File | Kind | Role |
|--------|------|------|------|
| `DTypes` | `__init__.py` | enum | `FP8E4M3`, `FP8E5M2`, `KFLOAT16` — FP8 dtype variants |
| `FP8Linear` | `__init__.py` | class | `nn.Linear` subclass; uses `_FP8Matmul` autograd with FP8 kernel. Falls back to `F.linear` on CPU |
| `FP8Parameter` | `__init__.py` | class | `nn.Parameter` subclass; stores quantized weight as `FP8Tensor` via `_make_subclass` |
| `FP8Tensor` | `__init__.py` | class | `torch.Tensor` subclass; intrinsic FP8 storage + `fp8_meta` attribute |
| `FP8Meta` | `meta.py` | dataclass | Quantization metadata: amax, scale, dtype. Computes `inverse_scale`, `te_dtype`, `fp8_max` |
| `fp8_matmul_kernel` | `kernel.py` | function | Low-level FP8 GEMM using `tex.te_gemm` with transpose options |
| `update_scaling_factor` | `tensor.py` | function | Power-of-2 scaling factor from amax/fp8_max ratio (MS-AMP derived) |
| `convert_tensor_to_fp8` | `tensor.py` | function | Casts float tensor to FP8 via `tex.cast_to_fp8` |
| `convert_tensor_from_fp8` | `tensor.py` | function | Casts FP8 tensor back to float via `tex.cast_from_fp8` |
| `convert_torch_dtype_to_te_dtype` | `tensor.py` | function | Maps `DTypes`/`torch.dtype` → `tex.DType` enum string |
| `is_fp8_available` | `utils.py` | function | Checks if GPU name contains "h100" or "rtx 4090" |

## CONVENTIONS

- **Storage type**: FP8 values stored as `torch.int8` (E4M3) and `torch.uint8` (E5M2), not native `torch.fp8*` dtypes
- **TE dependency**: All CUDA FP8 ops go through `transformer_engine_extensions` (`tex`) — no custom CUDA kernels
- **Metadata everywhere**: Every FP8 tensor/parameter carries its own `FP8Meta` (amax, scale, dtype) for dequantization
- **CPU fallback**: `FP8Linear` and `FP8Tensor` degrade gracefully to float ops when device is CPU
- **Gradient hack**: `_FP8Matmul.forward` returns a phony empty tensor with `requires_grad=True` to force PyTorch to trigger the custom backward pass (weight/bias have `requires_grad=False`)

## ANTI-PATTERNS

- **Feature incomplete** — ~15 `@xrsrke` TODOs: no bias in FP8, no FP8 output return, no device parameter, scaling factor hardcoded, circular import between `tensor.py` and `meta.py` (line 16-18 in tensor.py works around it)
- **Backward passes `torch.ones_like` on grad_output** — `linear.py:100-102` replaces grad_output with all-ones before FP8 quantize. Likely incorrect for production — this discards true gradients
- **Commented-out native FP8 dtypes** in `constants.py:10-12` — the project does not use PyTorch's native FP8 dtype support, only int8/uint8
- **No distributed awareness** — no `ParallelContext`, no TP/PP sharding, no ZeRO integration. Cannot be used in actual 3D-parallel training
- **`FP8Parameter` bypasses `nn.Parameter` grad tracking** — stores quantized data in `self._data` attribute rather than the standard `.data` slot. Relies on `_make_subclass` which is a CPython-internal API
