# OPTIMIZERS — `src/nanotron/optim/`

**8 files, 1,286 total lines** | ZeRO-1 optimizer + FP32 gradient accumulation stack.

## OVERVIEW

Optimizer subpackage implementing ZeRO Stage 1 (sharded optimizer states across DP ranks) with FP32 gradient accumulation. Core design: separate gradient accumulation from optimizer step via a bridge pattern. All optimizers inherit from `BaseOptimizer` ABC. Gradients accumulate in FP32 then feed into wrapped `torch.optim.Optimizer` instances.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `__init__.py` | 13 | Exports 5 classes |
| `base.py` | 178 | `BaseOptimizer` ABC + custom `load_state_dict` with `map_location` support |
| `named_optimizer.py` | 76 | Groups params by name for per-param-group LR |
| `inherit_from_other_optimizer.py` | 71 | Mixin: delegates all calls to wrapped optimizer, keeps `BaseOptimizer` interface |
| `optimizer_from_gradient_accumulator.py` | 73 | Bridge: reads accumulated FP32 grads, applies step, then syncs half-precision weights |
| `gradient_accumulator.py` | 394 | `FP32GradientAccumulator`: bucketed FP32 grad accumulation + DDP comm hook |
| `zero.py` | 493 | `ZeroDistributedOptimizer`: ZeRO-1 sharding, `SlicedFlatTensor` subclass, checkpoint merge utilities |
| `clip_grads.py` | 97 | `clip_grad_norm`: distributed gradient clipping with tied-param dedup |

## PUBLIC API

From `__init__.py`:
- `BaseOptimizer` (base.py) -- abstract optimizer interface with `state_dict_additional_keys`, `inherit_from`
- `NamedOptimizer` (named_optimizer.py) -- wraps `InheritFromOtherOptimizer`, maps param IDs to string names for state dict fidelity
- `InheritFromOtherOptimizer` (inherit_from_other_optimizer.py) -- delegates `step/zero_grad/state_dict` to inner `Optimizer`. Monkey-patches `load_state_dict` on `torch.optim.Optimizer` for CPU offload
- `OptimizerFromGradientAccumulator` (optimizer_from_gradient_accumulator.py) -- constructs `GradientAccumulator` then wraps optimizer around FP32 params. `step()` calls super, then `gradient_accumulator.step()` (copies FP32 -> FP16)
- `ZeroDistributedOptimizer` (zero.py) -- ZeRO-1: shards optimizer states across `dp_pg`. `_partition_parameters` splits each param into DP-rank-sized slices. `_all_gather_params` after step reconstructs full params

Not in `__all__` but public:
- `FP32GradientAccumulator` (gradient_accumulator.py) -- builds contiguous FP32 grad buffer + per-param views. `sync_gradients_across_dp` uses `all_reduce` or `reduce_scatter`. Hook: `get_fp32_accum_hook` returns a DDP comm hook for overlap
- `clip_grad_norm` (clip_grads.py) -- computes norm across `mp_pg` (all model-parallel ranks). Handles tied weights. Supports FP32 grad accumulator path vs direct `p.grad`

## CONVENTIONS

- **Hierarchy**: `BaseOptimizer` -> `InheritFromOtherOptimizer -> NamedOptimizer`, and `InheritFromOtherOptimizer -> OptimizerFromGradientAccumulator -> ZeroDistributedOptimizer`
- **Gradient flow**: backward -> `FP32GradientAccumulator._accumulate_grad` (FP16->FP32 add) -> `sync_gradients_across_dp` (all-reduce) -> optimizer step on FP32 params -> `FP32GradientAccumulator.step` (FP32->FP16 copy)
- **ZeRO-1 scope**: shards only optimizer states (momentum, variance), not gradients or params. Full gradients accumulated across DP via `grad_buckets_named_params` containing ALL params
- **`SlicedFlatTensor`** (zero.py:258) -- `torch.Tensor` subclass via `_make_wrapper_subclass`. Proxies `.grad` to a slice of the original param's grad. Used to present sharded views to the inner optimizer
- **Checkpoint merge utilities**: `merge_dp_shard_in_zero1_optimizer`, `extract_parallel_ranks_from_shard_path`, `find_optim_index_from_param_name` in zero.py handle ZeRO-1 checkpoint reassembly
- **`no_sync` context** (gradient_accumulator.py:242): disables gradient sync across DP (gradient accumulation steps). Flips `_is_accumulation_sync_step` to skip `all_reduce` in the backward hook
- **`get_fp32_accum_hook`**: DDP comm hook registered via `register_comm_hook`. Accumulates FP16 grads into FP32 buffers, then launches async all-reduce. Returns original FP16 bucket to avoid wasted work

## ANTI-PATTERNS

- **`zero.py:127-137`** -- commented-out calls to `torch.optim.Optimizer._zero_grad_profile_name` and `_hook_for_profile`. These are torch internal APIs, not public. `foreach` path is also disabled (hardcoded `False`)
- **`zero.py:274`** -- `torch.Tensor._make_wrapper_subclass` is a private torch API (`# type: ignore[attr-defined]`). Only `# type: ignore` in the whole repo
- **`gradient_accumulator.py:265`** -- `TODO @nouamane: should we use a fused kernel to copy?` The FP32->FP16 copy in `step()` is a naive `copy_`, potential perf bottleneck
- **`clip_grads.py:65`** -- `TODO @nouamanetazi: Check if we should calculate norm per parameter`. Current impl stacks all grad vector norms then norms again, may double-count incorrectly
- **`zero.py:97`** -- `TODO @nouamanetazi: handle syncing param groups attrs`. LR scheduling changes on one DP rank are not propagated to other ranks
- **`InheritFromOtherOptimizer` monkey-patches** `torch.optim.Optimizer.load_state_dict` in `__init__`. Side effect: mutates the inner optimizer's method. OK for single-owner pattern but fragile if optimizer is reused
- **`FP32GradientAccumulator` requires** params to be initialized before construction (docstring line 71). Violation causes silent wrong-weight issues
- **`zero.py` asserts `param.is_contiguous()`** (line 173). Non-contiguous params will crash -- must ensure all model params are contiguous before ZeRO init
