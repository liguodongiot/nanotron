# TENSOR_PARALLEL — TP Linear Layers, Comm Primitives

**Source:** `src/nanotron/parallel/tensor_parallel/` (5 files, 1189 lines)

## OVERVIEW

TP-aware linear/embedding layers, sharded cross-entropy, and differentiable communication primitives. Every model with TP > 1 passes through these layers. Operates within `ParallelContext.tp_pg`.

## STRUCTURE

```
tensor_parallel/
├── __init__.py                           # Empty — all imports explicit
├── nn.py (313L)                          # TensorParallelColumnLinear, TensorParallelRowLinear,
│                                         # TensorParallelEmbedding, TiedLinear
├── functional.py (718L)                  # sharded_cross_entropy, column_linear, row_linear.
│                                         # 5 autograd Function classes
├── distributed_differentiable_primitives.py (146L)  # differentiable_all_gather/reduce_scatter_sum/
│                                         # all_reduce_sum/identity — autograd-aware comm ops
└── enum.py (12L)                         # TensorParallelLinearMode (ALL_REDUCE, REDUCE_SCATTER, NONE)
```

## PUBLIC API

```python
from nanotron.parallel.tensor_parallel.nn import TensorParallelColumnLinear, TensorParallelRowLinear
from nanotron.parallel.tensor_parallel.functional import column_linear, row_linear, sharded_cross_entropy
from nanotron.parallel.tensor_parallel.enum import TensorParallelLinearMode
from nanotron.parallel.tensor_parallel.distributed_differentiable_primitives import (
    differentiable_all_gather, differentiable_all_reduce_sum,
    differentiable_reduce_scatter_sum, differentiable_identity,
)
```

## CONVENTIONS (CRITICAL)

- **Pass FULL dimensions** to `TensorParallel*Linear`. `in_features` / `out_features` are unsharded. Sharding is internal via `SplitConfig(split_dim, contiguous_chunks)`.
- **`os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "1"`** auto-asserted when `world_size > 1` (nn.py:82). Non-negotiable.
- **`TensorParallelRowLinear.bias`** exists on rank 0 only. Not sharded.
- **`TensorParallelEmbedding`** assigns per-rank token range via `min_id` / `max_id`. Out-of-bounds tokens masked via `input_mask`.
- **`TiedLinear.reduce_op`** is `None` for `ALL_REDUCE` mode, `dist.ReduceOp.SUM` otherwise.
- **`async_communication=True`** raises `ValueError` with `ALL_REDUCE` mode. Only works with `REDUCE_SCATTER`.
- **`TensorParallelLinearMode`**: `ALL_REDUCE` (gather + all-reduce), `REDUCE_SCATTER` (reduce-scatter + all-gather), `NONE` (no sync).
- TP layers called with full (unsharded) dim — they shard internally. Caller never sees sharded shapes.
- 5 autograd `Function` classes in `functional.py`: `ColumnLinear`, `RowLinear`, `ShardedCrossEntropy`, plus internal helpers.

## ANTI-PATTERNS

- **NEVER pass sharded dims** to TP linear layers. Wrong shapes, silent corruption.
- **NEVER set `CUDA_DEVICE_MAX_CONNECTIONS=1`** after TP init — assert fires. Set before launch.
- **NEVER use `async_communication=True`** with `ALL_REDUCE` mode — raises `ValueError`.
- **Beware `TiedLinear` bias on rank 0 only** — code assuming `bias.shape == out_features` on all ranks breaks.
- **`TensorParallelEmbedding` input_mask** is required; omitting it allows out-of-range token IDs to pass silently.
- **`differentiable_*` primitives** are thin wrappers over `torch.distributed` ops with custom autograd `Function` — do NOT skip them and use raw `dist.*` calls; gradients will be wrong.

## DEPENDENCIES

- `nanotron.distributed` (distributed wrappers)
- `nanotron.parallel.parameters` (NanotronParameter)
- `nanotron.parallel.sharded_parameters` (SplitConfig, shard helpers)
- `nanotron.parallel.tied_parameters` (weight tying)

Called by: `models/llama.py`, `models/qwen.py`, `models/starcoder2.py`, `nn/moe.py`.
