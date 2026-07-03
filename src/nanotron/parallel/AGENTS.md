# PARALLEL — Nanotron Distributed Infrastructure

**Source:** `src/nanotron/parallel/` (9 entries, 3 subdirs)

## OVERVIEW

All distributed parallelism primitives. TP + PP + DP + CP + EP group management, parameter sharding/tying, communication buffers. Required by every distributed component in nanotron.

## STRUCTURE

```
parallel/
├── __init__.py            # Exports: ParallelContext only (from context.py)
├── context.py             # ParallelContext — the distributed spine
├── parameters.py          # NanotronParameter, SlicesPair, TiedInfo
├── sharded_parameters.py  # SplitConfig, shard helpers
├── tied_parameters.py     # Weight tying across ranks
├── utils.py               # MemoryBuffer (comm buffers)
├── tensor_parallel/       # 5 files — TP sharded linear layers, all-reduce
├── pipeline_parallel/     # 10 files — PP schedule, P2P, blocks, TensorPointer
└── data_parallel/         # 1 file — DP utils
```

## PUBLIC API

Only `ParallelContext` via `__init__.py`:
```python
from nanotron.parallel import ParallelContext
```

## CONVENTIONS

- **ParallelContext**: instantiate first, before any distributed work. Constructor: `(tensor_parallel_size, pipeline_parallel_size, data_parallel_size, context_parallel_size=1, expert_parallel_size=1)`. Creates all groups: `world_pg`, `tp_pg`, `cp_pg`, `dp_pg`, `pp_pg`, `ep_pg`, `dp_cp_pg`, `local_pg`, `virtual_pg`, `world_ranks_to_pg`.
- **NanotronParameter**(nn.Parameter): base class for all distributed-aware params. Properties:`.is_sharded`, `.is_tied`, `.is_first_order_weight`. Paired with `SlicesPair` (local-to-global slice map for TP) and `TiedInfo` (weight tying metadata).
- **Sharded params**: use `SplitConfig(split_dim, contiguous_chunks)` with `create_sharded_parameter_from_config`. Bulk operation via `mark_all_parameters_in_module_as_sharded`.
- **Tied params**: `tie_parameters(root_module, ties, parallel_context, reduce_op)`, `create_tied_parameter`, `sync_tied_weights_gradients`, `get_tied_id_to_param`, `create_pg_for_tied_weights`. All tied weights use NanotronParameter internally.
- **MemoryBuffer**: singleton, pre-allocates communication buffers. Call `get(name, shape, dtype)`.
- **TP linear layers**: pass **full** (unsharded) dimensions — they shard internally.
- **`assert CUDA_DEVICE_MAX_CONNECTIONS=1`** required in env when `tp>1`.

## ANTI-PATTERNS

- **HACK @thomasw21**: `pipeline_parallel/functional.py:28,66` returns dummy CPU tensor in autograd forward to force backward trigger
- **TODO @thomasw21**: ~35 across parallel/ (PP scheduling, ZeRO assumptions, serialization)
- **Custom tensor subclasses**: `NanotronParameter` (this dir), `TensorPointer` (pipeline_parallel/), `SlicedFlatTensor` (optim/zero)
- **Never pass sharded dims** to `TensorParallel*Linear` — always pass full dims, sharding is internal
- **CUDA_DEVICE_MAX_CONNECTIONS=1** is required (not optional) when TP is enabled

See subdir AGENTS.md for TP (`tensor_parallel/`), PP (`pipeline_parallel/`), DP (`data_parallel/`) specifics.
