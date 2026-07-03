# TESTS AGENTS.md — nanotron test infrastructure

**Generated:** 2026-07-01

## OVERVIEW

Pytest-only. No conftest.py. Optional dep `pytest-xdist`. Default parallelism `-n 35` via pytest.ini. No CI runner. `make test` runs `pytest --durations=0 --ignore tests/fp8 --verbose tests/` plus two example test dirs.

## STRUCTURE

```
tests/
├── helpers/               # 8 shared modules (see WHERE TO LOOK)
├── fp8/                   # ignored by `make test`
├── kernels/               # fa2-marker tests
├── nanoset/
├── pytest.ini             # addopts=-n 35, marker fa2 only
└── 25 test_*.py files
```

Also run by `make test`: `examples/doremi/tests/`, `examples/llama/tests/`.

## DISTRIBUTED TEST PATTERN (unique)

Every distributed test uses a two-function architecture:

1. **Public `test_*`** — decorated with `@pytest.mark.skipif(available_gpus() < N)`, `@pytest.mark.parametrize("tp,dp,pp", ...)`, `@rerun_if_address_is_in_use()`. Calls `init_distributed(tp, dp, pp)(_test_*)()`.

2. **Private `_test_*`** — receives `parallel_context: ParallelContext`. MUST call `parallel_context.destroy()` at end.

`init_distributed()` spawns `tp * dp * pp` processes via `torch.multiprocessing.spawn`. Each child runs `global_wrapper()` which sets `WORLD_SIZE`/`RANK`/`LOCAL_RANK` env vars, constructs `ParallelContext`, then calls the test function.

**No mock library.** `unittest.mock`/`MagicMock`/`patch` never used. Only env mock: `mock_os_environ()` context manager. Tests use real distributed execution with `DummyModel` and infinite data loaders. Correctness verified against single-process reference model.

## GPU THRESHOLDS

`available_gpus()` in `helpers/utils.py` filters `"NVIDIA DGX Display"` adapters:
- **1 GPU**: simple CUDA (`test_init_on_device_and_dtype`)
- **2 GPUs**: most distributed (PP, DP, TP, clip grads, random state, serialize, optimizer param groups)
- **4 GPUs**: diamond PP (`test_pipeline_engine_diamond`)

## WHERE TO LOOK

| Helper | Location | Purpose |
|--------|----------|---------|
| `available_gpus()` / `init_distributed()` / `rerun_if_address_is_in_use()` | `helpers/utils.py` | GPU detection, mp.spawn wrapper, port-conflict retry |
| `assert_tensor_equal_over_group()` | `helpers/distributed_tensor.py` | Cross-rank tensor equality via broadcast |
| `assert_fail_with()` / `assert_fail_except_rank_with()` | `helpers/exception.py` | Exception assertion context managers |
| `timeout_after()` | `helpers/exception.py` | SIGALRM-based test timeout |
| `DummyModel` / `init_dummy_model()` / `dummy_infinite_data_loader()` | `helpers/dummy.py` | PP-aware test model and data generator |
| `is_dict_equal()` | `helpers/utils.py` | Recursive state dict comparison |
| `TestContext` | `helpers/context.py` | Auto-removing temp directory |
| `assert_batch_dataloader()` / `compute_batch_hash()` | `helpers/data.py` | Nanoset/batch validation utilities |

## CONVENTIONS

- **Tensor comparison**: `torch.testing.assert_close(atol=1e-6, rtol=1e-7)`
- **Cross-rank equality**: `assert_tensor_equal_over_group(tensor, group=pg)`
- **Cross-rank sync**: `assert_tensor_synced_across_pg(tensor, pg)` from `nanotron.sanity_checks`
- **Recursive state dict**: `is_dict_equal(first, second)`
- **Exception assertions**: `assert_fail_with(cls, msg)` / `assert_fail_except_rank_with(cls, rank, pg, msg)`
- **Markers**: only one custom marker `fa2` exists. No `slow`/`gpu`/`integration`/`unit`.
- **4 permanently skipped tests**: optimizer, parametrization, base_model, 2 serialization cross-format.
- **Imports in helpers**: absolute only (`from helpers.xxx import yyy`).

## ANTI-PATTERNS

- NEVER use `unittest.mock`/`MagicMock`/`patch` — run real distributed execution
- NEVER forget `parallel_context.destroy()` — leak will hang subsequent tests
- NEVER add tests to `fp8/` without updating `make test` exclusion
- NEVER use `print()` — helpers should use `log_rank()` if needed
- NEVER add new pytest markers without adding to `pytest.ini`
