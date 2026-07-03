# PROJECT KNOWLEDGE BASE — tests/helpers

**Generated:** 2026-07-01

## OVERVIEW

8 shared modules used by all 25+ distributed test files. No `__init__.py` — imported absolute `from helpers.xxx import yyy`. No `conftest.py`. Zero `unittest.mock`/`MagicMock`/`patch` (only `mock_os_environ()`). Imports `nanotron.distributed` + `ParallelContext`; not `nanotron.trainer` (dummy.py imports `NamedOptimizer`, sole exception).

## PUBLIC API

| Module | Symbol | Role |
|--------|--------|------|
| `utils.py` | `available_gpus()` | CUDA count, filters `"NVIDIA DGX Display"` |
| | `init_distributed(tp, dp, pp)` | Decorator: spawns `tp*dp*pp` via `mp.spawn` |
| | `rerun_if_address_is_in_use(max_try)` | Retry decorator for port conflicts |
| | `rerun_on_exception(type, pattern, max_try)` | Generic retry with regex matching |
| | `mock_os_environ(remove_keys, update)` | Temp env var context manager |
| | `is_dict_equal(first, second)` | Recursive state dict comparison |
| | `get_all_3d_configurations(gpus)` | All (pp,dp,tp) s.t. `pp*dp*tp == gpus` |
| | | |
| `dummy.py` | `DummyModel` | Linear→Sigmoid/Identity → sum loss via PipelineBlocks |
| | `init_dummy_model(pctx, dtype)` | Build, rank, tie params, DDP wrap |
| | `init_dummy_optimizer(model, pctx)` | NamedOptimizer(AdamW) |
| | `dummy_infinite_data_loader(pp_pg, ...)` | Infinite randn/TensorPointer yield |
| | | |
| `exception.py` | `assert_fail_with(cls, msg)` | Context: assert exception raised |
| | `assert_fail_except_rank_with(cls, rank, pg, msg)` | Assert exception except on given rank |
| | `timeout_after(ms)` | SIGALRM-based timeout (Unix-only) |
| | | |
| `distributed_tensor.py` | `assert_tensor_equal_over_group(t, group, assert_)` | Broadcast rank-0, assert exact equality |
| | | |
| `data.py` | `assert_batch_dataloader(batch, pctx, mbs, seq)` | Validate PP batch layout per rank |
| | `compute_batch_hash(batch)` | sha256 hash for crash-recovery checks |
| | `assert_nanoset_sync_across_all_ranks(nanoset, pctx)` | Cross-world-PG Nanoset consistency |
| | `create_dummy_json_dataset(path, text, n)` | JSONL for datatrove pipeline |
| | `preprocess_dummy_dataset(json_path, tok_path, tok)` | Runs `tools/preprocess_data.main()` |
| | | |
| `context.py` | `TestContext` | Cached temp dir, auto-remove on `__del__` |
| | | |
| `llama_helper.py` | `TINY_LLAMA_CONFIG` | LlamaConfig(hidden=128, layers=4, heads=4, kv=2, vocab=4096) |
| | `get_llama_training_config(model_config)` | Full Config for 10-step unit test |
| | `create_llama_from_config(config, device, pctx)` | Build LlamaForTraining + tied params |
| | | |
| `qwen_helper.py` | `TINY_QWEN_CONFIG` | Qwen2Config (same dims as TINY_LLAMA) |
| | `TINY_MOE_QWEN_CONFIG` | Qwen2Config + 8-expert MoE (top_k=1, alltoall) |
| | `get_qwen_training_config(model_config)` | Full Config for 10-step unit test |
| | `create_qwen_from_config(config, device, pctx)` | Build Qwen2ForTraining + tied params |

## CONVENTIONS

- **Imports**: `from helpers.xxx import yyy` — absolute only, no `from .`
- **No mock**: Zero `unittest.mock`/`MagicMock`/`patch`. Only `mock_os_environ()`.
- **PP batches**: rank 0 = input tensors, rank PP-1 = labels, others = TensorPointer
- **Exact equality**: `torch.testing.assert_close(atol=0, rtol=0)`
- **Device**: All helpers hardcode `device="cuda"` — no CPU path
- **Cross-rank sync**: `assert_tensor_synced_across_pg()` from `nanotron.sanity_checks`
- **Post-init**: Always `initial_sync()` + `tie_parameters()` after model build
- **qwen_helper** mirrors llama_helper structure + MoE variants
- **SIGALRM**: `timeout_after()` is Unix-only

## ANTI-PATTERNS

**NEVER:**
- Use `unittest.mock`/`MagicMock`/`patch` — run real distributed execution
- Forget `parallel_context.destroy()` — process group leak hangs tests
- Hardcode GPU counts — use `available_gpus()` + `@pytest.mark.skipif`
- Use `timeout_after()` on Windows — SIGALRM is Unix-only
- Use relative imports — helpers dir has no `__init__.py`

**ALWAYS:**
- `initial_sync()` + `tie_parameters()` after model construction
- `TensorPointer` for non-I/O PP ranks in data fixtures
- `assert_tensor_synced_across_pg()` for cross-rank consistency
