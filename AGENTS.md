# PROJECT KNOWLEDGE BASE — nanotron

**Generated:** 2026-07-01
**Commit:** 2411b02
**Branch:** lgd/learn

## OVERVIEW

nanotron is a HuggingFace library for **distributed pretraining of transformer models** (Llama, Qwen, Starcoder2, Mamba) with 3D parallelism (TP+PP+DP), ZeRO-1, FP32 gradient accumulation, and FP8 support (experimental). Designed for HPC/Slurm environments. `torch>=1.13.1`, Python `~=3.10`. License: Apache-2.0. Version `0.4`.

## STRUCTURE

```
.
├── run_train.py            # Main training entry — torchrun + YAML config
├── run_generate.py         # Inference entry from checkpoint
├── run_evals.py            # lighteval wrapper (note: hardcoded /fsx/jason/ path)
├── slurm_launcher.py       # Multi-node Slurm job generator + submitter
├── test_timer_decorator.py # Standalone timer script
├── pyproject.toml          # setuptools build, line-length=119, ruff C/E/F/I/W
├── Makefile                # `make test` only — runs 3 pytest suites
├── .pre-commit-config.yaml # black, ruff, codespell (isort commented out)
├── .pylintrc               # Loads missing linter.pylint.ban_rank plugin
├── src/nanotron/           # Core library (106 Python files, 18 modules)
├── tests/                  # pytest tests (no conftest.py)
├── examples/               # 3 full impls (doremi, mamba, moe) + minimal demos
├── scripts/                # scaling_benchmarks, weka warmup, ckpt fix, lighteval→wandb
├── tools/preprocess_data.py # datatrove-based data tokenization
└── docs/                   # User-facing guides
```

## WHERE TO LOOK

| Task | Location | Notes |
|------|----------|-------|
| Add new training loop logic | `src/nanotron/trainer.py` (1414 lines) | God class — touches every module. **Refactor target.** |
| Add new model architecture | `src/nanotron/models/` + `src/nanotron/config/models_config.py` | Follow Llama/Qwen pattern with `PipelineBlock` wrappers |
| Add optimizer strategy | `src/nanotron/optim/` | ZeRO-1 in `zero.py` (493 lines); FP32 gradient accumulator |
| Add parallelism mode | `src/nanotron/parallel/{tensor_parallel,pipeline_parallel,data_parallel}/` | 3D parallelism decomposition |
| Add new data source | `src/nanotron/data/` + `tools/preprocess_data.py` | PP-aware via `TensorPointer` |
| Add checkpoint format | `src/nanotron/serialize/` | safetensors; topology-agnostic |
| Add config field | `src/nanotron/config/config.py` (701 lines) | Pure `@dataclass`; validated in `__post_init__` |
| Add logging/metrics | `src/nanotron/logging/` (4 files) | CUDA-event timers; rank-aware `log_rank()` |
| Add eval task | `src/nanotron/eval/` (5 files) | Thin lighteval wrapper |
| Add FP8 op | `src/nanotron/fp8/` (9 files) | Experimental, not wired into training yet |
| Reference for new model | `examples/mamba/` (full impl) | Full from-scratch Mamba with custom trainer |
| Reference for new training algorithm | `examples/doremi/` (full impl) | 5 unit tests; custom loss + sampler + trainer |
| Reference for new MoE | `examples/moe/` (full impl) | Custom dMoE + ExpertParallel |
| Add test | `tests/test_*.py` (25 files) | See `tests/AGENTS.md` for distributed test pattern |
| Slurm multi-node setup | `slurm_launcher.py` + `examples/mamba/run_multinode.sh` | HF-cluster paths hardcoded |
| µTransfer scaling | Just `use_mup: true` in YAML config | No code changes — `src/nanotron/scaling/parametrization.py` |

## CODE MAP (entry points, ordered by coupling)

| Symbol | Type | Location | Refs | Role |
|--------|------|----------|------|------|
| `DistributedTrainer` | class | `src/nanotron/trainer.py` | 29 nanotron imports | Main training orchestrator. God class — refactor priority. |
| `ParallelContext` | class | `src/nanotron/parallel/context.py` | Required by all | Creates all distributed process groups (TP/PP/DP/CP/EP) |
| `NanotronParameter` | class | `src/nanotron/parallel/parameters.py` | Foundational | All distributed-aware params inherit from this |
| `PipelineBlock` | class | `src/nanotron/parallel/pipeline_parallel/block.py` | All models | PP building block; wraps a module, assigns to PP rank |
| `TensorParallelColumnLinear` / `TensorParallelRowLinear` | class | `src/nanotron/parallel/tensor_parallel/nn.py` | All models | TP sharded linear layers (call with **full** dim) |
| `ZeroDistributedOptimizer` | class | `src/nanotron/optim/zero.py` | Optimizer strategy | ZeRO-1: shards optimizer states across DP ranks |
| `NanotronModel` | ABC | `src/nanotron/models/base.py` | All models | Abstract base: parameter setup, PP block ordering |
| `Config` | dataclass | `src/nanotron/config/config.py` | All entry-points | Root config (~700 lines); deserialized from YAML |
| `LlamaConfig` / `Qwen2Config` / `Starcoder2Config` | dataclass | `src/nanotron/config/models_config.py` | Model files | Model architecture configs |
| `ALL_ATTENTION_FUNCTIONS` | dict | `src/nanotron/nn/attention.py` | All models | Pluggable attention (flash, flex, ring) registry |
| `TensorPointer` | class | `src/nanotron/parallel/pipeline_parallel/tensor_pointer.py` | All PP code | Reference to tensor on another PP rank |
| `ring_flash_attn_*` | function | `src/nanotron/nn/ring_attention*.py` | Long context | Ring attention (largest file 1802 lines, 0 coupling) |
| `log_rank()` | function | `src/nanotron/logging/base.py` | All code | **Canonical** distributed-aware logger |

## CONVENTIONS

- **Imports**: absolute only (`from nanotron.xxx import yyy`); no relative imports outside `__init__.py`
- **Distributed calls**: always `from nanotron import distributed as dist` — never `torch.distributed.*` directly
- **Distributed logging**: `log_rank()` from `nanotron.logging` — NOT `print()` in library code
- **TP linear layers**: pass **full** (unsharded) dimensions; they shard internally. `assert CUDA_DEVICE_MAX_CONNECTIONS=1` when `tp>1`
- **Pipeline modules**: wrap with `PipelineBlock` — never raw `nn.Module` for things crossing PP stages
- **Config classes**: `@dataclass` with validation in `__post_init__`; deserialized via `get_config_from_file()`
- **Type hints**: `Any` accepted (no mypy); `from __future__ import annotations` only in `ring_attention_lucidrain.py`
- **Naming**: files `snake_case.py`; classes `PascalCase`; some modules mix conventions
- **Test markers**: only `fa2` exists — no `slow`/`gpu`/`integration` markers
- **Tensor shape comments**: required on attention/model code (`# [batch, seq, hidden]`)
- **Custom tensor subclasses**: `NanotronParameter`, `DTypeInvariantTensor`, `FP8Tensor`, `SlicedFlatTensor`, `TensorPointer` for special behaviors
- **Line length**: 119 (`black` + `ruff`)

## ANTI-PATTERNS (THIS PROJECT)

**NEVER:**
- Use `print()` in library code — use `log_rank()` (50 violations exist, mostly `config.py` CLI output and tests)
- Use `mode` argument with `fsspec` — adds `.0.part` suffix (`src/nanotron/s3_checkpoints/fsspec.py`)
- Use bare `except:` — only 1 occurrence in `ring_attention_lucidrain.py:729` (anti-pattern)
- Pass sharded dims to `TensorParallel*Linear` — pass full dims
- Send many small tensors across PP stages — prefer few large sends
- Use `view()/transpose()/permute()/reshape()` excessively
- Skip writing tests — CONTRIBUTING.md: "No quality testing = no merge"

**ALWAYS:**
- Use `log_rank()` for distributed-aware logging
- Pass `parallel_context` to anything distributed
- Use `assert_tensor_synced_across_pg` for cross-rank invariants
- Annotate tensor shapes in model/attention code
- Use `@dataclass` for config classes

**SUSPECT / TODO (80 markers, top authors):**
- `@thomasw21` ~35: generation P2P, serialization, ZeRO, PP scheduling
- `@xrsrke` ~15: FP8 (tensor, linear, parameter, meta) — feature incomplete
- `@nouamanetazi` ~8: ZeRO param groups, gradient clipping
- `generation/decode.py`: P2P communication needs fix
- `optim/zero.py:127-137`: relies on torch internal APIs
- `config/config.py:277`: `consumed_train_samples` is legacy, should be removed

**HACKS (2 known):**
- `parallel/pipeline_parallel/functional.py:28,66` — returns dummy CPU tensor in autograd forward to force backward trigger
- `data/dataloader.py:329` — handles dataset becoming empty after last column removed

## UNIQUE STYLES

- **Distributed test pattern** (in `tests/`): two-function architecture. Public `test_*(tp,dp,pp)` decorated with `@pytest.mark.skipif(available_gpus() < N)`, `@pytest.mark.parametrize`, `@rerun_if_address_is_in_use()`. Calls `init_distributed(tp,dp,pp)(_test_*)()` which spawns `tp*dp*pp` processes via `torch.multiprocessing.spawn`. Private `_test_*(parallel_context)` must call `parallel_context.destroy()` at end.
- **No `conftest.py`** — all helpers in `tests/helpers/` imported explicitly. Pytest config: `norecursedirs="tests/helpers"`.
- **Reference-model comparison** for correctness — distributed model compared to single-process reference, not mocked
- **3D parallelism mesh**: TP (intra-node, sharded linear) + PP (inter-node, pipeline stages) + DP (data sharding, ZeRO-1)
- **5D process groups** per `ParallelContext`: `world_pg`, `tp_pg`, `cp_pg`, `dp_pg`, `pp_pg`, `ep_pg` (+ `dp_cp_pg`, `local_pg`)
- **Pylint `ban_rank` plugin referenced but missing** from repo — `.pylintrc` line 9
- **Hardcoded HF cluster paths** in `slurm_launcher.py` (`hopper-prod`, `/fsx/...`) and `run_evals.py` (`/fsx/jason/...`)

## COMMANDS

```bash
# Install (editable + dev + test)
uv venv nanotron --python 3.11 && source nanotron/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -e ".[dev,test]"
pre-commit install

# Train (single node, 8 GPUs)
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 run_train.py \
  --config-file examples/config_tiny_llama.yaml

# Generate from checkpoint
torchrun --nproc_per_node=1 run_generate.py \
  --ckpt-path checkpoints/{N}/ --tp 1 --pp 1

# Test
make test                    # 3 suites: tests/ + examples/doremi/ + examples/llama/
pytest -n 12 tests/          # parallel
pytest tests/test_distributed.py -x -v  # single test
pytest -m fa2 tests/kernels/ # flash-attn tests only

# Lint
pre-commit run --all-files

# Slurm
python slurm_launcher.py --model 7b --dp 8 --tp 1 --pp 1 --dry-run
```

## NOTES

- **No CI for actual linting** — `.github/workflows/code_quality.yaml` runs `cloc` only. Lint is local-only.
- **No CI runs tests on push to PRs** — the 3D parallelism workflow exists but is opt-in
- **CI uses `runpod/pytorch:2.1.1-cu12.1.1`** despite README recommending CUDA 12.4
- **PRs to `main` must come from `dev` branch** — enforced by `pr-rules.yaml`
- **No Docker/Apptainer** for deployment
- **No mypy/pyright config** — type safety based on trust
- **No `setup.py`/`setup.cfg`** — build via `pyproject.toml`; release uses `python setup.py sdist bdist_wheel` (auto-discovery)
- **`isort` is commented out** in pre-commit — imports may be unsorted
- **`Makefile` has no `lint`/`format`/`clean`/`install` targets** — only `test`
- **HF cluster dependency**: `slurm_launcher.py` defaults to `hopper-prod` partition; not portable to other HPC
- **Most models duplicate the Llama pattern** — adding a new architecture means ~1000+ lines of attention/MLP/embedding/loss boilerplate (consider a model registry/builder)
- **Distributed tests hardcode `device="cuda"`** in `DummyModel` — cannot run on CPU without modification
- **`scripts/scaling_benchmarks.py`** is heavily HF-cluster-specific (`/fsx/` paths, partition names)
- **`fp8/` is experimental** — README lists FP8 training as "on our roadmap"
