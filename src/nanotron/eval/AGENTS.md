# EVALUATION — `src/nanotron/eval/`

**5 files, 853 total lines** | Thin lighteval wrapper for evaluating pretrained transformers.

## OVERVIEW

Lightweight evaluation subpackage wrapping HuggingFace `lighteval`. Defines 8 custom eval task families (ARC, HellaSwag, CommonsenseQA, OpenBookQA, Winogrande, PIQA, MMLU, MMLU-Pro) with 3 formulations each (MCF/CF/Hybrid). A `LightEvalRunner` class hooks into the training loop via `trainer.py`, generating Slurm scripts that download checkpoints (S3 `s5cmd` or local `rsync`), run `run_evals.py`, and optionally upload results to WandB.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `__init__.py` | 3 | Re-exports `LightEvalRunner` |
| `evaluation_tasks.py` | 368 | `LightevalTaskConfig` definitions aggregated in `TASKS_TABLE` |
| `one_job_runner.py` | 382 | `LightEvalRunner` + `run_slurm_one_job()` — Slurm script generation + `sbatch` submission |
| `upload_to_wandb.py` | 87 | `push_to_wandb()` — reads lighteval JSON results from S3, logs to WandB |
| `README.md` | 13 | Installation stub (`uv pip install lighteval[dev]`) |

## PUBLIC API

| Symbol | File | Kind | Role |
|--------|------|------|------|
| `LightEvalRunner` | `__init__.py`, `one_job_runner.py` | class | Constructed with `Config`. `eval_single_checkpoint(uploaded_files)` checks `eval_interval`, calls `run_slurm_one_job()` |
| `TASKS_TABLE` | `evaluation_tasks.py` | `list[LightevalTaskConfig]` | Aggregated custom eval tasks (8 families × 3 formulations × norm variants) |
| `run_slurm_one_job()` | `one_job_runner.py` | function | Generates `.slurm` script from config, submits via `sbatch`, returns `(job_id, log_path)` |
| `push_to_wandb()` | `upload_to_wandb.py` | function | Parses structured JSON results from S3, appends metrics to a single WandB run per model name |
| `LightEvalConfig` | `config/lighteval_config.py` | `@dataclass` | Config schema: parallelism, tasks, generation, slurm, wandb, `eval_interval`, `eval_interval_file` |

## CONVENTIONS

- **Slurm-centric evaluation**: always runs as a separate Slurm job (not in-process). The runner generates a `.slurm` script, stages checkpoint files, then launches via `sbatch`
- **Custom tasks defined inline**: `evaluation_tasks.py` registers `LightevalTaskConfig` objects — each with MCF, CF, and Hybrid formulations, plus multiple log-prob normalizations (token/char/PMI)
- **WandB upload as CLI script**: `upload_to_wandb.py` is invoked from within the generated Slurm script via CLI args. Reuses a single WandB run per model name by matching `api.runs()`
- **Dynamic eval interval**: supports both fixed `eval_interval` (steps) and `eval_interval_file` for runtime-adjustable intervals without config restart

## ANTI-PATTERNS

- **`run_evals.py` hardcoded path**: `custom_tasks="/fsx/jason/interleaved/custom_tasks.py"` — references a specific user's HF cluster path
- **`evaluation_tasks.py:367`**: `print(t.name for t in TASKS_TABLE)` broken — prints generator object, not task names
- **`upload_to_wandb.py`** depends on `s3fs` + `wandb.Api` — no local-filesystem fallback; fails if S3 is unavailable
- **`lighteval_config.py:120-121`**: `eval_config_override` declared twice (str + Path, same default `None`) — first is dead code
- **`LightEvalRunner` optional `parallel_context`**: guards every rank-aware log call with `if self.parallel_context is not None` — awkward incomplete pattern
- **README is a stub** (13 lines): no usage examples, no API docs, no task registration guide
