# AGENTS.md — `scripts/`

**Operational utilities** — checkpoint fixing, eval logging, benchmark generation, Weka warmup. Standalone CLI scripts, not library modules.

## OVERVIEW

4 files, 901 lines total. All executable entry points. Heavy dependency on HF cluster infrastructure (`/fsx/` paths, `hopper-prod` partition). None use `log_rank()` — they use `print()`.

## STRUCTURE

```
fix_checkpoint_bad_naming.py  ( 51 lines) — Fix duplicated `.safetensors` suffix in checkpoint names
log_lighteval_to_wandb.py     (111 lines) — Log lighteval JSON results to W&B with benchmark averages
scaling_benchmarks.py         (581 lines) — Generate configs + SLURM scripts for scaling benchmarks
weka.py                       (158 lines) — WekaFS dataset warmup + cache status check
```

## USAGE

| Script | Entry | Key Args |
|--------|-------|----------|
| `fix_checkpoint_bad_naming.py` | `main()` | `<checkpoint_dir>` (positional) |
| `log_lighteval_to_wandb.py` | `main()` | `--eval-path`, `--wandb-project`, `--wandb-name` |
| `scaling_benchmarks.py` | `main()` | `--partition hopper-prod`, `--run`, `--debug`, `--limit` |
| `weka.py` | `__main__` | Hardcoded `/fsx/loubna/...` paths |

## CONVENTIONS

- Standalone CLI scripts — no cross-imports between scripts, no shared library code
- `print()` for output (acceptable for CLI tools; these are not library code)
- HF cluster paths hardcoded in `scaling_benchmarks.py` and `weka.py` — not portable

## ANTI-PATTERNS

- `scaling_benchmarks.py`: ~200 lines dead/commented-out code; hardcodes `hopper-prod` partition and `benchmark/` relative paths — not portable outside HF cluster
- `weka.py`: hardcoded `/fsx/loubna/` dataset paths in `__main__` — not portable
- `log_lighteval_to_wandb.py`: `\n` printed as literal `/n` (line 80 typo); `--wandb-project` and `--wandb-name` have identical help text
