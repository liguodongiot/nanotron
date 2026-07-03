# AGENTS.md — `src/nanotron/logging/`

**Distributed-aware logging infrastructure** — rank-aware loggers, CUDA-event timers, and tensor logging mixins. `log_rank()` in `base.py` is the canonical distributed logger for the entire project (~45 `print()` violations remain elsewhere). Consumed by every module in nanotron via `from nanotron import logging`.

## OVERVIEW

4 files, 947 lines total. All exports go through `__init__.py` (62 lines, pure re-export). Contains the core logger configuration (`base.py`, 440 lines — heaviest), a CUDA/CPU timer suite with singleton pattern (`timers.py`, 362 lines), and a mixin-based tensor logging system for forward-pass introspection (`logmixin.py`, 83 lines). Configurable via env vars `NANOTRON_LOGGING_LEVEL` and `ENABLE_TIMERS`.

## STRUCTURE

```
__init__.py    ( 62 lines) — Public API re-exports from all 3 submodules
base.py        (440 lines) — log_rank(), get_logger(), set_logger_verbosity_format(),
                              NewLineStreamHandler, CategoryFilter, LoggerWriter, LogItem,
                              log_memory, log_libraries_versions, set_ranks_logging_level
timers.py      (362 lines) — TimerRecord (CUDA events + CPU), Timers (singleton),
                              nanotron_timer instance. Decorator/context manager/direct API
logmixin.py    ( 83 lines) — LogMixin (tbi_logger), LoggingCollectorMixin (collects
                              from submodules). Forward-pass tensor snapshot logging
```

## PUBLIC API

| Symbol | File | Kind | Role |
|--------|------|------|------|
| `log_rank()` | `base.py` | function | **Canonical** distributed-aware log. Filters by `rank`/`group`/`main_rank_only`. Supports `category`, `is_separator` |
| `get_logger()` | `base.py` | function | Get/create named logger; disables propagation for `nanotron.*` loggers |
| `set_verbosity()` | `base.py` | function | Set log level for all `nanotron` loggers |
| `set_formatter()` | `base.py` | function | Replace formatter on all `nanotron` loggers |
| `set_logger_verbosity_format()` | `base.py` | function | Full setup: conditional rank display (EP/CP/DP/PP/TP), color-coded levels, timestamp formatter |
| `set_ranks_logging_level()` | `base.py` | function | Rank-aware dispatch — rank 0 uses `log_level`, others use `log_level_replica` |
| `warn_once()` | `base.py` | function | LRU-cached `log_rank` at WARNING level — deduplicates repeated warnings |
| `log_memory()` | `base.py` | function | Log CUDA memory usage + peak stats (rank 0 only) |
| `log_libraries_versions()` | `base.py` | function | Log versions of nanotron/torch/transformers/datasets/flash-attn/numpy |
| `human_format()` | `base.py` | function | Format numbers with K/M/B/T suffixes |
| `NewLineStreamHandler` | `base.py` | class | Applies formatter before each newline (multiline-aware handler) |
| `CategoryFilter` | `base.py` | class | Adds `category` field to log records |
| `LoggerWriter` / `LogItem` | `base.py` | dataclass | Structured scalar logging (tag + value + format) |
| `Timers` | `timers.py` | class | **Singleton** timer collection. Env `ENABLE_TIMERS=1`. Decorator/ctx/direct API |
| `nanotron_timer` | `timers.py` | instance | Singleton `Timers()` instance — the importable timer |
| `TimerRecord` | `timers.py` | dataclass | Individual timer: CUDA events (`torch.cuda.Event`) or `time.time()`, context manager |
| `TimerType` | `timers.py` | enum | `CUDA` or `CPU` — controls measurement backend |
| `LogMixin` | `logmixin.py` | mixin | `tbi_logger(log_data)` — append tensor dict to internal list |
| `LoggingCollectorMixin` | `logmixin.py` | mixin | `get_tbi_logs()` — collect + move-to-CPU all `LogMixin` submodule logs by name |

## CONVENTIONS

- **Always use `log_rank()`** for library logging — never `print()` (45 violations exist, mostly in `config.py`)
- **Import via** `from nanotron import logging` then `logging.get_logger(__name__)`, `logging.log_rank(...)`
- **CUDA timers preferred** for GPU code — `nanotron_timer("name")` as decorator or context manager
- **Singleton timer** — `Timers()` uses `__new__` pattern; call `Timers.enable()` or set `ENABLE_TIMERS=1`
- **TBI logs** — use `LogMixin` for forward-pass tensor snapshots; call `clear_all_tbi_logs()` after processing

## ANTI-PATTERNS

- `log_rank()` defaults to `main_rank_only=False` (all ranks log) — often want `rank=0` to avoid spam
- `Timers` singleton is process-global — reset between training steps with `reset_all()` to avoid unbounded CUDA event accumulation
- `set_logger_verbosity_format()` uses SLURM env (`SLURMD_NODENAME`) — silent no-op outside Slurm
- `TimerRecord.elapsed` for CUDA timers calls `end_event.synchronize()` — adds sync overhead; prefer `total_time`/`average_time` at checkpoint intervals
- `LoggingCollectorMixin.get_tbi_logs()` detaches + moves to CPU with `non_blocking=True` — caller must ensure completion before accessing
