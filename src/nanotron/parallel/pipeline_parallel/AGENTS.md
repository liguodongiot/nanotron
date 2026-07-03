# PIPELINE PARALLEL — PP Schedule, Blocks, P2P

**Source:** `src/nanotron/parallel/pipeline_parallel/` (10 files, empty `__init__.py`)

## OVERVIEW

Pipeline parallelism (PP): split model layers across ranks, each rank runs a contiguous slice. Schedules: 1F1B (memory efficient, default) and AFAB (simple but memory expensive). PP ranks assigned contiguously (rank 0 = stage 0, rank 1 = stage 1, etc.). Uses P2P send/recv (not all-reduce) for activations between stages.

## STRUCTURE

```
pipeline_parallel/
├── __init__.py              # Empty
├── block.py                 # PipelineBlock — fundamental PP building block
├── engine.py                # PipelineEngine (abstract), scheduling: 1F1B, AFAB
├── context_manager.py       # attach_pipeline_state_to_model — activation mgmt
├── state.py                 # PipelineTrainBatchState, PipelineEvalBatchState
├── p2p.py                   # P2P (502 lines) — send/recv between PP stages
├── functional.py            # send_to/recv_from_pipeline_state_buffer — low-level P2P
├── tensor_pointer.py        # TensorPointer — ref tensor on another rank (no copy)
├── utils.py                 # get_pp_rank_of — find which PP rank owns a module
└── README.md                # Schedule diagrams and design notes
```

## PUBLIC API

No exports via `__init__.py`. Imported directly by trainer and models:

- `PipelineBlock` from `block.py` — wrap any module assigned to a PP rank
- `PipelineEngine` from `engine.py` — abstract base for schedule implementations
- `attach_pipeline_state_to_model` from `context_manager.py` — attach state before training
- `get_pp_rank_of` from `utils.py` — resolve PP rank for a module

## CONVENTIONS

- **All cross-stage modules must be `PipelineBlock`** — never raw `nn.Module` for things crossing PP stages
- **Send FEW LARGE tensors** across PP stages — never many small ones
- **Contiguous rank assignment** — stage i maps to rank `global_rank_offset + i`
- **1F1B schedule**: 1 forward then 1 backward (interleaved), memory efficient. Warmup: small number of forwards before any backward
- **AFAB schedule**: all forwards then all backwards, simple to implement, high memory
- **`attach_pipeline_state_to_model` must be called** before training begins
- Pipeline blocks constructed in model files (e.g. `models/llama.py`), called by `trainer.py` for training and `generation/decode.py` for inference
- `TensorPointer` referenced by `data/` modules to pass tensors between PP stages without copying
- `P2P` handles point-to-point communication: `send()`, `recv()`, `send_recv()` with CUDA sync

## ANTI-PATTERNS

- **HACK `functional.py:28,66`** (`@thomasw21`): returns dummy CPU tensor in autograd forward to force backward trigger. Known workaround, do not "fix"
- **TODO `@thomasw21`**: ~35 markers across PP files (scheduling, P2P, TensorPointer)
- **`functional.py`** uses bare `except:` at line 28 — fragile but tolerated
- **Never query `P2P` state from multiple ranks unsynchronized** — can deadlock
- **Pipeline states (`PipelineTrainBatchState`, `PipelineEvalBatchState`)** manage microbatch activation tracking — wrong lifecycle management causes memory leaks or incompletable backwards

See `README.md` for schedule diagrams. See `parallel/AGENTS.md` for parent context.
