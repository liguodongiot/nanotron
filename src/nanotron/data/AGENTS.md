# PROJECT KNOWLEDGE BASE — nanotron/data

**Generated:** 2026-07-01
**Commit:** 2411b02

## OVERVIEW

PP-aware dataloading for distributed pretraining. Tokenized bytes -> Nanoset -> CLM/SFT collator -> DataLoader with resume support. Two dataset backends: Nanoset (datatrove-based, memory-mapped) and NeMo (C++/Python `.idx` + `.bin`).

## STRUCTURE

```
src/nanotron/data/
├── __init__.py              # Public API re-exports
├── clm_collator.py          # DataCollatorForCLM, DataCollatorForCLMWithPositionIds
├── dataloader.py            # get_train_dataloader, sanity_check_dataloader, set_tensor_pointers, dummy_infinite_data_generator
├── dataloader_builder.py    # build_nanoset_dataloader
├── nanoset.py               # Nanoset: memory-mapped dataset via DatatroveFolderDataset
├── processing.py            # clm_process, get_datasets (HuggingFace datasets -> tokenized)
├── sft_processing.py        # prepare_sft_dataset, process_sft (prompt/completion -> position_ids + label_mask)
├── samplers.py              # EmptyInfiniteDataset, SkipBatchSampler, get_sampler + MegatronPretrainingSampler
├── tokenized_bytes.py       # Legacy tokenized bytes pipeline (datatrove -> memmap)
├── s3_utils.py              # S3 streaming helpers (boto3)
├── utils.py                 # normalize helper
└── nemo_dataset/            # NeMo-compatible indexed dataset (ported from NVIDIA/Megatron-LM)
    ├── __init__.py           # build_dataset, build_train_valid_test_datasets, GPTDataset
    ├── indexed_dataset.py   # MMapIndexedDataset: .idx + .bin memory-mapped reader
    ├── blendable_dataset.py # BlendableDataset: weighted mixing of multiple indexed datasets
    ├── dataset_utils.py     # Split helpers, compile_helper()
    ├── helpers.cpp          # C++ pybind11: fast sample_idx build (~500x speedup)
    └── Makefile             # Build: $(CXX) + pybind11 --includes + python3-config
```

## PUBLIC API

`__init__.py` re-exports (used downstream as `from nanotron.data import ...`):

| Symbol | Source | Role |
|--------|--------|------|
| `DataCollatorForCLM` | `clm_collator.py` | PP-aware collator: input_pp_rank gets input_ids, output_pp_rank gets labels, others get `TensorPointer` |
| `DataCollatorForCLMWithPositionIds` | `clm_collator.py` | Same + position_ids for packed sequences |
| `get_train_dataloader` | `dataloader.py` | Builds HF DataLoader with SkipBatchSampler, TensorPointer for non-I/O PP ranks |
| `sanity_check_dataloader` | `dataloader.py` | Wraps dataloader to assert tensor sync across DP ranks |
| `dummy_infinite_data_generator` | `dataloader.py` | Infinite dummy data for non-I/O PP ranks |
| `set_tensor_pointers` | `dataloader.py` | Replaces actual tensors with TensorPointer on non-I/O PP ranks |
| `clm_process` | `processing.py` | Tokenizes + chunks text into CLM examples (input_id, label pairs) |
| `get_datasets` | `processing.py` | Loads + splits HF datasets |
| `EmptyInfiniteDataset` | `samplers.py` | Infinite cycling dummy dataset (used when last column removed) |
| `SkipBatchSampler` | `samplers.py` | Skips N batches per DP rank for training resume |
| `get_sampler` | `samplers.py` | Factory: DistributedSampler, DistributedSamplerWithLoop, or SkipBatchSampler |
| `prepare_sft_dataset` | `sft_processing.py` | Creates SFT dataset from prompt/completion pairs |
| `process_sft` | `sft_processing.py` | Tokenizes SFT examples, creates position_ids + label_mask |

`dataloader_builder.py` (not in `__init__.py` but used externally):

| Symbol | Source | Role |
|--------|--------|------|
| `build_nanoset_dataloader` | `dataloader_builder.py` | Builds Nanoset-based DataLoader with collator, sampler, multiprocessing |

## CONVENTIONS

- **Dependency boundary**: Imports only `nanotron.distributed` + `nanotron.parallel.ParallelContext` + `nanotron.parallel.pipeline_parallel.tensor_pointer.TensorPointer`. Zero imports from `nanotron.nn`, `nanotron.optim`, `nanotron.trainer`. Clean layering.
- **PP-aware batches**: Non-I/O PP ranks receive `TensorPointer` instead of actual tensors. Collators check `input_pp_rank`/`output_pp_rank` to decide what to materialize.
- **`TensorPointer`** (`parallel/pipeline_parallel/tensor_pointer.py`): Lightweight reference (tensor shape + dtype + device + rank + group) passed across PP stages. Data module creates them; pipeline engine resolves them.
- **SkipBatchSampler**: Resume by skipping `consumed_train_samples` batches per DP rank. `skip_batches` arg = `consumed_train_samples // dp_world_size`.
- **Two dataset backends**: Nanoset (modern, datatrove-based memmap, weighted blending) and NeMo `GPTDataset` (legacy, C++ helper for index building).
- **`nemo_dataset/`**: Ported from NVIDIA/Megatron-LM Apache-2.0. `.idx` (metadata) + `.bin` (tokens) format. C++ `helpers.cpp` compiled via `make` using pybind11 + `python3-config`.
- **High `Any` type usage** in `nemo_dataset/__init__.py` (10+ `cfg: Any`, `seed: Any` params) — legacy API surface.
- **HACK at `dataloader.py:329`**: When removing the last column of a HuggingFace Dataset, the dataset becomes empty (`len == 0`). Workaround: `EmptyInfiniteDataset(length=original_len)` + `dataloader_num_workers=0`.
- **`tools/preprocess_data.py`**: External preprocessing entry. Uses `datatrove` for tokenization. Supports `hf` and `jsonl` input modes. Outputs `.ds` files consumed by Nanoset.

## ANTI-PATTERNS

**NEVER:**
- Import `nanotron.nn.*`, `nanotron.optim.*`, or `nanotron.trainer.*` from data module — breaks layering
- Send real tensors to non-I/O PP ranks — use `TensorPointer`
- Call `torch.distributed.*` directly — use `nanotron.distributed`
- Use `print()` — use `log_rank()` from `nanotron.logging`

**ALWAYS:**
- Pass `parallel_context` to anything distributed
- Check `input_pp_rank` / `output_pp_rank` when building batches
- Use `SkipBatchSampler` for training resume (not naive batch skipping)
- Call `compile_helper()` or `make` in `nemo_dataset/` before importing C++ helpers

**KNOWN ISSUES:**
- `nemo_dataset/` has high coupling to `cfg: Any` — no typed config interface
- `tokenized_bytes.py` is a legacy pipeline (716 lines) — prefer Nanoset for new work
- `processing.py` wraps HuggingFace `datasets.load_dataset` — streaming vs non-streaming path varies
