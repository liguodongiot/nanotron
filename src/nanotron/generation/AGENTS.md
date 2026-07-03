# GENERATION (INFERENCE) — `src/nanotron/generation/`

**4 files, 1,198 total lines** | PP-aware autoregressive text generation with TP-distributed sampling.

## OVERVIEW

Generation subpackage for running inference on PP/TP-sharded models. Two decode loops (`decode_text` from raw text, `decode_tokenized` from pre-tokenized IDs) both using `@torch.inference_mode()`. Sampling uses all-to-all TP communication to gather sharded logits then select tokens. A `Store` mechanism avoids redundant KV-cache communication across PP stages.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `__init__.py` | 3 | Exports 6 sampler classes |
| `decode.py` | 858 | Two decode loops + micro-batcher/splitter + `broadcast_tensors` utility |
| `sampler.py` | 286 | 4 samplers (Greedy, Top-K, Top-P, Basic) with TP all-to-all |
| `generate_store.py` | 51 | `Store` dict + `AttachableStore` mixin + `attach_store` context manager |

## PUBLIC API

From `__init__.py`:
- `Sampler`, `SamplerType` (sampler.py) — abstract base + enum (TOP_P, TOP_K, GREEDY, BASIC)
- `BasicSampler`, `GreedySampler`, `TopKSampler`, `TopPSampler` (sampler.py) — distributed samplers operating on TP-sharded logits

From `decode.py`:
- `decode_text(input_iter, tokenizer, model, ...)` — full decode loop from text strings; handles batching, PP pipelining, micro-batch DP round-robin, benchmarking, and `broadcast_tensors` for final output
- `decode_tokenized(input_ids, input_mask, model, ...)` — same loop but from pre-tokenized tensors; used by `run_generate.py`
- `broadcast_tensors(tensors, group_src, group)` — broadcasts tensors across PP ranks using `dist.broadcast_object_list` for metadata + `dist.broadcast` for storage

From `generate_store.py`:
- `Store` — `defaultdict` subclass for GPU-side state cache (avoids recomputing KV-cache across PP stages)
- `AttachableStore` — mixin for `nn.Module`; `get_local_store()` returns per-module store if attached
- `attach_store(model, store)` — context manager that temporarily attaches a Store to all `AttachableStore` submodules

## CONVENTIONS

- **Inference-only**: all decode functions use `@torch.inference_mode()`; `Store` asserts `self.training is False`
- **PP-aware**: `decoder_input_rank` / `decoder_logit_rank` from `get_min_max_rank` determine which PP rank owns tokenization/logit selection; non-owner ranks pass `TensorPointer` references
- **TP sampling**: all samplers receive **vocab-sharded** logits `[batch, vocab_per_shard]`. They use `all_to_all` to regroup by batch shard, compute in full vocab space, then `all_gather_batches` to produce full-batch output
- **Pipeline state**: `PipelineEvalBatchState` manages P2P communication between decoder input/logit ranks; `microbatches_activations_to_send/recv` track pending communications
- **`all_gather_batches` (sampler.py:10)** — handles unequal batch splits across TP ranks via `in_split`/`out_split`
- **`SamplerType`** — used in `GenerationArgs.sampler` config field; deserialized from strings

## ANTI-PATTERNS

- **decode.py has 14 `TODO @thomasw21` markers** — most critically: no stop condition (line 370/688), P2P access via `model.p2p` is fragile (line 570), only decoder-input rank yields real tensors (others get `TensorPointer`, lines 212/520/802)
- **sampler.py:103** — `TODO: We're assuming that TensorColumnLinear shards in a specific manner, i.e. rank 0 gets the first`. Hardcoded offset `dist.get_rank(self.pg) * vocab_per_shard` breaks if TP sharding order changes
- **No KV-cache support**: `use_cache` raises `NotImplementedError` (decode.py:294). Every iteration recomputes full logits from scratch — massively inefficient for long sequences
- **`get_position_ids` (decode.py:160)** — uses a loop over batch dim for non-padding rows. Purely CPU-side computation; should be fully vectorized
- **`decoder_input_rank` == `decoder_logit_rank` fast path**: only handles the trivial case; the complex `nb_send` counting logic for the multi-rank case is fragile and lacks a diagram (TODO line 627)
