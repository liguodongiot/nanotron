# SERIALIZE — Checkpoint Save/Load (`src/nanotron/serialize/`)

**7 files, 1,372 total lines** | safetensors-based; topology-agnostic checkpoint format.

## OVERVIEW

Save/load all training state: model weights, optimizer states (ZeRO-0/-1), LR scheduler, random states, training metadata. Design principle: **one tensor = one `.safetensors` file**; topology-agnostic so checkpoints transfer across TP/PP/DP grid changes. Central entry point is `save()` in `main.py`; `load_weights`/`load_optimizer` handle resumption with potentially different parallelism configs.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `__init__.py` | 6 | Star-imports all submodule public symbols |
| `main.py` | 284 | `save()` orchestrator + `parse_ckpt_path()` (S3-aware checkpoint path resolution) |
| `metadata.py` | 196 | `TrainingMetadata`, `DataStageMetadata`, `CheckpointMetadata`, `TensorMetadata` dataclasses; JSON serialization |
| `optimizer.py` | 370 | `save_optimizer`, `load_optimizer`, `save_lr_scheduler`, `load_lr_scheduler`; topology-agnostic optimizer state remapping |
| `random.py` | 38 | `save_random_states` / `load_random_states` — pickle-based (per-rank `.pt` files) |
| `utils.py` | 84 | `ObjectType` enum, `get_path` (safetensors path builder), `merge_and_shard_tp_tensors` |
| `weights.py` | 394 | `save_weights` / `load_weights`; safetensors per-tensor format; `get_checkpoint_paths_list` |

## PUBLIC API

Exported via `__init__.py` (star-imports from all submodules):

| Symbol | Source | Signature / Role |
|--------|--------|------------------|
| `save()` | `main.py:49` | `(config, model, optimizer, lr_scheduler, parallel_context, training_metadata, root_folder, ...) -> None`. Orchestrates full checkpoint dump. Optional flags: `should_save_model/optimizer/lr_scheduler/config`. Runs sanity checks (tensor sync across DP/CP, tied-param sync). |
| `parse_ckpt_path()` | `main.py:207` | `(config, parallel_context) -> Optional[Path]`. Resolves `resume_checkpoint_path`; downloads from S3 via `S3Mover` if needed. Supports `latest.txt` symlink pattern. |
| `save_weights()` | `weights.py:30` | Per-tensor safetensors dump. One file per (param_name, pp_rank, tp_rank, exp_rank). Tied params saved only by rank 0 of tied group. |
| `load_weights()` | `weights.py:189` | Loads into model from safetensors. Handles TP topology changes: falls back to globbing all shards + `merge_and_shard_tp_tensors`. Returns `param_shard_metadata` for optimizer loading. |
| `save_optimizer()` | `optimizer.py:41` | ZeRO-aware: Zero-0 saves only DP-0; Zero-1 each DP saves its shard. Writes `optimizer_config.json` (parallelism topology + param offsets). Uses `torch.save` (not safetensors). |
| `load_optimizer()` | `optimizer.py:149` | Topology-agnostic optimizer load. Merges DP shards (ZeRO-1), remaps TP tensor shards, then reshard for current DP. Calls `merge_dp_shard_in_zero1_optimizer` from `optim.zero`. |
| `save_meta()` | `metadata.py:160` | Rank-0 writes `CHECKPOINT_FILE_NAME` JSON: version, tp/dp/cp sizes, `TrainingMetadata`. |
| `load_meta()` | `metadata.py:182` | Loads + validates checkpoint version (`<= CHECKPOINT_VERSION`). |
| `save_random_states()` | `random.py:10` | Per-rank `torch.save` of `RandomStates` to `random/tp-{r}-of-{s}_dp-{r}-of-{s}_pp-{r}-of-{s}.pt`. |
| `load_random_states()` | `random.py:27` | Loads per-rank random state. **Assumes same topology.** |
| `state_dict_to_device()` | `optimizer.py:132` | Moves optimizer state dict CPU→GPU (called before loading to avoid OOM). |
| `get_checkpoint_paths_list()` | `weights.py:322` | Returns all paths the current process touches. Used by S3 uploader. |
| `TensorMetadata` | `metadata.py:99` | Dataclass: `version`, `local_global_slices_pairs` (`Tuple[SlicesPair, ...]`), `unsharded_shape`. Serialized as safetensors file metadata. |
| `TrainingMetadata` | `metadata.py:43` | Top-level: `consumed_train_samples`, `last_train_step`, `data_stages` (list of `DataStageMetadata`). |
| `ObjectType` | `utils.py:13` | Enum: `MODEL`, `OPTIMIZER`, `LR_SCHEDULER`. Used in filename generation. |

## CONVENTIONS

- **One safetensors file per tensor**: `model_{param_name}_pp-rank-{r}-of-{s}_tp-rank-{r}-of-{s}[_exp-rank-{r}-of-{s}].safetensors`. Expert-sharded tensors include `exp-rank`; non-expert omit it.
- **Topology-agnostic design**: weights store `TensorMetadata` (slices + unsharded shape) in safetensors metadata JSON. On load with different TP/PP, glob all shards → reconstruct unsharded tensor → re-shard for current topology.
- **ZeRO-0 vs ZeRO-1**: Zero-0 replicates optimizer states across DP → only DP-0 saves. Zero-1 shards across DP → every DP saves its slice. `optimizer_config.json` records DP offsets for reassembly.
- **Tied parameters**: only rank 0 of the tied-parameter group saves/loads weights. Tied optimizer states are synced across the tied group (sanity-checked in `save()`).
- **Optimizer format**: `torch.save` (`.pt`), not safetensors. States are `dict` with `"state"`, `"param_groups"`, `"names"`. LR scheduler uses same `.pt` format.
- **Random states**: `torch.save` pickle (not safetensors). Each rank saves its own `RandomStates` object.
- **S3 integration**: `parse_ckpt_path()` downloads from S3 via `S3Mover` if `resume_checkpoint_path` is remote. `latest.txt` indirection supported.
- **Sanity checks in `save()`**: model params sync across `dp_cp_pg`, tied params sync across tie-group, optimizer states sync for non-ZeRO optimizers.
- **`Save` exception handling**: each component (config/model/optimizer/scheduler) wrapped in try/except with `log_rank(ERROR)`. Non-fatal components continue on error.

## ANTI-PATTERNS

- **Random states assume same topology** (`random.py:28`): load path hardcodes current TP/DP/PP ranks. Loading with different topology will fail. TODO @thomasw21.
- **Random states use pickle** (`random.py:23,35`): `torch.save(random_states, filename)` — not safetensors. Security + portability concerns.
- **`main.py:183` FIXME @thomasw21**: sanity check moves optimizer states to CUDA with `.to("cuda")` just for comparison. Wastes memory/bandwidth.
- **`main.py:222` TODO @thomasw21**: `latest.txt` path structure needs typing — currently reads to `int` with no validation.
- **`weights.py:64` TODO @thomasw21**: tied-weight save always uses rank 0 — no rotation for load balancing.
- **`weights.py:159,262` TODO @thomasw21**: TP topology change doesn't slice — currently loads entire unsharded tensor then re-shards. Could optimize to load only the needed slice.
- **`weights.py:278` TODO @thomasw21**: shard-fallback glob logic replicates `get_path` logic — should be unified.
- **`weights.py:53` TODO @nouamanetazi**: buffers (non-param tensors) are not saved — `model.state_dict()` includes buffers but they're silently skipped.
- **`optimizer.py:333` TODO @thomasw21**: no optimizer type compatibility check on load — loading a different optimizer's state dict silently corrupts.
- **`optimizer.py:216`**: does not handle different PP ranks saving different optimizer state keys. Assumes all keys present in all shards.
- **`optimizer.py:54-55`**: TODO comments about saving param groups — currently assumes only trainable params matter. LR scheduler asserts lambdas == param groups count.
- **Safetensors naming bug**: `weights.py:281` references `scripts/fix_checkpoint_bad_naming.py` for bad `.safetensors` appearing mid-filename.
