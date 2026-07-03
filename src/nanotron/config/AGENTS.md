# AGENTS.md — `src/nanotron/config/`

**Configuration module** — all training, model, parallelism, and evaluation config dataclasses. Entry point for YAML/CLI-driven training setup. Consumed by `trainer.py`, all model builders, data loaders, serialization, and eval runners.

## OVERVIEW

6 files, 1315 lines total. Central `Config` dataclass (~700 lines) aggregates 12+ sub-config sections. Deserialized via `dacite` from YAML or Python files. Every distributed component depends on this module.

## STRUCTURE

```
__init__.py             (  5 lines) — Star re-exports (no __all__)
config.py               (701 lines) — 14 dataclasses: Config (root), BenchArgs, LoggingArgs,
                                       MetricsLoggingArgs, DataArgs, DatasetStageArgs,
                                       CheckpointsArgs, GeneralArgs, ProfilerArgs, ModelArgs,
                                       TokenizerArgs, TokensArgs, LRSchedulerArgs, OptimizerArgs,
                                       S3UploadArgs, GenerationArgs, PretrainDatasetsArgs,
                                       SFTDatasetsArgs, NanosetDatasetsArgs
                                       + get_config_from_file(), get_config_from_dict()
models_config.py        (292 lines) — LlamaConfig, Qwen2Config, Starcoder2Config, MoEConfig,
                                       RandomInit, SpectralMupInit, ExistingCheckpointInit,
                                       NanotronConfigs type alias
lighteval_config.py     (144 lines) — LightEvalConfig, LightEvalSlurm, LightEvalLoggingArgs,
                                       LightEvalTasksArgs, LightEvalWandbLoggerConfig
parallelism_config.py   ( 53 lines) — ParallelismArgs (dp/pp/tp/cp/ep)
utils_config.py         (120 lines) — serialize(), cast_str_to_torch_dtype(),
                                       cast_str_to_pipeline_engine(), RecomputeGranularity,
                                       InitScalingMethod enums, str_to_dtype/dtype_to_str dicts
```

## PUBLIC API

| Symbol | File | Kind | Role |
|--------|------|------|------|
| `Config` | `config.py` | `@dataclass` | Root config — 12 optional sub-config fields (general, parallelism, model, tokenizer, checkpoints, logging, tokens, optimizer, data_stages, profiler, lighteval, s3_upload). Properties: `global_batch_size`, `global_batch_size_in_tokens`. Methods: `save_as_yaml()`, `load_from_yaml()`, `as_dict()` |
| `get_config_from_file()` | `config.py` | function | Deserialize YAML → Config via `dacite.from_dict`. Accepts `config_class`, `model_config_class` overrides |
| `get_config_from_dict()` | `config.py` | function | Deserialize dict → Config with type hooks for `torch.dtype`, `PipelineEngine`, `TensorParallelLinearMode`, enums |
| `ParallelismArgs` | `parallelism_config.py` | `@dataclass` | TP/PP/DP/CP/EP sizes, `pp_engine` (1f1b/afab), `tp_mode` (all_reduce/reduce_scatter), `recompute_layer` |
| `LlamaConfig` | `models_config.py` | `@dataclass` | Llama architecture params (hidden_size, num_layers, num_heads, rope, z_loss...) |
| `Qwen2Config` | `models_config.py` | `@dataclass` | Qwen2 architecture + MoE sub-config, sliding window, flex attention mask, no_rope_layer, fused ops flags |
| `Starcoder2Config` | `models_config.py` | `@dataclass` | Starcoder2 arch params (GQA/MQA, global_attn_layers, sliding window) |
| `MoEConfig` | `models_config.py` | `@dataclass` | MoE sub-config: num_experts, top_k, intermediate sizes, router_aux_loss_coef, token_dispatcher_type |
| `NanotronConfigs` | `models_config.py` | `Union` | `Union[LlamaConfig, Starcoder2Config, Qwen2Config, Any]` — type alias for model configs |
| `LightEvalConfig` | `lighteval_config.py` | `@dataclass` | Eval config: parallelism, tasks, generation params, slurm, wandb, eval_interval |
| `serialize()` | `utils_config.py` | function | Recursive dataclass → dict with type conversions (Path→str, enum→name, dtype→str) |
| `cast_str_to_torch_dtype()` | `utils_config.py` | function | `"bfloat16"` → `torch.bfloat16` via `str_to_dtype` dict |
| `cast_str_to_pipeline_engine()` | `utils_config.py` | function | `"afab"` → `AllForwardAllBackwardPipelineEngine()`, `"1f1b"` → `OneForwardOneBackwardPipelineEngine()` |
| `RecomputeGranularity` | `utils_config.py` | `Enum` | `SELECTIVE` / `FULL` — recomputation granularity |
| `InitScalingMethod` | `utils_config.py` | `Enum` | `NONE` / `NUM_LAYERS` / `LAYER_INDEX` / `MODEL_SCALE` — parameter init scaling |

## CONVENTIONS

- **All configs are `@dataclass`** with validation in `__post_init__` — sets defaults if None, asserts invariants
- **Deserialization pipeline**: YAML → `yaml.load()` → dict → `dacite.from_dict()` with type hooks for torch/PipelineEngine/enums
- **Singleton root `Config`**: all sub-configs are `Optional[...]` fields; consumers check `is not None` before use
- **Sub-config default resolution**: `ParallelismArgs.__post_init__` sets conservative defaults (afab, all_reduce) if None
- **Model config identification**: each model config has a boolean discriminator field (`is_llama_config`, `is_qwen2_config`, `is_starcoder2_config`) to differentiate in YAML → Python deserialization
- **Private attrs with `_` prefix**: `_is_using_mup`, `_attn_implementation`, `_fused_rotary_emb` — set by `__post_init__`, not serialized (no leading `_` in yaml)
- **Absolute imports only**: `from nanotron.config.xxx import Yyy`

## ANTI-PATTERNS

- `config.py:586-606` — `print()` for CLI config dump (should use `log_rank()` per project convention)
- `config.py:277` — `consumed_train_samples` in `GeneralArgs` is legacy, marked `# TODO: remove this`
- `__init__.py` uses star imports (`from nanotron.config.config import *`) without `__all__` — pollutes namespace
- `lighteval_config.py:120-121` — `eval_config_override` field declared twice (str + Path, both `None` default). Last declaration wins; first is dead code
- `Config.__post_init__` (464 lines) — grows with every feature; no mechanism to split cross-field validation across sub-configs
