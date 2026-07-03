# MODELS — nanotron/src/nanotron/models/

**5 files, 4342 lines total.** All model architectures live here. Each model file is a full-stack definition: embedding, rotary, attention, MLP, decoder block, loss, and the training wrapper.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `__init__.py` | 2 | Re-exports: `NanotronModel`, `DTypeInvariantTensor`, `build_model`, `check_model_has_grad`, `init_on_device_and_dtype` |
| `base.py` | 343 | `NanotronModel(ABC, LoggingCollectorMixin)` — abstract base. Defines `get_named_params_with_correct_tied`, PP block ordering contract, parameter setup. Also `build_model` factory, `init_on_device_and_dtype` context manager, `check_model_has_grad` |
| `llama.py` | 1224 | 12 classes: RotaryEmbedding, LlamaRotaryEmbedding, GLUActivation, MLP, CoreAttention, CausalSelfAttention, LlamaDecoderLayer, Embedding, LlamaModel, Loss, LossWithZLoss, LlamaForTraining |
| `qwen.py` | 1091 | 11 classes: same pattern as llama + Qwen2MoELayer (MoE support). Highest coupling: **22 nanotron imports**. References `llama3_ring_attention`. |
| `starcoder2.py` | 1682 | Largest. 2 attention variants: MQA (`CausalSelfMQA`) + GQA (`CausalSelfGQA`). Custom `_MQAColumnLinearReduceScatterAsyncCommunication` autograd function for async TP comm. |

## PUBLIC API (`__init__.py`)

- `NanotronModel` — ABC all training models inherit from
- `DTypeInvariantTensor` — tensor subclass that preserves dtype
- `build_model` — factory: instantiates model from config, sets up PP blocks
- `check_model_has_grad` — verifies all params have gradient
- `init_on_device_and_dtype` / `ignore_init_on_device_and_dtype` — device/dtype context managers (in `base.py`, re-exported)

## CONVENTIONS

- **PipelineBlock wrapping**: Every model wraps core modules (embedding, decoder layers, loss) in `PipelineBlock` for PP. Block `module_input_keys`/`module_output_keys` define inter-stage data flow.
- **TP linear layers**: `TensorParallelColumnLinear` / `TensorParallelRowLinear` — **pass full dims**, they shard internally. Never pass sharded dims.
- **~70% structural duplication** across llama.py / qwen.py / starcoder2.py: attention / MLP / embedding / loss patterns repeat with minor variations (MQA vs GQA, MoE vs dense, rotary style). Adding a new arch means ~1000+ lines of boilerplate.
- **Config coupling**: Each model imports its config dataclass from `nanotron.config.models_config`: `LlamaConfig`, `Qwen2Config`, `Starcoder2Config`, plus `MoEConfig`, `RandomInit`, `SpectralMupInit`, `ExistingCheckpointInit`.
- **Tensor shape comments**: Required on all attention paths. Pattern `# [batch, seq, hidden]`.
- **Loss**: Two variants per model — `Loss` (standard CE) and `LossWithZLoss` (Z-loss stabilization). Both use `sharded_cross_entropy` from `parallel.tensor_parallel.functional`.
- **FLOPS counter**: Each model has `get_flops()` for MFU computation.
- **Generation**: llama.py and starcoder2.py use `AttachableStore` mixin for generation KV cache.

## ANTI-PATTERNS

- **`print()` in llama.py:104** — `print("Initializing rotary embeddings...")` should be `log_rank()`. Only violation in library code.
- **Model duplication**: llama / qwen / starcoder2 share ~70% structural similarity. Consider a model registry / builder to eliminate ~3000 lines of boilerplate.
- **TODO density**: ~45 markers across 4 files. `@thomasw21`: ~14 (starcoder2: 8, llama: 6). `@nouamane`: ~15. `@nouamanetazi`: ~1. Common themes: refactor defaults, support SFT/masking, fix cpu-gpu sync, placeholder FLOPS.
- **starcoder2.py complexity**: Largest file (1682 lines), highest TODO count, custom autograd function for async TP comm. Primary refactor target.
- **qwen.py coupling**: 22 nanotron imports (vs ~16 for llama/starcoder2) due to MoE + ring attention + extra config types.
