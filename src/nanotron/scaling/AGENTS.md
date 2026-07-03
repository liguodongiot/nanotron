# SCALING — `src/nanotron/scaling/`

**1 file, 248 total lines** | µTransfer (Maximal Update Parametrization) initialization + LR scaling.

## OVERVIEW

Implements spectral µTransfer ("A Spectral Condition for Feature Learning", Greg Yang et al., arXiv:2310.17813) for scaling up neural networks. Enabled via `use_mup: true` in YAML config — no code changes required in model definitions. Two parameterization strategies: `StandardParametrizator` (fixed std) and `SpectralMupParametrizator` (fan-in/fan-out aware spectral init). Each has a corresponding `LearningRateForParametrizator` subclass for per-parameter LR scaling.

## STRUCTURE

| File | Lines | Role |
|------|-------|------|
| `parametrization.py` | 248 | `Parametrizator` hierarchy + `LearningRateForParametrizator` hierarchy |

## PUBLIC API

- `Parametrizator` (base) — dispatches `parametrize(param_name, module)` based on module type via `MODULE_TO_PARAMETRIZE` dict
- `StandardParametrizator` — normal init with configurable `std`, optional depth scaling (`NUM_LAYERS`, `LAYER_INDEX`)
- `SpectralMupParametrizator` — spectral µTransfer init: `σₗ = Θ(1/√nₗ₋₁ min{1, √(nₗ/nₗ₋₁)})`. TP-aware: adjusts fan-in/fan-out for `ColumnLinear` vs `RowLinear`
- `LearningRateForSP` — uniform LR for all params
- `LearningRateForSpectralMup` — per-param LR: `ηₗ = Θ(nₗ/nₗ₋₁)`. TP-aware fan ratio scaling

## CONVENTIONS

- **Entry point**: configured via `config.model.init_method.scaling_method` in YAML. `use_mup: true` selects `SpectralMupParametrizator`
- **TP-aware**: `TensorParallelColumnLinear` fan_out is multiplied by `world_size`; `TensorParallelRowLinear` fan_in is multiplied by `world_size`. Corrects for the sharded dimension
- **Layer norm / embedding init**: explicitly excluded from µTransfer — free to set independently (fill 1 / zero_ / normal)
- **Module dispatch**: `_parametrize_*` methods called by module type. Row-linear weights get `std / scaling`, column-linear get `std` directly
- **Supported modules**: `TensorParallelColumnLinear`, `TensorParallelRowLinear`, `TensorParallelEmbedding`, `TritonRMSNorm`, `LlamaRMSNorm`, `GroupedMLP`, `Router`, `nn.Linear`

## ANTI-PATTERNS

- **`_compute_spectral_std` uses `init._calculate_fan_in_and_fan_out`** — private torch API (`torch.nn.init._calculate_fan_in_and_fan_out`), no public alternative exists yet
- **`StandardParametrizator` TODO markers**: `@nouamane` flagged using `trunc_normal_` instead of `normal_` (lines 62, 75, 106). No current truncation — may cause outlier weights at initialization
- **`LAYER_INDEX` scaling** (line 94): `raise NotImplementedError` — option declared in enum but not implemented. Will crash if selected
- **`SpectralMupParametrizator` skips `GroupedMLP` and `Router`** — MoE modules are handled only by `StandardParametrizator`. Using µTransfer with MoE init falls back to normal init for these module types
