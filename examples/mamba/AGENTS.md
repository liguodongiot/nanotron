# KNOWLEDGE BASE — examples/mamba

## OVERVIEW

Mamba: full from-scratch implementation of a state-space model (no attention). Self-contained example showing how to add an entirely new architecture outside `src/nanotron/models/`. Uses nanotron's parallelism infrastructure (TP linear sharding, PP pipeline blocks, DP) but implements all model logic locally.

## STRUCTURE

```
mamba/
├── README.md                       # Quickstart + known bug workaround
├── mamba.py                        # Core model: Mamba SSM, decoder, Loss, MambaForTraining
├── trainer.py                      # MambaTrainer extends DistributedTrainer
├── config.py                       # MambaModelConfig, MambaInit, MambaConfig
├── selective_scan_interface.py     # CUDA kernel wrapper (selective_scan_cuda, causal_conv1d_cuda)
├── run_generate.py                 # Inference entry point
├── train_mamba.py                  # Training entry point (torchrun + YAML)
├── convert_hf_to_nanotron.py       # HuggingFace Mamba -> nanotron weights
├── convert_nanotron_to_hf.py       # nanotron -> HuggingFace Mamba weights
├── create_config_mamba.py          # Programmatic YAML config generator
├── config_mamba.yaml               # Example training config
├── train_mamba.sh                  # 8-GPU training launcher
├── run_multinode.sh                # Slurm multi-node launcher (HF-cluster paths)
├── requirements.txt                # causal-conv1d, mamba-ssm, flash-attn, einops
└── assets/loss_mamba.png           # Training loss plot
```

## PUBLIC API

From `mamba.py` (all symbols used by trainer and entry points):

| Symbol | Kind | Role |
|--------|------|------|
| `Mamba` | class (nn.Module) | Single SSM layer: in_proj, conv1d, selective scan, out_proj. Forward + step (incremental decode). Uses `TensorParallelColumnLinear`/`TensorParallelRowLinear`. |
| `MambaDecoderLayer` | class (nn.Module) | Wraps `Mamba` with pre-normalization (LayerNorm or RMSNorm), fused add-norm support. |
| `MambaModel` | class (nn.Module) | Full model: Embedding -> Nx MambaDecoderLayer -> FinalNorm -> LM head -> CastToFP32. `PipelineBlock` for every stage. |
| `MambaForTraining` | class (NanotronModel) | `MambaModel` + `Loss` pipeline block. `init_model_randomly()` initializes all params (TP-aware kaiming, S4D init for A_log, dt_init). `get_embeddings_lm_head_tied_names()` returns embed/head weight tie targets. |
| `Loss` | class (nn.Module) | Cross-entropy via `sharded_cross_entropy` + masked mean. |
| `Embedding` | class (nn.Module) | `TensorParallelEmbedding` wrapper with generation cache for `past_length`. |

From `config.py`:
- `MambaModelConfig` — SSM-specific fields (d_model, num_hidden_layers, ssm_cfg, rms_norm, fused_add_norm, residual_in_fp32, pad_vocab_size_multiple)
- `MambaInit` — initialization hyperparams (initializer_range, rescale_prenorm_residual, n_residuals_per_layer)
- `MambaConfig` — extends `Config` with `model: ModelArgs` wrapping `MambaModelConfig` + `MambaInit`/`ExistingCheckpointInit`

From `trainer.py`:
- `MambaTrainer(DistributedTrainer)` — overrides `_mark_tied_parameters` (ties embeddings+lm_head plus all non-sharded params across TP) and `_load_model_checkpoint` (supports `ExistingCheckpointInit` reload or `MambaInit` random init + all_reduce sync)

From `selective_scan_interface.py`:
- `selective_scan_fn(u, delta, A, B, C, ...)` — custom autograd Function wrapping `selective_scan_cuda.fwd/bwd`
- `mamba_inner_fn(d_inner, tp_pg, xz, conv1d_weight, ...)` — fused conv1d + SSM forward/backward via `MambaInnerFn` (custom autograd). TP-aware: splits x/z channels by tp_pg.size().
- `selective_scan_ref(...)` / `mamba_inner_ref(...)` — pure-Python reference implementations

## CONVENTIONS

- **Custom config chain**: `MambaConfig.model.model_config` holds `MambaModelConfig` — matches root `Config` pattern but uses custom dataclasses
- **Init dispatch**: `_load_model_checkpoint` checks `isinstance(self.config.model.init_method, MambaInit)` for random init vs `ExistingCheckpointInit` for pretrained reload
- **TP in Mamba layer**: conv1d, dt_proj, A_log, D all split via `create_sharded_parameter_from_config(split_dim=0)`. `in_proj`/`x_proj`/`out_proj` use `TensorParallelColumnLinear`/`TensorParallelRowLinear`. Selective scan kernel receives `tp_pg` and splits x/z channels manually.
- **PP**: Every module wrapped in `PipelineBlock`. `MambaModel` builds explicit block list with `p2p`, `module_builder`, `module_input_keys`, `module_output_keys`.
- **Weight tying**: Embedding and LM head tied via `get_embeddings_lm_head_tied_names()`. All non-sharded non-tied params synced across TP group in `_mark_tied_parameters`.
- **Generation**: `Mamba.step()` for single-token decoding. `Embedding` tracks `past_length` in `AttachableStore`.
- **Init formulas**: S4D real init for A_log (log of arange), dt_proj.bias softplus-inverted to [dt_min, dt_max]. Out_proj weights scaled by `1/sqrt(N * n_layers)` for GPT-2 style residual scaling.
- **Import path hack**: `train_mamba.py` appends `../..` to sys.path to import `run_train.get_dataloader`.
- **Loss normalization**: `masked_mean(loss, label_mask)` sum-divides by active tokens, not total tokens.

## ANTI-PATTERNS

- **No tests** — unlike `examples/doremi/` which has 5 unit tests. This is a full implementation with zero test coverage.
- **HF-cluster hardcoding** — `run_multinode.sh` embeds HF cluster partition names and paths (not portable).
- **`get_block_compute_costs` stub** — returns all-1 weights for PP load balancing. Not calibrated.
- **`get_flops_per_sec` manually computed** — hardcodes SSM FLOP formula (9 * L * d_state * d_model per layer). Does NOT use `nanotron.scaling.flops`.
- **No `setup.py`/isolated package** — relies on `sys.path` hack in entry points. Cannot `pip install -e` the example standalone.
- **`train_mamba.sh` hardcodes 8 GPUs** — assumes single node with `nproc_per_node=8`, no dynamic GPU count detection.
- **`config_mamba.yaml` dtype mismatch** — config uses `"float32"` string but `MambaModelConfig.dtype` field also exists; could conflict with `ModelArgs.dtype` cast logic.
- **Loss layer on separate PP stage** — `Loss` is a `PipelineBlock` on potentially different PP rank than `lm_head`. Adds P2P communication for every loss computation, including at non-last PP stages where loss is unused.
- **Bias in `TensorParallelColumnLinear`/`RowLinear`** — `Mamba.__init__` passes `bias=False` to all TP linear layers (correct), but the pattern is fragile if someone adds bias later without sharding it.
