# KNOWLEDGE BASE — examples/llama

## OVERVIEW

Weight conversion tools between HuggingFace (HF) and nanotron for Llama/Qwen2 architectures. Bidirectional: HF→nanotron (`convert_hf_to_nanotron.py`) and nanotron→HF (`convert_nanotron_to_hf.py`), with shared mapping utilities in `convert_weights.py`. Handles fused qkv/gate_up projections, rotary embedding style differences (GPT-J interleaved vs GPT-NeoX half-split), and TP-sharded weights (tensor parallel >1). Tests verify logits match before/after conversion. Part of `make test`.

## STRUCTURE

```
examples/llama/
├── __init__.py                       # Empty package marker
├── convert_hf_to_nanotron.py         # HF → nanotron weight converter (entry: torchrun)
├── convert_nanotron_to_hf.py         # nanotron → HF weight converter (entry: torchrun)
├── convert_weights.py                # Shared: weight/config mapping + model loader
├── README.md                         # VSCode test debugging instructions
├── requirements.txt                  # transformers==4.39.3
└── tests/
    ├── test_conversion.py            # 5 distributed tests (TP=1 or TP=2)
    └── utils.py                      # sys.path helper for test imports
```

## PUBLIC API

| File | Key Symbols | Role |
|------|-------------|------|
| `convert_hf_to_nanotron.py` | `convert_hf_to_nt()`, `get_nanotron_config()`, `convert_checkpoint_and_save()` | Load HF `LlamaForCausalLM`, create nanotron `LlamaForTraining`/`Qwen2ForTraining`, copy weights via `get_weight_mapping()`, save with `save_weights()`. Handles q/k/v→qkv_proj, gate+up→gate_up_proj, rotary interleave. |
| `convert_nanotron_to_hf.py` | `convert_nt_to_hf()`, `get_hf_config()`, `convert_checkpoint_and_save()`, `check_converted_model_generation()` | Inverse: split qkv_proj→q/k/v, gate_up_proj→gate/up, save HF model, verify with `model.generate()`. Supports `--config_cls` (`LlamaConfig`/`Qwen2Config`). |
| `convert_weights.py` | `get_weight_mapping()`, `get_config_mapping()`, `make_parallel_config()`, `load_nanotron_model()` | Bidirectional param name map (nt↔hf with multi-key handling for fused projs), config field map, `ParallelismArgs` builder, model factory with checkpoint loading. |
| `tests/test_conversion.py` | `test_nt_to_hf`, `test_hf_to_nt` (+parametrized `SmolLM2-135M`), `test_nt_to_hf_with_files`, `test_hf_to_nt_with_files`, `test_composed_conversion`, `test_tensor_parallel_conversion` | Each follows two-function distributed pattern (`test_*` + `_test_*`). Assert `torch.testing.assert_allclose(logits, atol=0.03)`. Roundtrip test verifies state_dict identity. TP test (tp=2) verifies sharded→unsharded correctness. |

## CONVENTIONS

- **Fused projections**: nanotron bundles Q/K/V→`qkv_proj` and gate/up→`gate_up_proj`; HF separates them. `get_weight_mapping()` returns multi-key entries for fused params.
- **Rotary interleave**: nanotron uses GPT-J style (interleaved even/odd dims); HF Llama uses GPT-NeoX style (first half, second half). `_handle_attention_block` in both converters permutes via `view(2, d_qk//2, -1).transpose(0,1)`.
- **Config mapping**: `get_config_mapping()` provides bidirectional field translation (e.g. `hidden_size↔hidden_size`, `num_key_value_heads↔num_key_value_heads`).
- **Qwen2 support**: Both converters support Qwen2 via `--config_cls Qwen2Config` and `NanotronQwen2Config`. `convert_weights.py` dispatches to `Qwen2ForTraining` vs `LlamaForTraining`.
- **Single-process conversion**: All converters run with `tp=1, pp=1, dp=1`, except `test_tensor_parallel_conversion` which saves with tp=2 then loads with tp=1.
- **Test pattern**: Distributed test convention (`test_*` → `init_distributed(tp,dp,pp)(_test_*)`). Tests use `TestContext` for auto-cleanup temp dirs.
- **make test**: Installs `transformers==4.39.3` then runs `pytest examples/llama/tests/`.

## ANTI-PATTERNS

- **`test_conversion.py.orig`** — stale backup file committed to repo. Remove.
- **Fragile model selection** — `NT_MODEL_INSTANCE = Qwen2ForTraining` is hardcoded at module top; switching to Llama requires manual toggle.
- **`transformers==4.39.3` pin** — may break with newer/older transformers versions. No version range.
- **Only tp=1 roundtrip tested** — composed conversion and file-based tests all run with tp=1. TP>1 tested only via one-way comparison.
- **No CI for conversion tests** — `make test` requires GPU (CUDA) and is not run on PR CI.
- **Pretrained model test downloads** — `test_hf_to_nt(..., model_name="HuggingFaceTB/SmolLM2-135M")` requires internet and HF token. Not guarded by `@pytest.mark.skipif`.
- **Manual RoPE handling** — interleave/deinterleave logic in both converters must match exactly; mismatch causes silent weight corruption.
