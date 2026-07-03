# DOREMI EXAMPLE — nanotron

**DoReMi:** Domain Reweighting with Minimax Optimization (arxiv:2305.10429).
**Model:** LLaMA (reuses `src/nanotron/models/llama.py` via `nanotron.models.llama.LlamaModel`).
**Most tested example in the project** — 5 dedicated unit tests.

## OVERVIEW

Full reference implementation of the DoReMi algorithm for domain-weighted training. Trains a small reference model with uniform domain sampling, then a proxy model with dynamically reweighted domain losses via exponentiated gradient. Conceptually standalone — wraps core LlamaModel with complete custom training framework.

## STRUCTURE

```
examples/doremi/
├── README.md                         # Algorithm docs + usage
├── requirements.txt                  # Extra deps (wandb, etc.)
├── train_reference.py                # Entry: train ref model with uniform domain sampling
├── train_doremi.py                   # Entry: train proxy model with DoReMi algorithm
├── utils.py                          # Shared helpers for both entry points
├── configs/                          # 4 YAML configs
│   ├── config_280m_llama.yaml        # 280M reference model
│   ├── config_280m_llama_proxy.yaml   # 280M proxy model
│   ├── config_2.8b_llama.yaml        # 2.8B reference model
│   └── config_2.8b_llama_with_tuned_weights.yaml  # 2.8B with pretuned domain weights
├── doremi/                           # Core Doremi subpackage
│   ├── config.py                     # DoReMiConfig (extends Config)
│   ├── doremi_context.py             # DoReMiContext dataclass
│   ├── dataloader.py                 # DoReMi-aware sampling + collation
│   ├── loss.py                       # DRO loss + per-domain excess loss
│   ├── llama.py                      # 3 custom model wrappers
│   ├── trainer.py                    # DoReMiTrainer + ReferenceTrainer
│   └── utils.py                      # masked_mean, compute_domain_weights
├── tests/                            # 5 unit tests
│   ├── test_doremi_context.py
│   ├── test_doremi_dataloader.py
│   ├── test_doremi_loss.py
│   ├── test_doremi_sampler.py
│   ├── test_doremi_utils.py
│   └── utils.py                      # Shared test helpers
└── assets/                           # Diagrams
```

## PUBLIC API (doremi/ package)

| Module | Key Symbols | Role |
|--------|-------------|------|
| `config.py` | `DoReMiConfig` | Extends `Config` with `domain_names`, `domain_weights`, `ref_model_resume_checkpoint_path`, `step_size`, `smoothing_param` |
| `doremi_context.py` | `DoReMiContext` | Dataclass: maintains domain weight state + history |
| `dataloader.py` | `DistributedSamplerForDoReMi`, `DataCollatorForCLM`, `get_dataloader` | Per-domain batch sampling weighted by dynamic weights; collator passes `domain_idxs`; loader wraps generator computing ref model losses on-the-fly |
| `loss.py` | `DomainLossForProxyTraining`, `CrossEntropyWithPerDomainLoss`, `DoReMiLossForProxyTraining` | Excess loss vs reference, exponentiated gradient updates, DRO loss = weighted sum of normalized excess losses |
| `llama.py` | `LLaMaForInference`, `LlamaForDoReMiTraining`, `LlamaReferenceForTrainingWithPerDomainLoss` | 3 wrappers: per-token losses for ref model, proxy model with DRO loss, CE loss + per-domain metrics |
| `trainer.py` | `DoReMiTrainer`, `ReferenceTrainer` | DoReMiTrainer extends `DistributedTrainer`, loads ref ckpt, computes DRO loss, logs per-domain weights/losses via wandb |
| `utils.py` | `masked_mean`, `compute_domain_weights_based_on_token_count` | Arithmetic + domain weight init helpers |

## CONVENTIONS

- **Two-phase workflow**: `train_reference.py` (uniform) then `train_doremi.py` (reweighted). Ref checkpoint feeds DoReMi.
- **Config inheritance**: `DoReMiConfig` extends root `Config` — all core fields + doremi-specific fields.
- **Per-domain tracking**: every batch carries `domain_idxs`. All losses computed per-domain, never global.
- **Wandb logging**: domain weights + per-domain losses logged every step. Essential for debugging.
- **Distributed test pattern**: follows root convention (`test_*` + `_test_*` with `torch.multiprocessing.spawn`).
- **Reference for**: adding custom training algorithm (custom loss + sampler + trainer wrapping core model).

## ANTI-PATTERNS

- **Dont skip reference training**: DoReMi requires a trained reference model. Running proxy without ref ckpt = nonsense.
- **Dont use uniform sampling in proxy**: DoReMi dataloader must use `DistributedSamplerForDoReMi`, not standard sampler.
- **Dont use raw CrossEntropyLoss**: proxy model needs `DoReMiLossForProxyTraining` (DRO loss). `ReferenceTrainer` uses plain CE.
- **Dont modify domain weights by hand**: `DoReMiContext.update_domain_weights()` via exponentiated gradient is the only correct path.
- **Config mismatch**: ref model config and proxy model config must have identical `domain_names` and matching tokenizer.
- **Dont skip `pip install -r requirements.txt`**: wandb and extra deps are required for logging.
