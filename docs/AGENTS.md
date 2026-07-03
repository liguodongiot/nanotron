# DOCS KNOWLEDGE BASE — nanotron/docs

**Total files:** 10 (7 Markdown + 3 images)

## STRUCTURE

```
docs/
├── docs.md                  # 402 lines — Core design doc: ParallelContext, NanotronParameter,
│                            #   sharded/tied params, TP, PP, PipelineBlock, ZeRO-1, serialization
├── 3d_parallelism.md        # 406 lines — Deep Q&A: TP async/regular, PP internals, TensorPointer,
│                            #   P2P comm, dataloading, serialization, trainer init
├── cuda_event_timing.md     # 92 lines — CUDA event timer API with decorator/context-manager
├── debugging.md             # 11 lines — PP=1 no-gradient error fix; 2 PNG screenshots (no alt text)
├── multi-node-training.md   # 244 lines — Slurm launcher: CLI params, examples, troubleshooting
├── nanoset.md               # 135 lines — Data preprocessing: datatrove pipeline, weighted blending,
│                            #   nanoset index construction
├── your-first-training.md   # 94 lines — Getting-started: config gen, torchrun, custom dataloader
├── benchmark_summary.svg    # MFU + memory benchmarks diagram (referenced from README)
├── image.png                # Debug error traceback screenshot
└── image-2.png              # ValueError detail screenshot
```

## NOTES

| Aspect | Assessment |
|--------|------------|
| **Core reference** | `docs.md` is the authoritative design doc — covers all key abstractions. |
| **Depth** | `3d_parallelism.md` and `docs.md` are excellent (406 and 402 lines). |
| **Debugging** | `debugging.md` is too brief (11 lines) with PNG-only error examples (no alt text, not searchable). |
| **Image docs** | 3 image files (2 debug screenshots, 1 benchmark SVG) — no captions in debugging.md. |
| **Assets gap** | `docs.md` references `assets/` directory images (`tensor_parallel_in_transformer.png`, `pipeline_engine.png`, `zero.png`) that do **not** exist in `docs/`. |
| **Cross-refs** | Good: `your-first-training.md` → `multi-node-training.md`. README links to both. |
| **No TOC** | No `docs/README.md` or index beyond `docs.md`. |

## QUALITY GAPS

1. **Broken image references** — `docs.md` embeds 3 images from `assets/` subdir that doesn't exist.
2. **Debugging under-documented** — only 1 error case covered; no general debugging strategy.
3. **No architecture diagram** — no high-level diagram of 3D parallelism mesh; FP8 training undocumented.
