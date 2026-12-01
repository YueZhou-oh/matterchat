# Reconstruction decisions and confidence

| Component | Basis | Confidence |
|---|---|---|
| CHGNet structural encoder | released model code + bundled checkpoint | high |
| 64-d atom embeddings | released `Blip2MistralInstruct(... init_Qformer(..., 64))` | high |
| 32 query tokens | paper + released code | high |
| Q-Former cross-attention frequency 2 | released initialization default / BLIP-2 design | high |
| Stage-1 GTC/GTG/GTM losses | paper Methods | high |
| Stage-1 loss sum with equal weights | paper equation | high |
| Stage-1 hard-negative sampling | paper says hard negatives; implementation reconstructed BLIP-2-style | medium-high |
| Stage-1 text wording | formula + SG + crystal system are specified; exact sentences absent | medium |
| Stage-1 `embed_dim=256`, temperature=0.07 | BLIP-2-style reconstruction | medium |
| Stage-1 max text length 64 | reconstruction configuration | low/adjustable |
| Stage-2 architecture | released model code | high |
| Stage-2 12 tasks | paper + supplement | high |
| Stage-2 Q/A template families | supplement | high |
| One Q/A per material-task | inferred reconstruction | medium |
| Deterministic paraphrase selection | reconstruction for reproducibility | medium/adjustable |
| Numeric precision=5 and units | reconstruction informed by examples | medium/adjustable |
| Stage-2 CE objective | released forward + paper equation | high |
| Stage-2 optimizer/batch/grad accumulation/epochs | final Methods | high |
| Exact original JSON/PKL intermediate serialization | unavailable | not recoverable |

For ablations, the most important uncertain knobs to vary are:

1. Stage-1 description construction.
2. Stage-2 template assignment (`deterministic`, `random`, `first`).
3. Numeric string precision / units.
4. Stage-1 warmup length and text max length.

## Training observability additions

The W&B/CSV/NPU-monitoring code is an engineering addition for reproducibility and Ascend deployment; it is not claimed to be part of the unreleased original MatterChat training implementation. It does not alter the model objective or dataset semantics.
