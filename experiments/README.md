# Experiments archive

Prototype scripts for the multi-view-consistent-editing exploration. **Superseded by the unified
`compare.py` at the repo root** — every mechanism below is now a named recipe there. These are kept
for provenance; full conclusions live in `.pipeline/memory/decision_log.md`.

Run from the **repo root** (they import `pipeline_chord` / `metrics_mvc`):

```bash
docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
  -w /app -v "$(pwd)":/app chordedit-vggt python3 experiments/<script>.py
```

## Map: script → idea → finding (window [1,2,3,4], floor Ph=0.0894)

| script | idea | finding | compare.py recipe |
|---|---|---|---|
| `h6_star.py` | (★) coupled-OT Jacobi, indep noise | convergence verified; γ↑ lowers Ph but drops CLIP | — |
| `h6_star_h1.py` | shared (CRN) vs indep vs warped noise | **CRN Pareto-dominates indep**; warped noise worse | `baseline`,`crn` |
| `h6_iterative.py` | anchor-propagate + cleanup loop | diverges (cleanup re-randomizes per view) | — |
| `h6_tgc.py` | trust-gated consensus + P_C projection | **T1 g1=0.130/0.227 (balanced); P1=0.098/0.134** | `tgc_t1`,`tgc_p1`,`uni_g1` |
| `h6_tgc_detail.py` | detail-residual η on TGC | recovers sharpness, partial | (η in recipes) |
| `h6_tgc_vggt*.py` | VGGT-geometry warp / FFT band-select | sub-floor but soft; band-select doesn't lock pose | — |
| `h6_h4_anchor.py` | anchor-mode broadcast (warp x0) | warp-smear; source-warp mismatch | — |
| `h6_conf_targeted.py` | GT-reprojection-residual gate | best CLIP of coupled (0.150/0.238) but bear diverges | — |
| `h6_vggtconf_gate.py` | VGGT-native conf as gate | NEG: conf=geometry difficulty, not inconsistency | — |
| `h6_bestofN.py` | VGGT conf as verifier (RL3DEdit reward) | NEG: corr(conf,−Ph)=+0.09; conf doesn't predict consistency | — |
| `h6_h5_xview.py` | training-free cross-view attention | weak Ph (~5%) but **visually locks mode** → ModeCons metric | `xview`,`xview_all` |
| `h6_combo.py` | xview + TGC + η + proximal refinement + ModeCons | **two orthogonal axes; prox06=0.128/0.201/0.984 best ModeCons** | `combo_*`,`locked_*`,`prox05/06` |
| `ablation_source_prompt.py` | source-prompt ablation | "stone bear statue" → CLIP +68%, Ph unchanged | — |
| `feasibility_study.py` | early feasibility | — | — |
| `verify_corrchord.py`, `verify_vggt.py` | correctness checks | — | — |
| `test_phloss_window.py` | Ph-Loss floor vs baseline window | floor=0.089 ≈ RL3DEdit 0.076 → metric correct | — |

## Going forward
Use `compare.py` for all new idea comparisons:
```bash
python3 compare.py --list                                   # all recipes
python3 compare.py --scene bear --methods all               # full sweep + grid
python3 compare.py --scene bear --methods crn,combo_xview_p1,prox06
```
