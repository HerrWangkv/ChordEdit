"""
Multi-view consistency ablation evaluation, aligned with RL3DEdit (arXiv:2603.03143).

Metrics (see metrics_mvc.py):
  - Ph-Loss  : photometric reprojection loss, VGGT depth + GT poses  (consistency, lower better)
  - CLIP-dir : CLIP directional similarity                           (edit fidelity, higher better)
  - time     : average editing time (seconds)

A reference row "Original (GT capture)" reports Ph-Loss on the *unedited* frames. Since the
captured views are perfectly 3D-consistent, this is the validation floor: the metric is only
trustworthy if this row is clearly the lowest.
"""
import os
import shutil
import time
import json

import numpy as np
import torch
from PIL import Image

from pipeline_chord import ChordEditPipeline
import metrics_mvc as M


def run_evaluation():
    print("=== Multi-View Consistency Ablation (RL3DEdit-aligned metrics) ===")

    results_dir = "results/ablation_comparison"
    if os.path.exists(results_dir):
        shutil.rmtree(results_dir, ignore_errors=True)
    os.makedirs(results_dir, exist_ok=True)

    model_root = "weights/sd-turbo"
    dataset_dir = "data/in2n/bear/images"
    transforms_path = "data/in2n/bear/transforms.json"

    # Small-baseline consecutive window (high co-visibility, RL3DEdit-comparable regime).
    # GT-capture Ph-Loss floor here is ~0.089, matching RL3DEdit's ~0.076.
    frame_indices = [1, 2, 3, 4]
    frame_names = [f"frame_{i:05d}.jpg" for i in frame_indices]
    image_paths = [os.path.join(dataset_dir, n) for n in frame_names]
    print(f"Evaluating frames: {frame_names}")

    images = [Image.open(p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
              for p in image_paths]
    for idx, img in enumerate(images):
        img.save(os.path.join(results_dir, f"original_frame_{frame_indices[idx]:05d}.png"))

    device = "cuda"

    component_paths = {
        "unet_path": os.path.join(model_root, "unet"),
        "scheduler_path": os.path.join(model_root, "scheduler"),
        "vae_path": os.path.join(model_root, "vae"),
        "tokenizer_path": os.path.join(model_root, "tokenizer"),
        "text_encoder_path": os.path.join(model_root, "text_encoder"),
    }
    default_edit_config = {
        "noise_samples": 1, "n_steps": 1, "t_start": 0.90,
        "t_end": 0.30, "t_delta": 0.15, "step_scale": 1.0, "cleanup": True,
    }

    print("Loading ChordEdit pipeline (BFloat16)...")
    pipeline = ChordEditPipeline.from_local_weights(
        component_paths=component_paths,
        default_edit_config=default_edit_config,
        device=device, torch_dtype=torch.bfloat16,
        image_size=512, use_center_crop=False, compute_dtype=torch.bfloat16,
    )

    source_prompt = "a photography of a toy bear"
    target_prompt = "a photography of a grizzly bear"

    configs = {
        "Baseline": dict(use_coupling=False, use_vggt_guidance=False, prefix="baseline"),
        "CorrChord (Coupled-Only)": dict(use_coupling=True, coupling_alpha=0.5,
                                         use_vggt_guidance=False, prefix="coupled"),
        "CorrChord + VGGT Guidance": dict(use_coupling=True, coupling_alpha=0.3,
                                          use_vggt_guidance=True, vggt_steps=2,
                                          vggt_lr=0.01, prefix="vggt"),
    }

    edited_by_config = {}
    timings = {}
    for name, config in configs.items():
        print(f"\n--- Running config: {name} ---")
        prefix = config.pop("prefix")
        t0 = time.time()
        res = pipeline(images, source_prompt=source_prompt, target_prompt=target_prompt,
                       seed=42, **config)
        timings[name] = time.time() - t0
        edited = res.images
        edited_by_config[name] = edited
        for idx, img in enumerate(edited):
            img.save(os.path.join(results_dir, f"{prefix}_frame_{frame_indices[idx]:05d}.png"))
        print(f"  done in {timings[name]:.2f}s")
        del res
        import gc; gc.collect(); torch.cuda.empty_cache()

    # --- Metrics ---
    print("\n=== Computing metrics (loading VGGT + CLIP) ===")
    from vggt.models.vggt import VGGT
    vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    for p in vggt.parameters():
        p.requires_grad = False
    clip = M.ClipDirectional(device)

    def ph(imgs):
        return M.ph_loss(imgs, vggt, transforms_path, frame_names, device)

    results = {}

    # Validation floor: Ph-Loss on unedited GT captures.
    print("Original (GT capture) Ph-Loss [validation floor]...")
    orig_ph = ph(images)
    results["Original (GT capture)"] = {
        "ph_loss": orig_ph["ph_loss"], "valid_frac": orig_ph["valid_frac"],
        "scale": orig_ph["scale"], "clip_dir": None, "time_seconds": None,
    }
    print(f"  Ph-Loss={orig_ph['ph_loss']:.4f}  valid_frac={orig_ph['valid_frac']:.2f}  scale={orig_ph['scale']:.3f}")

    for name, edited in edited_by_config.items():
        print(f"{name} metrics...")
        p = ph(edited)
        cd, cd_per = clip.score(images, edited, source_prompt, target_prompt)
        results[name] = {
            "ph_loss": p["ph_loss"], "ph_per_pair": p["per_pair"],
            "valid_frac": p["valid_frac"], "clip_dir": cd, "clip_dir_per_view": cd_per,
            "time_seconds": timings[name],
        }
        print(f"  Ph-Loss={p['ph_loss']:.4f}  CLIP-dir={cd:.4f}  time={timings[name]:.2f}s")

    # --- Summary table ---
    print("\n" + "=" * 74)
    print(f"{'Configuration':<28} | {'Ph-Loss↓':<9} | {'CLIP-dir↑':<9} | {'Time(s)↓':<9}")
    print("-" * 74)
    lines = [f"| {'Configuration':<28} | {'Ph-Loss↓':<9} | {'CLIP-dir↑':<9} | {'Time(s)↓':<9} |",
             "|" + "-" * 30 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 11 + "|"]
    for name, d in results.items():
        cd = "  n/a  " if d["clip_dir"] is None else f"{d['clip_dir']:.4f}"
        tm = "  n/a  " if d["time_seconds"] is None else f"{d['time_seconds']:.2f}"
        print(f"{name:<28} | {d['ph_loss']:<9.4f} | {cd:<9} | {tm:<9}")
        lines.append(f"| {name:<28} | {d['ph_loss']:<9.4f} | {cd:<9} | {tm:<9} |")
    print("=" * 74)

    with open(os.path.join(results_dir, "evaluation_summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(results_dir, "ablation_results.md"), "w") as f:
        f.write("# Multi-View Consistency Ablation (RL3DEdit-aligned)\n\n")
        f.write(f"- Frames: {frame_names}\n")
        f.write(f"- Source prompt: `{source_prompt}`\n- Target prompt: `{target_prompt}`\n")
        f.write("- Ph-Loss: photometric reprojection L1, VGGT depth + GT poses (lower=more consistent)\n")
        f.write("- CLIP-dir: CLIP directional similarity (higher=better edit fidelity)\n\n")
        f.write("\n".join(lines) + "\n\n")
        f.write("> Validation: the **Original (GT capture)** row is the consistency floor; "
                "edited configs should approach it without collapsing CLIP-dir.\n")
    print(f"\nSaved summary + markdown to {results_dir}")


if __name__ == "__main__":
    run_evaluation()
