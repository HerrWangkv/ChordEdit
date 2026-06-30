"""Ablation: how much of the multi-view inconsistency is caused by a MIS-SPECIFIED source prompt?

The bear scene's original is a grey granite *statue*, but the scripts hardcode
source_prompt="a photography of a toy bear". ChordEdit's edit direction is
u_hat = x0_tgt - x0_src, so a wrong source anchor poisons the direction from the start.

We re-run the same 3 configs with two source prompts (target fixed) and compare.
Ph-Loss (VGGT depth + GT poses) is text-independent -> clean cross-prompt consistency signal.
CLIP-dir uses each setting's own prompts (note: text anchor differs across settings).
"""
import os
import shutil
import time
import json

import torch
from PIL import Image

from pipeline_chord import ChordEditPipeline
import metrics_mvc as M

device = "cuda"
model_root = "weights/sd-turbo"
dataset_dir = "data/in2n/bear/images"
transforms_path = "data/in2n/bear/transforms.json"
frame_indices = [1, 2, 3, 4]
frame_names = [f"frame_{i:05d}.jpg" for i in frame_indices]
results_dir = "results/source_prompt_ablation"
shutil.rmtree(results_dir, ignore_errors=True)
os.makedirs(results_dir, exist_ok=True)

images = [Image.open(os.path.join(dataset_dir, n)).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
          for n in frame_names]

target_prompt = "a photography of a grizzly bear"
source_prompts = {
    "toy (mis-specified)": "a photography of a toy bear",
    "statue (corrected)": "a photography of a stone bear statue",
}

configs = {
    "Baseline": dict(use_coupling=False, use_vggt_guidance=False),
    "Coupled": dict(use_coupling=True, coupling_alpha=0.5, use_vggt_guidance=False),
    "Coupled+VGGT": dict(use_coupling=True, coupling_alpha=0.3, use_vggt_guidance=True,
                         vggt_steps=2, vggt_lr=0.01),
}

component_paths = {
    "unet_path": os.path.join(model_root, "unet"),
    "scheduler_path": os.path.join(model_root, "scheduler"),
    "vae_path": os.path.join(model_root, "vae"),
    "tokenizer_path": os.path.join(model_root, "tokenizer"),
    "text_encoder_path": os.path.join(model_root, "text_encoder"),
}
default_edit_config = {"noise_samples": 1, "n_steps": 1, "t_start": 0.90,
                       "t_end": 0.30, "t_delta": 0.15, "step_scale": 1.0, "cleanup": True}

print("Loading pipeline...")
pipeline = ChordEditPipeline.from_local_weights(
    component_paths=component_paths, default_edit_config=default_edit_config,
    device=device, torch_dtype=torch.bfloat16, image_size=512,
    use_center_crop=False, compute_dtype=torch.bfloat16)

from vggt.models.vggt import VGGT
vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
for p in vggt.parameters():
    p.requires_grad = False
# Share ONE VGGT between metrics and the pipeline's VGGT-guidance to avoid a 2x load (OOM).
pipeline._vggt_model = vggt
clip = M.ClipDirectional(device)

results = {}
floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT-capture Ph-Loss floor = {floor:.4f}\n")

for sp_key, source_prompt in source_prompts.items():
    for cfg_name, cfg in configs.items():
        tag = f"{sp_key} | {cfg_name}"
        print(f"--- {tag} ---")
        t0 = time.time()
        res = pipeline(images, source_prompt=source_prompt, target_prompt=target_prompt,
                       seed=42, **cfg)
        dt = time.time() - t0
        edited = res.images
        sub = os.path.join(results_dir, sp_key.split()[0] + "_" + cfg_name.replace("+", ""))
        os.makedirs(sub, exist_ok=True)
        for idx, img in enumerate(edited):
            img.save(os.path.join(sub, f"frame_{frame_indices[idx]:05d}.png"))
        p = M.ph_loss(edited, vggt, transforms_path, frame_names, device)
        cd, _ = clip.score(images, edited, source_prompt, target_prompt)
        results[tag] = {"ph_loss": p["ph_loss"], "clip_dir": cd, "time": dt,
                        "source_prompt": source_prompt}
        print(f"  Ph-Loss={p['ph_loss']:.4f}  CLIP-dir={cd:.4f}  t={dt:.1f}s")
        del res
        import gc; gc.collect(); torch.cuda.empty_cache()

print("\n" + "=" * 70)
print(f"GT floor: {floor:.4f}")
print(f"{'setting':<38} | {'Ph-Loss↓':<9} | {'CLIP-dir↑':<9}")
print("-" * 70)
for tag, d in results.items():
    print(f"{tag:<38} | {d['ph_loss']:<9.4f} | {d['clip_dir']:<9.4f}")
print("=" * 70)

with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "results": results}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
