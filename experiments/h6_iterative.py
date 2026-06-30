"""H6 — inference-time iterative consistency loop (anchor-propagate + VGGT arbiter).

Edit all views independently (iter 0), pick the anchor = highest VGGT depth-confidence view,
then iteratively pull each non-anchor view's LATENT toward the anchor's content (warped via
correspondence, damped, occlusion-masked) and re-harmonize with a cleanup denoise. The anchor
is held fixed (prevents oscillation). Logs Ph-Loss (should drop) + CLIP-dir (must not collapse)
per iteration -> the convergence curve and the anti-blur guard.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=4 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_iterative.py
"""
import os
import shutil
import json

import numpy as np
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
results_dir = "results/h6_iterative"
shutil.rmtree(results_dir, ignore_errors=True)
os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"   # corrected (was "toy bear")
target_prompt = "a photography of a grizzly bear"
NUM_ITERS = 3
LAMBDA = 0.5     # damping of the consensus blend
T_END = 0.30     # cleanup re-noise level (matches default_edit_config)

images = [Image.open(os.path.join(dataset_dir, n)).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
          for n in frame_names]
M_views = len(images)

component_paths = {
    "unet_path": os.path.join(model_root, "unet"),
    "scheduler_path": os.path.join(model_root, "scheduler"),
    "vae_path": os.path.join(model_root, "vae"),
    "tokenizer_path": os.path.join(model_root, "tokenizer"),
    "text_encoder_path": os.path.join(model_root, "text_encoder"),
}
default_edit_config = {"noise_samples": 1, "n_steps": 1, "t_start": 0.90,
                       "t_end": T_END, "t_delta": 0.15, "step_scale": 1.0, "cleanup": True}

print("Loading pipeline...")
pipe = ChordEditPipeline.from_local_weights(
    component_paths=component_paths, default_edit_config=default_edit_config,
    device=device, torch_dtype=torch.bfloat16, image_size=512,
    use_center_crop=False, compute_dtype=torch.bfloat16)

from vggt.models.vggt import VGGT
vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
for p in vggt.parameters():
    p.requires_grad = False
clip = M.ClipDirectional(device)


def to_pil(latents):
    dec = pipe._decode_latent_to_image(latents)
    return pipe._tensor_to_pil(dec.detach().cpu())


def evaluate(pil_imgs, tag, save_sub):
    sub = os.path.join(results_dir, save_sub)
    os.makedirs(sub, exist_ok=True)
    for idx, im in enumerate(pil_imgs):
        im.save(os.path.join(sub, f"frame_{frame_indices[idx]:05d}.png"))
    ph = M.ph_loss(pil_imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, pil_imgs, source_prompt, target_prompt)
    print(f"  [{tag}] Ph-Loss={ph:.4f}  CLIP-dir={cd:.4f}")
    return {"ph_loss": ph, "clip_dir": cd}


log = {}

# ---- iter 0: independent per-view edit ----
print("\n=== iter 0: independent edit ===")
res0 = pipe(images, source_prompt=source_prompt, target_prompt=target_prompt,
            seed=42, use_coupling=False)
z = res0.latents.to(device, pipe._compute_dtype).clone()   # (M,4,64,64)
log["iter0"] = evaluate(res0.images, "iter0", "iter0")

# ---- correspondence (from ORIGINAL images) + VGGT-confidence anchor ----
flows, masks = pipe._compute_flows_and_masks(images, flow_threshold=2.0)
_, conf, _ = M.vggt_predict_depth(vggt, res0.images, 518, device)   # (M,H,W)
mean_conf = conf.reshape(M_views, -1).mean(1)
anchor = int(np.argmax(mean_conf))
print(f"VGGT mean depth-conf per view: {np.round(mean_conf,3)} -> anchor = view {anchor} (frame {frame_indices[anchor]})")

# cleanup machinery
tgt_embed = pipe.encode_prompt([target_prompt]).repeat(M_views, 1, 1)
t_end_idx = pipe._time_to_index(M_views, T_END, device=device)
noise = pipe._prepare_noise_list(latents=z, seed_value=42, num_noises=1)[0]

# ---- iterative anchor-propagation ----
for k in range(1, NUM_ITERS + 1):
    print(f"\n=== iter {k}: anchor-propagate (lambda={LAMBDA}) ===")
    z_new = z.clone()
    for j in range(M_views):
        if j == anchor:
            continue
        za_warped = pipe._warp_tensor(z[anchor:anchor + 1], flows[(j, anchor)])  # anchor -> view j
        mj = masks[(j, anchor)].to(z.dtype)                                      # anchor visible in j
        zj = z[j:j + 1]
        z_new[j:j + 1] = zj + LAMBDA * mj * (za_warped - zj)
    # cleanup/re-harmonize non-anchor views (anchor held fixed)
    z_clean = pipe._pred_x0(z_new, t_end_idx, tgt_embed, noise)
    z_clean[anchor:anchor + 1] = z[anchor:anchor + 1]
    z = z_clean
    log[f"iter{k}"] = evaluate(to_pil(z), f"iter{k}", f"iter{k}")

# ---- summary ----
print("\n" + "=" * 56)
print(f"anchor = view {anchor} (frame {frame_indices[anchor]}) | source='{source_prompt}'")
print(f"{'stage':<10} | {'Ph-Loss↓':<9} | {'CLIP-dir↑':<9}")
print("-" * 56)
for stage, d in log.items():
    print(f"{stage:<10} | {d['ph_loss']:<9.4f} | {d['clip_dir']:<9.4f}")
print("=" * 56)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"anchor_view": anchor, "lambda": LAMBDA, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
