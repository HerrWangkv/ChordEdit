"""H6-(star): numerical verification of the coupled-OT closed form (theory_notes 3f).

We solve the coupled-OT local estimator
    u^(m) = [ c^(m) + gamma * sum_n M_{m<-n} (W_{m<-n} u^(n)) ] / [ 1 + gamma * D_m ]
by damped-Jacobi iteration on the EDITING FIELD (ChordEdit u_hat), where
    c^(m) = single-view ChordEdit field (use_coupling=False),
    W_{m<-n} = warp view n into view m (optical-flow correspondence),
    M_{m<-n} = visibility mask, D_m = sum_n M_{m<-n}, gamma = beta/(t+delta).
Then apply once (x = x_src + step*u) + single cleanup. NO per-step denoiser re-sampling
(that re-randomization is what diverged in H6 v1). Theory predicts: Jacobi converges
(spectral radius <1) -> Ph-Loss should drop monotonically, CLIP-dir should hold.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=4 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_star.py
"""
import os, shutil, json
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
results_dir = "results/h6_star"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
GAMMAS = [0.0, 0.5, 1.0, 2.0]   # gamma=0 -> independent ChordEdit (baseline check)
JACOBI_ITERS = 6

images = [Image.open(os.path.join(dataset_dir, n)).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
          for n in frame_names]
Mv = len(images)

cp = {"unet_path": f"{model_root}/unet", "scheduler_path": f"{model_root}/scheduler",
      "vae_path": f"{model_root}/vae", "tokenizer_path": f"{model_root}/tokenizer",
      "text_encoder_path": f"{model_root}/text_encoder"}
cfg = {"noise_samples": 1, "n_steps": 1, "t_start": T_START, "t_end": T_END,
       "t_delta": T_DELTA, "step_scale": STEP, "cleanup": True}

print("Loading pipeline...")
pipe = ChordEditPipeline.from_local_weights(component_paths=cp, default_edit_config=cfg,
        device=device, torch_dtype=torch.bfloat16, image_size=512,
        use_center_crop=False, compute_dtype=torch.bfloat16)
from vggt.models.vggt import VGGT
vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
for p in vggt.parameters(): p.requires_grad = False
clip = M.ClipDirectional(device)

# ---- shared setup: latents, embeds, noise, single-view field c, correspondences ----
with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)                       # (M,4,64,64)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    noise = pipe._prepare_noise_list(latents=latents, seed_value=42, num_noises=1)
    c = pipe._u_estimate(latents, src_embed, tgt_embed, noise,
                         float(params["t_start"]), params["t_delta"], use_coupling=False)  # (M,4,64,64)
    flows, masks = pipe._compute_flows_and_masks(images, flow_threshold=2.0)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)

def apply_and_eval(u, tag):
    with torch.no_grad():
        x = latents + params["step_scale"] * u
        x = pipe._pred_x0(x, t_end_idx, tgt_embed, noise[0])
        imgs = pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())
    sub = os.path.join(results_dir, tag); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    return ph, cd, imgs

def jacobi(gamma, iters):
    """Solve (star) by damped Jacobi on the editing field; return per-iter (u, residual)."""
    u = c.clone()
    # precompute D_m (per-pixel covisibility), (M,1,64,64)
    D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=c.dtype)
    for m in range(Mv):
        for n in range(Mv):
            if m == n: continue
            D[m] += masks[(m, n)][0].to(c.dtype)
    traj = []
    for k in range(iters):
        u_new = torch.empty_like(u)
        for m in range(Mv):
            acc = torch.zeros_like(u[m:m+1])
            for n in range(Mv):
                if m == n: continue
                wn = pipe._warp_tensor(u[n:n+1], flows[(m, n)])     # W_{m<-n} u^(n)
                acc = acc + masks[(m, n)].to(c.dtype) * wn
            u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * D[m:m+1])
        resid = (u_new - u).abs().mean().item()
        u = u_new
        traj.append(resid)
    return u, traj

log = {}
floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor Ph-Loss = {floor:.4f}\n")

for g in GAMMAS:
    if g == 0.0:
        u_sol, traj = c, [0.0]
    else:
        u_sol, traj = jacobi(g, JACOBI_ITERS)
    ph, cd, _ = apply_and_eval(u_sol, f"gamma{g}")
    log[f"gamma={g}"] = {"ph_loss": ph, "clip_dir": cd, "jacobi_resid": traj}
    print(f"gamma={g:<4} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f} | resid={[round(r,4) for r in traj]}")

# convergence check: for fixed gamma, log Ph-Loss vs jacobi iters (does it monotonically drop?)
print("\n--- convergence over Jacobi iters at gamma=1.0 ---")
conv = {}
for k in range(1, JACOBI_ITERS + 1):
    u_k, _ = jacobi(1.0, k)
    ph, cd, _ = apply_and_eval(u_k, f"conv_k{k}")
    conv[f"k={k}"] = {"ph_loss": ph, "clip_dir": cd}
    print(f"  k={k} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

print("\n" + "=" * 56)
print(f"GT floor = {floor:.4f}")
for tag, d in log.items():
    print(f"{tag:<14} | Ph-Loss={d['ph_loss']:.4f} | CLIP-dir={d['clip_dir']:.4f}")
print("=" * 56)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "gamma_sweep": log, "convergence_gamma1": conv}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
