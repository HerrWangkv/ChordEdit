"""COMBINE: VGGT-geometry projection base (best pose-lock) + detail-residual eta (de-blur).

From prior rounds:
- VGGT-geometry warp gives the best multi-view POSE consistency (P1 reads as one bear, 4 views)
  but is soft / low CLIP / Ph sub-floor (mild over-smoothing).
- detail-residual u = u_base + eta * highpass(c) restores per-view high-freq -> sharpness + CLIP.
Goal: keep VGGT's pose-lock (low-freq consensus) while adding back detail -> sharp AND consistent.

Also tests the prior finding that depth_conf gating is counterproductive under VGGT geometry:
  base "Pgeo" = projection with OCCLUSION-ONLY mask (ungated)   <- expected better
  base "P1gated" = projection with conf-gated trust S          <- reference
Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_tgc_vggt_detail.py
"""
import os, shutil, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pipeline_chord import ChordEditPipeline
import metrics_mvc as M
from vggt.utils.geometry import depth_to_world_coords_points

device = "cuda"
model_root = "weights/sd-turbo"
dataset_dir = "data/in2n/bear/images"
transforms_path = "data/in2n/bear/transforms.json"
frame_indices = [1, 2, 3, 4]
frame_names = [f"frame_{i:05d}.jpg" for i in frame_indices]
results_dir = "results/h6_tgc_vggt_detail"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
KAPPA = 2.0
GEO_SIZE = 518
OCC_TOL = 0.10
ETAS = [0.0, 0.3, 0.6, 1.0]
BLUR_K = 5
PROJ_G, PROJ_ITERS = 50.0, 30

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


def build_vggt_flows_masks(depth, extr_gt, intr_gt, size):
    H = W = size
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    depth_t = torch.from_numpy(depth).to(device, torch.float32)
    flows, masks = {}, {}
    for m in range(Mv):
        world = depth_to_world_coords_points(depth[m], extr_gt[m], intr_gt[m])
        if isinstance(world, tuple): world = world[0]
        wp = torch.from_numpy(np.ascontiguousarray(world).reshape(-1, 3)).to(device, torch.float32)
        for n in range(Mv):
            if m == n: continue
            R = torch.from_numpy(extr_gt[n][:3, :3]).to(device, torch.float32)
            tv = torch.from_numpy(extr_gt[n][:3, 3]).to(device, torch.float32)
            K = torch.from_numpy(intr_gt[n]).to(device, torch.float32)
            cam = wp @ R.T + tv; z = cam[:, 2]
            uvw = cam @ K.T
            u = (uvw[:, 0] / uvw[:, 2].clamp(min=1e-6)).view(H, W)
            v = (uvw[:, 1] / uvw[:, 2].clamp(min=1e-6)).view(H, W)
            z = z.view(H, W)
            in_fr = (z > 1e-3) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            gx = (2.0 * u / (W - 1) - 1.0); gy = (2.0 * v / (H - 1) - 1.0)
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
            depth_n_at = F.grid_sample(depth_t[n].view(1, 1, H, W), grid, align_corners=True,
                                       mode="bilinear", padding_mode="border")[0, 0]
            occ_ok = ((z - depth_n_at).abs() / z.clamp(min=1e-6)) < OCC_TOL
            mask = (in_fr & occ_ok).float()
            flow = torch.stack([u - xx, v - yy], dim=0).unsqueeze(0)
            scale = 64.0 / size
            flows[(m, n)] = (F.interpolate(flow, size=(64, 64), mode="bilinear", align_corners=True) * scale).to(latents.dtype)
            masks[(m, n)] = F.interpolate(mask.view(1, 1, H, W), size=(64, 64), mode="bilinear", align_corners=True).to(latents.dtype)
    return flows, masks


with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)
    depth, conf, extr_vggt = M.vggt_predict_depth(vggt, images, GEO_SIZE, device)
    extr_gt, intr_gt = M.load_gt_cameras(transforms_path, frame_names, (GEO_SIZE, GEO_SIZE))
    s = M.solve_global_scale(extr_vggt, extr_gt); depth = depth * s
    flows, masks = build_vggt_flows_masks(depth, extr_gt, intr_gt, GEO_SIZE)
    conf_t = torch.from_numpy(conf).to(device=device, dtype=latents.dtype).unsqueeze(1)
    conf64 = F.interpolate(conf_t, size=(64, 64), mode="bilinear", align_corners=True)
    conf_n = torch.empty_like(conf64)
    for m in range(Mv):
        q = torch.quantile(conf64[m].flatten().float(), 0.95).clamp(min=1e-6)
        conf_n[m] = (conf64[m] / q).clamp(0, 1)

D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
S, Dt = {}, torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
for m in range(Mv):
    for n in range(Mv):
        if m == n: continue
        D[m] += masks[(m, n)][0].to(latents.dtype)
        s_ = masks[(m, n)].to(latents.dtype) * (conf_n[m:m+1] ** KAPPA); S[(m, n)] = s_; Dt[m] += s_[0]


def build_shared_noise():
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    return torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype).repeat(Mv, 1, 1, 1)


def field_c(noise):
    with torch.no_grad():
        return pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                                float(params["t_start"]), params["t_delta"], use_coupling=False)


def jacobi(c, gamma, iters, Smap, Dmap):
    u = c.clone()
    for _ in range(iters):
        u_new = torch.empty_like(u)
        for m in range(Mv):
            acc = torch.zeros_like(u[m:m+1])
            for n in range(Mv):
                if m == n: continue
                acc = acc + Smap[(m, n)].to(u.dtype) * pipe._warp_tensor(u[n:n+1], flows[(m, n)])
            u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * Dmap[m:m+1])
        u = u_new
    return u


def highpass(c, k=BLUR_K):
    lp = F.avg_pool2d(c.float(), kernel_size=k, stride=1, padding=k // 2).to(c.dtype)
    return c - lp


def apply_eval(u, noise, tag):
    with torch.no_grad():
        x = latents + params["step_scale"] * u
        x = pipe._pred_x0(x, t_end_idx, tgt_embed, noise)
        imgs = pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())
    sub = os.path.join(results_dir, tag); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    g = np.mean([np.asarray(im.convert("L")).astype(float).var() for im in imgs])  # rough sharpness proxy
    return ph, cd


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}   geom_cov={float((D/max(Mv-1,1)).mean()):.3f}\n")
N = build_shared_noise(); c = field_c(N); hp = highpass(c)
bases = {"Pgeo(ungated)": jacobi(c, PROJ_G, PROJ_ITERS, masks, D),
         "P1gated": jacobi(c, PROJ_G, PROJ_ITERS, S, Dt)}

log = {}
for bname, ubase in bases.items():
    for eta in ETAS:
        tag = f"{bname} +eta{eta}"
        ph, cd = apply_eval(ubase + eta * hp, N, tag)
        log[tag] = {"ph_loss": ph, "clip_dir": cd}
        print(f"{tag:<24} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

print("\n" + "=" * 60)
print(f"GT floor = {floor:.4f}   (VGGT-geom projection base + detail-residual)")
print(f"{'config':<24} | {'Ph-Loss':<8} | {'CLIP-dir':<8}")
print("-" * 60)
for k, v in log.items():
    print(f"{k:<24} | {v['ph_loss']:<8.4f} | {v['clip_dir']:<8.4f}")
print("=" * 60)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "log": log, "scale": s}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
