"""GT-calibrated pixel-wise confidence -> SPATIALLY-TARGETED coupling (training-free).

VGGT-1B can't ingest GT calibration (images-in, geometry-out). The training-free equivalent:
  GT-calibrated per-pixel consistency = VGGT depth (of EDITED images) + GT poses -> cross-view
  reprojection residual R^(m)(p). HIGH where the edit broke multi-view consistency (the divergent
  bear), LOW on consistent background. This is the RIGHT gate (depth_conf was the wrong signal).

Then couple ONLY where inconsistent, keep sharp per-view where already consistent:
  g = normalize(R)  (per-pixel, 64x64)
  u = g * proj(u_indep) + (1-g) * u_indep
Global projection softened the WHOLE image (background too) -> CLIP dropped. Targeting should
preserve background sharpness while locking the bear -> push the frontier.

Dumps the residual heatmap for inspection. Warp for coupling uses SOURCE geometry (as before);
gate uses EDITED-result residual. Run:
  docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HF_HOME=/app/.hf_cache -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_conf_targeted.py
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
results_dir = "results/h6_conf_targeted"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
GEO_SIZE = 518
OCC_TOL = 0.10
GATE_POW = [1.0, 2.0]     # sharpen the residual gate
GATE_THR = 0.0            # optional floor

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


def vggt_depth(pil_list):
    d, c, e = M.vggt_predict_depth(vggt, pil_list, GEO_SIZE, device)
    return d, c, e


def build_flows_masks(depth, extr_gt, intr_gt, size):
    H = W = size
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    depth_t = torch.from_numpy(depth).to(device, torch.float32)
    flows, masks = {}, {}
    worlds = {}
    for m in range(Mv):
        world = depth_to_world_coords_points(depth[m], extr_gt[m], intr_gt[m])
        if isinstance(world, tuple): world = world[0]
        worlds[m] = torch.from_numpy(np.ascontiguousarray(world).reshape(-1, 3)).to(device, torch.float32)
    for m in range(Mv):
        for n in range(Mv):
            if m == n: continue
            R = torch.from_numpy(extr_gt[n][:3, :3]).to(device, torch.float32)
            tv = torch.from_numpy(extr_gt[n][:3, 3]).to(device, torch.float32)
            K = torch.from_numpy(intr_gt[n]).to(device, torch.float32)
            cam = worlds[m] @ R.T + tv; z = cam[:, 2]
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
            sc = 64.0 / size
            flows[(m, n)] = (F.interpolate(flow, size=(64, 64), mode="bilinear", align_corners=True) * sc).to(latents.dtype)
            masks[(m, n)] = F.interpolate(mask.view(1, 1, H, W), size=(64, 64), mode="bilinear", align_corners=True).to(latents.dtype)
    return flows, masks


def pixelwise_residual(pil_list, depth, extr_gt, intr_gt, size):
    """Per-pixel cross-view reprojection residual R^(m)(p) in [0,inf), using EDITED-image depth + GT poses."""
    H = W = size
    imgs = M._to_tensor_batch(pil_list, size, device)   # (M,3,H,W)
    depth_t = torch.from_numpy(depth).to(device, torch.float32)
    R = torch.zeros((Mv, 1, H, W), device=device)
    for m in range(Mv):
        world = depth_to_world_coords_points(depth[m], extr_gt[m], intr_gt[m])
        if isinstance(world, tuple): world = world[0]
        wp = torch.from_numpy(np.ascontiguousarray(world).reshape(-1, 3)).to(device, torch.float32)
        acc = torch.zeros((H, W), device=device); cnt = torch.zeros((H, W), device=device)
        for n in range(Mv):
            if m == n: continue
            Rm = torch.from_numpy(extr_gt[n][:3, :3]).to(device, torch.float32)
            tv = torch.from_numpy(extr_gt[n][:3, 3]).to(device, torch.float32)
            K = torch.from_numpy(intr_gt[n]).to(device, torch.float32)
            cam = wp @ Rm.T + tv; z = cam[:, 2]
            uvw = cam @ K.T
            u = (uvw[:, 0] / uvw[:, 2].clamp(min=1e-6)).view(H, W)
            v = (uvw[:, 1] / uvw[:, 2].clamp(min=1e-6)).view(H, W)
            z = z.view(H, W)
            in_fr = (z > 1e-3) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            gx = (2.0 * u / (W - 1) - 1.0); gy = (2.0 * v / (H - 1) - 1.0)
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
            warped = F.grid_sample(imgs[n:n+1], grid, align_corners=True, mode="bilinear", padding_mode="border")[0]
            depth_n_at = F.grid_sample(depth_t[n].view(1, 1, H, W), grid, align_corners=True, mode="bilinear", padding_mode="border")[0, 0]
            occ_ok = ((z - depth_n_at).abs() / z.clamp(min=1e-6)) < OCC_TOL
            valid = (in_fr & occ_ok).float()
            diff = (imgs[m] - warped).abs().mean(0)
            acc += diff * valid; cnt += valid
        R[m, 0] = acc / cnt.clamp(min=1.0)
    return R   # (M,1,H,W)


with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)
    # source geometry for the coupling warp
    depth_s, conf_s, extr_vggt = vggt_depth(images)
    extr_gt, intr_gt = M.load_gt_cameras(transforms_path, frame_names, (GEO_SIZE, GEO_SIZE))
    s = M.solve_global_scale(extr_vggt, extr_gt); depth_s = depth_s * s
    flows, masks = build_flows_masks(depth_s, extr_gt, intr_gt, GEO_SIZE)

D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
for m in range(Mv):
    for n in range(Mv):
        if m != n: D[m] += masks[(m, n)][0].to(latents.dtype)


def build_shared_noise():
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    return torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype).repeat(Mv, 1, 1, 1)


def field_c(noise):
    with torch.no_grad():
        return pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                                float(params["t_start"]), params["t_delta"], use_coupling=False)


def jacobi(c, gamma, iters):
    u = c.clone()
    for _ in range(iters):
        u_new = torch.empty_like(u)
        for m in range(Mv):
            acc = torch.zeros_like(u[m:m+1])
            for n in range(Mv):
                if m == n: continue
                acc = acc + masks[(m, n)].to(u.dtype) * pipe._warp_tensor(u[n:n+1], flows[(m, n)])
            u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * D[m:m+1])
        u = u_new
    return u


def decode_imgs(u, noise):
    with torch.no_grad():
        x = latents + params["step_scale"] * u
        x = pipe._pred_x0(x, t_end_idx, tgt_embed, noise)
        return pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())


def evl(imgs):
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    return ph, cd


def save(imgs, tag):
    sub = os.path.join(results_dir, tag); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")
N = build_shared_noise(); u_indep = field_c(N)
log = {}

# 1) independent edit -> its images -> GT-calibrated residual gate
imgs_indep = decode_imgs(u_indep, N); save(imgs_indep, "indep")
ph, cd = evl(imgs_indep); log["indep (no coupling)"] = {"ph_loss": ph, "clip_dir": cd}
print(f"{'indep (no coupling)':<26} | Ph={ph:.4f} | CLIP={cd:.4f}")

with torch.no_grad():
    depth_e, conf_e, _ = vggt_depth(imgs_indep)
    depth_e = depth_e * s
    Rpix = pixelwise_residual(imgs_indep, depth_e, extr_gt, intr_gt, GEO_SIZE)   # (M,1,518,518)
    R64 = F.interpolate(Rpix, size=(64, 64), mode="bilinear", align_corners=True)
    # normalize per-scene to [0,1] by 95th pct
    q = torch.quantile(R64.flatten().float(), 0.95).clamp(min=1e-6)
    g_base = (R64 / q).clamp(0, 1).to(latents.dtype)
print(f"residual gate mean={float(g_base.mean()):.3f} (frac coupled)")

# save residual heatmaps (per view) as PNG overlays
import numpy as _np
hm_dir = os.path.join(results_dir, "residual_heatmap"); os.makedirs(hm_dir, exist_ok=True)
Rup = F.interpolate(g_base.float(), size=(512, 512), mode="bilinear", align_corners=True)
for m in range(Mv):
    base = _np.asarray(images[m].resize((512, 512))).astype(float)
    heat = Rup[m, 0].cpu().numpy()
    overlay = base.copy()
    overlay[..., 0] = _np.clip(base[..., 0] * (1 - heat) + 255 * heat, 0, 255)  # red where high residual
    Image.fromarray(overlay.astype('uint8')).save(os.path.join(hm_dir, f"frame_{frame_indices[m]:05d}.png"))

# 2) global projection (reference)
u_glob = jacobi(u_indep, 50.0, 30)
imgs = decode_imgs(u_glob, N); save(imgs, "global_proj")
ph, cd = evl(imgs); log["global proj g50"] = {"ph_loss": ph, "clip_dir": cd}
print(f"{'global proj g50':<26} | Ph={ph:.4f} | CLIP={cd:.4f}")

# 3) TARGETED: u = g*proj + (1-g)*indep, couple only where inconsistent
for gp in GATE_POW:
    g = g_base ** gp
    u_t = g * u_glob + (1.0 - g) * u_indep
    imgs = decode_imgs(u_t, N); save(imgs, f"targeted_pow{gp}")
    ph, cd = evl(imgs); log[f"targeted pow{gp}"] = {"ph_loss": ph, "clip_dir": cd}
    print(f"{'targeted pow'+str(gp):<26} | Ph={ph:.4f} | CLIP={cd:.4f}")

print("\n" + "=" * 58)
print(f"GT floor = {floor:.4f}   (conf-targeted coupling)")
print(f"{'config':<26} | {'Ph':<7} | {'CLIP':<7}")
print("-" * 58)
for k, v in log.items():
    print(f"{k:<26} | {v['ph_loss']:<7.4f} | {v['clip_dir']:<7.4f}")
print("=" * 58)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "gate_mean": float(g_base.mean()), "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json  (+ residual_heatmap/)")
