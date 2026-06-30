"""TGC with VGGT-GEOMETRY warp (path A): correspondence W comes from VGGT depth + poses,
NOT 2D optical flow. This puts VGGT inside the editing METHOD (not just the metric / conf gate),
making the coupling genuinely 3D-geometry-grounded.

For each pair (m<-n): unproject view-m pixels with VGGT depth_m + poses, project into view n ->
dense pixel correspondence (a flow consumable by pipe._warp_tensor). Occlusion mask via a
depth-buffer test (compare expected depth z in n vs VGGT depth_n sampled at the landing point).
Trust gate becomes fully VGGT-geometry derived: s = occ_mask x depth_conf^kappa.

Same configs as h6_tgc.py (optical-flow version) for a head-to-head:
  B0 indep g0 | B1 shared g0(CRN) | B2 shared-uni g | T1 trust-gate g | P1 proj P_C g50

NOTE (per user): we ignore the Ph-Loss/method VGGT-sharing circularity for now.
Poses: GT from transforms.json (same as metric). Depth: VGGT, scale-aligned to GT camera spread.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_tgc_vggt.py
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
results_dir = "results/h6_tgc_vggt"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
KAPPA = 2.0
GEO_SIZE = 518          # VGGT native resolution for depth/geometry
OCC_TOL = 0.10          # relative depth agreement for occlusion test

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


def build_vggt_flows_masks(depth, conf, extr_gt, intr_gt, size):
    """VGGT-geometry dense correspondence at `size`, downsampled to 64x64 latent.
    flows[(m,n)] warps a view-n tensor into view-m frame (matches pipe._warp_tensor +
    jacobi convention u^(m) <- warp_{n->m}(u^(n)))."""
    H = W = size
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    depth_t = torch.from_numpy(depth).to(device, torch.float32)            # (M,H,W) scaled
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
            cam = wp @ R.T + tv                          # (N,3) in view-n camera frame
            z = cam[:, 2]
            uvw = cam @ K.T
            u = (uvw[:, 0] / uvw[:, 2].clamp(min=1e-6)).view(H, W)
            v = (uvw[:, 1] / uvw[:, 2].clamp(min=1e-6)).view(H, W)
            z = z.view(H, W)
            in_fr = (z > 1e-3) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            # depth-buffer occlusion test: VGGT depth_n sampled at landing point vs expected z
            gx = (2.0 * u / (W - 1) - 1.0); gy = (2.0 * v / (H - 1) - 1.0)
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
            depth_n_at = F.grid_sample(depth_t[n].view(1, 1, H, W), grid, align_corners=True,
                                       mode="bilinear", padding_mode="border")[0, 0]
            occ_ok = ((z - depth_n_at).abs() / z.clamp(min=1e-6)) < OCC_TOL
            mask = (in_fr & occ_ok).float()
            flow = torch.stack([u - xx, v - yy], dim=0).unsqueeze(0)        # (1,2,H,W) pixels @ size
            # downsample to 64x64 latent + scale flow
            scale = 64.0 / size
            f64 = F.interpolate(flow, size=(64, 64), mode="bilinear", align_corners=True) * scale
            m64 = F.interpolate(mask.view(1, 1, H, W), size=(64, 64), mode="bilinear", align_corners=True)
            flows[(m, n)] = f64.to(latents.dtype)
            masks[(m, n)] = m64.to(latents.dtype)
    return flows, masks


with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)

    # --- VGGT geometry: depth + conf + scale-align to GT poses ---
    depth, conf, extr_vggt = M.vggt_predict_depth(vggt, images, GEO_SIZE, device)
    extr_gt, intr_gt = M.load_gt_cameras(transforms_path, frame_names, (GEO_SIZE, GEO_SIZE))
    s = M.solve_global_scale(extr_vggt, extr_gt)
    depth = depth * s
    print(f"VGGT->GT scale = {s:.4f}")
    flows, masks = build_vggt_flows_masks(depth, conf, extr_gt, intr_gt, GEO_SIZE)

    # depth_conf -> 64x64 normalized (for trust gate)
    conf_t = torch.from_numpy(conf).to(device=device, dtype=latents.dtype).unsqueeze(1)
    conf64 = F.interpolate(conf_t, size=(64, 64), mode="bilinear", align_corners=True)
    conf_n = torch.empty_like(conf64)
    for m in range(Mv):
        q = torch.quantile(conf64[m].flatten().float(), 0.95).clamp(min=1e-6)
        conf_n[m] = (conf64[m] / q).clamp(0, 1)

# base D (geom mask only) and trust S / Dt
D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
S, Dt = {}, torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
for m in range(Mv):
    for n in range(Mv):
        if m == n: continue
        D[m] += masks[(m, n)][0].to(latents.dtype)
        s_ = masks[(m, n)].to(latents.dtype) * (conf_n[m:m+1] ** KAPPA)
        S[(m, n)] = s_; Dt[m] += s_[0]
print(f"geom-mask coverage mean={float((D/max(Mv-1,1)).mean()):.3f}  trust_frac mean={float((Dt/max(Mv-1,1)).mean()):.3f}")


def build_noise(mode):
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    if mode == "indep":
        return torch.randn_like(latents)
    n_ref = torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype)
    return n_ref.repeat(Mv, 1, 1, 1)


def field_c(noise):
    with torch.no_grad():
        return pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                                float(params["t_start"]), params["t_delta"], use_coupling=False)


def jacobi(c, gamma, iters, Smap, Dmap, track=False):
    u = c.clone(); resid = []
    for _ in range(iters):
        u_new = torch.empty_like(u)
        for m in range(Mv):
            acc = torch.zeros_like(u[m:m+1])
            for n in range(Mv):
                if m == n: continue
                acc = acc + Smap[(m, n)].to(u.dtype) * pipe._warp_tensor(u[n:n+1], flows[(m, n)])
            u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * Dmap[m:m+1])
        if track: resid.append(float((u_new - u).abs().max()))
        u = u_new
    return (u, resid) if track else u


def apply_eval(u, noise, tag):
    with torch.no_grad():
        x = latents + params["step_scale"] * u
        x = pipe._pred_x0(x, t_end_idx, tgt_embed, noise[0] if isinstance(noise, list) else noise)
        imgs = pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())
    sub = os.path.join(results_dir, tag); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    return ph, cd


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")
log, resid_log = {}, {}
N_indep = build_noise("indep"); N_shared = build_noise("shared")
c_indep = field_c(N_indep); c_shared = field_c(N_shared)

def run(tag, u, noise):
    ph, cd = apply_eval(u, noise, tag); log[tag] = {"ph_loss": ph, "clip_dir": cd}
    print(f"{tag:<28} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

run("B0 indep g0",       c_indep, N_indep)
run("B1 shared g0(CRN)", c_shared, N_shared)
for g in (1.0, 2.0):
    run(f"B2 shared uni g{g}", jacobi(c_shared, g, 6, masks, D), N_shared)
for g in (1.0, 2.0, 4.0):
    u, r = jacobi(c_shared, g, 6, S, Dt, track=True); resid_log[f"T1 g{g}"] = r
    run(f"T1 trust-gate g{g}", u, N_shared)
u, r = jacobi(c_shared, 50.0, 30, S, Dt, track=True); resid_log["P1 g50"] = r
run("P1 proj P_C g50", u, N_shared)

print("\n" + "=" * 64)
print(f"GT floor = {floor:.4f}   (VGGT-geometry warp)")
print(f"{'config':<28} | {'Ph-Loss':<8} | {'CLIP-dir':<8}")
print("-" * 64)
for k, v in log.items():
    print(f"{k:<28} | {v['ph_loss']:<8.4f} | {v['clip_dir']:<8.4f}")
print("=" * 64)
print("Jacobi residual (Prop 2 check):")
for k, r in resid_log.items():
    print(f"  {k}: " + " ".join(f"{x:.4f}" for x in r))
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "scale": s, "kappa": KAPPA, "occ_tol": OCC_TOL,
               "geom_cov_mean": float((D/max(Mv-1,1)).mean()),
               "trust_frac_mean": float((Dt/max(Mv-1,1)).mean()),
               "log": log, "resid": resid_log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
