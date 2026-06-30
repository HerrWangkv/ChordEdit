"""VGGT-native confidence as the coupling/mode-lock GATE (the trust-gate done right).

Earlier trust-gate failed: it used depth_conf of the SOURCE x optical-flow mask (s = FBmask *
depth_conf^k) -- gated by source TEXTURE confidence (high on textured regions), the wrong signal,
and was counterproductive.

Right signal (RL3DEdit obs): VGGT confidence DROPS on inconsistent/blurry edited regions. So run
VGGT on the EDITED (independent) result -> conf is LOW exactly where the edit broke multi-view
consistency (the divergent bear). Gate g = 1 - norm(conf): couple/lock ONLY where conf is low,
keep sharp per-view where conf is high (already consistent). Purely VGGT-native (no GT poses for
the gate). Compares depth_conf vs world_points_conf.

  g = (1 - conf_norm)^pow ;  u = g * proj(u_indep) + (1-g) * u_indep

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       -e HF_HOME=/app/.hf_cache -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_vggtconf_gate.py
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
results_dir = "results/h6_vggtconf_gate"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
GEO_SIZE = 518
OCC_TOL = 0.10
GATE_POW = [1.0, 2.0]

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


def vggt_full(pil_list, size=GEO_SIZE):
    """Return depth(M,H,W), depth_conf(M,H,W), world_points_conf(M,H,W), extr(M,3,4)."""
    t = M._to_tensor_batch(pil_list, size, device)
    with torch.no_grad():
        pred = vggt(t.unsqueeze(0).to(torch.float32))
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    dconf = pred["depth_conf"][0].float()
    wconf = pred["world_points_conf"][0].float()
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"], (size, size))
    return depth, dconf, wconf, extr[0].float().cpu().numpy()


def build_flows_masks(depth, extr_gt, intr_gt, size):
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
            sc = 64.0 / size
            flows[(m, n)] = (F.interpolate(flow, size=(64, 64), mode="bilinear", align_corners=True) * sc).to(latents.dtype)
            masks[(m, n)] = F.interpolate(mask.view(1, 1, H, W), size=(64, 64), mode="bilinear", align_corners=True).to(latents.dtype)
    return flows, masks


def conf_to_gate(conf_MHW):
    """conf (M,H,W) tensor -> gate g (M,1,64,64) = (1 - norm(conf)) in [0,1], high where conf LOW."""
    c = conf_MHW.unsqueeze(1)                                   # (M,1,H,W)
    c64 = F.interpolate(c, size=(64, 64), mode="bilinear", align_corners=True)
    g = torch.empty_like(c64)
    for m in range(Mv):
        lo = torch.quantile(c64[m].flatten(), 0.05)
        hi = torch.quantile(c64[m].flatten(), 0.95).clamp(min=lo + 1e-6)
        cn = ((c64[m] - lo) / (hi - lo)).clamp(0, 1)
        g[m] = (1.0 - cn)                                       # low conf -> high gate
    return g.to(latents.dtype)


with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)
    depth_s, dconf_s, wconf_s, extr_vggt = vggt_full(images)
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


def save_heat(g, tag):
    hm = os.path.join(results_dir, tag); os.makedirs(hm, exist_ok=True)
    Gup = F.interpolate(g.float(), size=(512, 512), mode="bilinear", align_corners=True)
    for m in range(Mv):
        base = np.asarray(images[m].resize((512, 512))).astype(float)
        heat = Gup[m, 0].cpu().numpy()
        ov = base.copy(); ov[..., 0] = np.clip(base[..., 0] * (1 - heat) + 255 * heat, 0, 255)
        Image.fromarray(ov.astype('uint8')).save(os.path.join(hm, f"frame_{frame_indices[m]:05d}.png"))


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")
N = build_shared_noise(); u_indep = field_c(N)
log = {}

imgs_indep = decode_imgs(u_indep, N); save(imgs_indep, "indep")
ph, cd = evl(imgs_indep); log["indep (no coupling)"] = {"ph_loss": ph, "clip_dir": cd}
print(f"{'indep (no coupling)':<28} | Ph={ph:.4f} | CLIP={cd:.4f}")

u_glob = jacobi(u_indep, 50.0, 30)
imgs = decode_imgs(u_glob, N); save(imgs, "global_proj")
ph, cd = evl(imgs); log["global proj g50"] = {"ph_loss": ph, "clip_dir": cd}
print(f"{'global proj g50':<28} | Ph={ph:.4f} | CLIP={cd:.4f}")

# VGGT-native confidence on the EDITED (independent) result
with torch.no_grad():
    _d, dconf_e, wconf_e, _e = vggt_full(imgs_indep)
gates = {"depthconf": conf_to_gate(dconf_e), "worldconf": conf_to_gate(wconf_e)}
for name, g0 in gates.items():
    save_heat(g0, f"gate_{name}")
    print(f"  gate[{name}] mean={float(g0.mean()):.3f}")
    for gp in GATE_POW:
        g = g0 ** gp
        u_t = g * u_glob + (1.0 - g) * u_indep
        imgs = decode_imgs(u_t, N); save(imgs, f"{name}_pow{gp}")
        ph, cd = evl(imgs); log[f"{name} gate pow{gp}"] = {"ph_loss": ph, "clip_dir": cd}
        print(f"{name+' gate pow'+str(gp):<28} | Ph={ph:.4f} | CLIP={cd:.4f}")

print("\n" + "=" * 60)
print(f"GT floor = {floor:.4f}   (VGGT-native conf gate)")
print(f"{'config':<28} | {'Ph':<7} | {'CLIP':<7}")
print("-" * 60)
for k, v in log.items():
    print(f"{k:<28} | {v['ph_loss']:<7.4f} | {v['clip_dir']:<7.4f}")
print("=" * 60)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json  (+ gate_*/ heatmaps)")
