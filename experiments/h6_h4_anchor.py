"""H4 anchor-mode broadcast: lock the target MODE at generation (not on the field afterwards).

Diagnosis from 3 converging negatives (gamma / eta / FFT-band): multi-view inconsistency lives
at the TARGET-MODE level -- each view independently picks a different grizzly pose; warp W (from
the SOURCE) cannot align different modes. So NO field-level op (consensus/projection/band/phase)
can reconcile them. Fix: pick ONE anchor view's target and PROPAGATE it (warped) to all views,
so every view realizes the SAME pose. No averaging -> no blur; one mode -> consistent.

Mechanism (single-step, training-free):
  u_indep^(m) = per-view edit field (shared noise; CRN)
  x0_tgt^(m)  = latents^(m) + u_indep^(m)              # per-view target in x0/latent space
  anchor a fixed. For m != a, broadcast anchor's target via VGGT-geometry warp:
     u_bc^(m) = w * ( warp_{a->m}(x0_tgt^(a)) - latents^(m) ) + (1-w) * u_indep^(m)
  w = covisibility mask (occlusion-aware) * blend; disocclusion falls back to own target.

This is anchor-propagate INSIDE the transport field (theory C3: anchor = boundary condition of
the coupling). Differentiator vs EditP23/IN2N: single-step + VGGT-geometry warp + field formalism.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_h4_anchor.py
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
results_dir = "results/h6_h4_anchor"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
GEO_SIZE = 518
OCC_TOL = 0.10
BLENDS = [1.0, 0.7]          # how strongly to trust the warped anchor target in covisible region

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
            sc = 64.0 / size
            flows[(m, n)] = (F.interpolate(flow, size=(64, 64), mode="bilinear", align_corners=True) * sc).to(latents.dtype)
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
    conf_mean = [float(np.mean(conf[m])) for m in range(Mv)]
    anchor_best = int(np.argmax(conf_mean))
    print(f"per-view depth-conf mean = {[round(c,3) for c in conf_mean]} -> best anchor = view {anchor_best}")


def build_shared_noise():
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    return torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype).repeat(Mv, 1, 1, 1)


def field_c(noise):
    with torch.no_grad():
        return pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                                float(params["t_start"]), params["t_delta"], use_coupling=False)


def broadcast(u_indep, anchor, blend):
    """Propagate anchor's target x0 (warped) to all other views."""
    x0_tgt = latents + u_indep                              # (M,4,64,64)
    u = u_indep.clone()
    for m in range(Mv):
        if m == anchor: continue
        warped_tgt = pipe._warp_tensor(x0_tgt[anchor:anchor+1], flows[(m, anchor)])
        w = masks[(m, anchor)].to(u.dtype) * blend
        u_bc = warped_tgt - latents[m:m+1]
        u[m:m+1] = w * u_bc + (1.0 - w) * u_indep[m:m+1]
    return u


def apply_eval(u, noise, tag):
    with torch.no_grad():
        x = latents + params["step_scale"] * u
        x = pipe._pred_x0(x, t_end_idx, tgt_embed, noise)
        imgs = pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())
    sub = os.path.join(results_dir, tag); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    return ph, cd


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")
N = build_shared_noise(); u_indep = field_c(N)
log = {}

def run(tag, u):
    ph, cd = apply_eval(u, N, tag); log[tag] = {"ph_loss": ph, "clip_dir": cd}
    print(f"{tag:<26} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

run("ref shared g0 (no lock)", u_indep)
for a in sorted(set([anchor_best, 0])):
    for bl in BLENDS:
        run(f"H4 anchor{a} blend{bl}", broadcast(u_indep, a, bl))

print("\n" + "=" * 60)
print(f"GT floor = {floor:.4f}   (H4 anchor-mode broadcast, VGGT-geom warp)")
print(f"{'config':<26} | {'Ph-Loss':<8} | {'CLIP-dir':<8}")
print("-" * 60)
for k, v in log.items():
    print(f"{k:<26} | {v['ph_loss']:<8.4f} | {v['clip_dir']:<8.4f}")
print("=" * 60)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "anchor_best": anchor_best, "conf_mean": conf_mean, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
