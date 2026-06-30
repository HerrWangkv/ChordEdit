"""TGC + detail-residual: de-blur the P_C projection (P1) WITHOUT losing its near-floor consistency.

Observation (h6_tgc): P1 = hard projection onto warp-consistent subspace gives Ph-Loss 0.098
(=1.09x floor, near-perfect geometric consistency) and BEST source-structure fidelity (keeps
pedestal/pose, most saturated), but is the SOFTEST (sharpness 282 vs source 754) -> low CLIP-dir.
The only real deficit is high-frequency detail lost to consensus low-pass.

Fix: consensus gives a CONSISTENT low-frequency base; add back the per-view HIGH-frequency detail:
    u = u_base + eta * highpass( c_shared )
where highpass(c) = c - blur(c) (blur = avg pool in 64x64 latent). Low-freq structure (which
dominates Ph-Loss reprojection) stays consensus-locked; per-view texture detail is restored.
Sweep eta on two bases: P1 (projection) and T1 g1 (current best working point).

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_tgc_detail.py
"""
import os, shutil, json
import torch
import torch.nn.functional as F
from PIL import Image
from pipeline_chord import ChordEditPipeline
import metrics_mvc as M

device = "cuda"
model_root = "weights/sd-turbo"
dataset_dir = "data/in2n/bear/images"
transforms_path = "data/in2n/bear/transforms.json"
frame_indices = [1, 2, 3, 4]
frame_names = [f"frame_{i:05d}.jpg" for i in frame_indices]
results_dir = "results/h6_tgc_detail"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
KAPPA = 2.0
ETAS = [0.0, 0.3, 0.6, 1.0]
BLUR_K = 5   # avg-pool kernel for low-pass in latent space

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

with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    flows, masks = pipe._compute_flows_and_masks(images, flow_threshold=2.0)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)
    _depth, conf, _extr = M.vggt_predict_depth(vggt, images, 518, device)
    conf_t = torch.from_numpy(conf).to(device=device, dtype=latents.dtype).unsqueeze(1)
    conf64 = F.interpolate(conf_t, size=(64, 64), mode="bilinear", align_corners=True)
    conf_n = torch.empty_like(conf64)
    for m in range(Mv):
        q = torch.quantile(conf64[m].flatten().float(), 0.95).clamp(min=1e-6)
        conf_n[m] = (conf64[m] / q).clamp(0, 1)

# trust gate S / Dt (same as h6_tgc)
S, Dt = {}, torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
for m in range(Mv):
    for n in range(Mv):
        if m == n: continue
        s = masks[(m, n)].to(latents.dtype) * (conf_n[m:m+1] ** KAPPA)
        S[(m, n)] = s
        Dt[m] += s[0]


def build_shared_noise():
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    n_ref = torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype)
    return n_ref.repeat(Mv, 1, 1, 1)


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
                acc = acc + S[(m, n)].to(u.dtype) * pipe._warp_tensor(u[n:n+1], flows[(m, n)])
            u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * Dt[m:m+1])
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
    return ph, cd


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")
N = build_shared_noise()
c = field_c(N)
hp = highpass(c)
bases = {"P1(proj g50)": jacobi(c, 50.0, 30), "T1(g1)": jacobi(c, 1.0, 6)}

log = {}
for bname, ubase in bases.items():
    for eta in ETAS:
        u = ubase + eta * hp
        tag = f"{bname} +eta{eta}"
        ph, cd = apply_eval(u, N, tag)
        log[tag] = {"ph_loss": ph, "clip_dir": cd}
        print(f"{tag:<24} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

print("\n" + "=" * 60)
print(f"GT floor = {floor:.4f}   (eta=0 reproduces pure base)")
print(f"{'config':<24} | {'Ph-Loss':<8} | {'CLIP-dir':<8}")
print("-" * 60)
for k, v in log.items():
    print(f"{k:<24} | {v['ph_loss']:<8.4f} | {v['clip_dir']:<8.4f}")
print("=" * 60)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "blur_k": BLUR_K, "kappa": KAPPA, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
