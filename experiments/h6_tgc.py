"""TGC: CRN + Trust-Gated Consensus -- push consistency up WITHOUT paying fidelity.

Theory (theory_derivation + 3-ceiling analysis):
  On the cycle-consistent covisible support, warp-consensus is ~appearance-preserving
  (warped neighbors already agree there -> averaging ~= identity, no blur). Fidelity loss
  ONLY comes from coupling OFF that support (warp conflicts -> averaging different content
  -> blur). So gate coupling by per-pixel correspondence TRUST: crank consensus where it is
  geometrically free, fall back to the data term where it is not.

  Prop 2 (l-inf contraction) holds for ANY trust weight s in [0,1]  => convergence preserved.

Trust gate (in view-m coordinates, per pair m<-n):
  s_{m<-n} = FB_consistency_mask_{m<-n}  x  depth_conf_m ^ kappa
    - FB mask: _compute_flows_and_masks (soft, 64x64) = warp cycle-consistency (ceiling B)
    - depth_conf_m: VGGT confidence of target view m, normalized, downsampled to 64x64

Configs:
  B0 indep g=0            (ChordEdit baseline)
  B1 shared g=0           (CRN; current best fidelity)
  B2 shared uniform g     (current best consistency, drops CLIP)
  T1 shared + trust-gate uniform g          (core)
  T2 shared + per-pixel g(p) ~ trust        (core)
  P1 shared + hard projection P_C (g->big on trust support)   (guarantee-on-support point)
All non-baseline configs use shared (CRN) noise + shared cleanup.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_tgc.py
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
results_dir = "results/h6_tgc"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
JACOBI_ITERS = 6
PROJ_ITERS = 30          # more iters for g->big (P_C); q->1 so slower
KAPPA = 2.0              # depth_conf sharpness in trust gate
REF = 0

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

    # --- depth confidence (target-view geometric trust), normalized + downsampled to 64x64 ---
    _depth, conf, _extr = M.vggt_predict_depth(vggt, images, 518, device)   # conf: (M,518,518) np
    conf_t = torch.from_numpy(conf).to(device=device, dtype=latents.dtype).unsqueeze(1)  # (M,1,518,518)
    conf64 = F.interpolate(conf_t, size=(64, 64), mode="bilinear", align_corners=True)   # (M,1,64,64)
    # per-view normalize to [0,1] by 95th percentile (robust to outliers)
    conf_n = torch.empty_like(conf64)
    for m in range(Mv):
        q = torch.quantile(conf64[m].flatten().float(), 0.95).clamp(min=1e-6)
        conf_n[m] = (conf64[m] / q).clamp(0, 1)

# --- base D (FB mask only) and trust S / D_trust ---
D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
S, Dt = {}, torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
for m in range(Mv):
    for n in range(Mv):
        if m == n: continue
        D[m] += masks[(m, n)][0].to(latents.dtype)
        s = masks[(m, n)].to(latents.dtype) * (conf_n[m:m+1] ** KAPPA)   # view-m coords
        S[(m, n)] = s
        Dt[m] += s[0]
# per-pixel trust fraction in [0,1] for T2 (how many views trust this pixel, normalized)
trust_frac = (Dt / max(Mv - 1, 1)).clamp(0, 1)   # (M,1,64,64)


def build_noise(mode):
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    if mode == "indep":
        return torch.randn_like(latents)
    n_ref = torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype)
    return n_ref.repeat(Mv, 1, 1, 1)   # shared (CRN)


def field_c(noise):
    with torch.no_grad():
        return pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                                float(params["t_start"]), params["t_delta"], use_coupling=False)


def jacobi(c, gamma, iters, Smap, Dmap, gamma_map=None, track=False):
    """Generic trust-gated damped-Jacobi for (star). gamma_map: optional per-view (M,1,64,64) scaling.
    Smap[(m,n)] is the gate in view-m coords; Dmap[m] = sum_n Smap[(m,n)]."""
    u = c.clone(); resid = []
    for _ in range(iters):
        u_new = torch.empty_like(u)
        for m in range(Mv):
            acc = torch.zeros_like(u[m:m+1])
            for n in range(Mv):
                if m == n: continue
                acc = acc + Smap[(m, n)].to(u.dtype) * pipe._warp_tensor(u[n:n+1], flows[(m, n)])
            g = gamma if gamma_map is None else (gamma * gamma_map[m:m+1])
            u_new[m:m+1] = (c[m:m+1] + g * acc) / (1.0 + g * Dmap[m:m+1])
        if track:
            resid.append(float((u_new - u).abs().max()))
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
print(f"\nGT floor = {floor:.4f}   (trust_frac mean={float(trust_frac.mean()):.3f})\n")

log, resid_log = {}, {}
N_indep = build_noise("indep")
N_shared = build_noise("shared")
c_indep = field_c(N_indep)
c_shared = field_c(N_shared)

def run(tag, u, noise):
    ph, cd = apply_eval(u, noise, tag)
    log[tag] = {"ph_loss": ph, "clip_dir": cd}
    print(f"{tag:<28} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

# --- reference frontier ---
run("B0 indep g0",        c_indep, N_indep)
run("B1 shared g0(CRN)",  c_shared, N_shared)
for g in (1.0, 2.0):
    run(f"B2 shared uni g{g}", jacobi(c_shared, g, JACOBI_ITERS, masks, D), N_shared)

# --- T1: trust-gated uniform gamma (core). also track residual to verify Prop 2 under soft s ---
for g in (1.0, 2.0, 4.0):
    u, r = jacobi(c_shared, g, JACOBI_ITERS, S, Dt, track=True)
    resid_log[f"T1 g{g}"] = r
    run(f"T1 trust-gate uni g{g}", u, N_shared)

# --- T2: per-pixel gamma(p) ~ trust (core) ---
for g in (2.0, 4.0):
    run(f"T2 trust per-px g{g}", jacobi(c_shared, g, JACOBI_ITERS, S, Dt, gamma_map=trust_frac), N_shared)

# --- P1: hard projection P_C on trust support (g->big) ---
u, r = jacobi(c_shared, 50.0, PROJ_ITERS, S, Dt, track=True)
resid_log["P1 g50"] = r
run("P1 proj P_C g50", u, N_shared)

print("\n" + "=" * 64)
print(f"GT floor = {floor:.4f}")
print(f"{'config':<28} | {'Ph-Loss':<8} | {'CLIP-dir':<8}")
print("-" * 64)
for k, v in log.items():
    print(f"{k:<28} | {v['ph_loss']:<8.4f} | {v['clip_dir']:<8.4f}")
print("=" * 64)
print("Jacobi residual (Prop 2 check, soft s):")
for k, r in resid_log.items():
    print(f"  {k}: " + " ".join(f"{x:.4f}" for x in r))

with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "kappa": KAPPA, "trust_frac_mean": float(trust_frac.mean()),
               "log": log, "resid": resid_log}, f, indent=2)
print(f"\nSaved -> {results_dir}/summary.json")
