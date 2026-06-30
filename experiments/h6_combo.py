"""COMBO: cross-view attention (mode-lock) + Trust-Gated Consensus (geometry-lock).

Orthogonal failure modes, stacked:
  - H5 cross-view attention locks the EDIT MODE (same grizzly identity/pose in every view) by
    sharing self-attn K/V across views inside the UNet. Fixes mode divergence the warp can never
    fix (warp comes from the source statue geometry; it can't reconcile a walking vs lying bear).
    Visually strong, but Ph-Loss (geometry reprojection) under-credits it (~5%).
  - TGC trust-gated damped-Jacobi locks GEOMETRY on the cycle-consistent covisible support,
    where warp-consensus ~= appearance-preserving (free consistency, no blur). Pushes Ph-Loss down.

Pipeline per config:
  1. (optional) install cross-view processors on attn1, enabled up to max_tokens.
  2. field c = _u_estimate(...) -- now MODE-LOCKED if xview on (must recompute per xview setting).
  3. (optional) trust-gated Jacobi refine c -> u on the geometry support.
  4. x = latents + step*u ; cleanup _pred_x0 (xview still on) ; decode.

Metrics: Ph-Loss (geometry consistency) + CLIP-dir (fidelity). Also a cross-view DINO/CLIP-feature
mode-consistency proxy so the mode-lock gain is visible, not just the geometry gain.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_combo.py
"""
import os, shutil, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pipeline_chord import ChordEditPipeline
import metrics_mvc as M
from diffusers.models.attention_processor import AttnProcessor2_0

device = "cuda"
model_root = "weights/sd-turbo"
dataset_dir = "data/in2n/bear/images"
transforms_path = "data/in2n/bear/transforms.json"
frame_indices = [1, 2, 3, 4]
frame_names = [f"frame_{i:05d}.jpg" for i in frame_indices]
results_dir = "results/h6_combo"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
JACOBI_ITERS = 6
PROJ_ITERS = 30
KAPPA = 2.0
XVIEW_MAXTOK = 1024      # midres (<=32x32): best from H5 (structure lives here, cheap)

images = [Image.open(os.path.join(dataset_dir, n)).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
          for n in frame_names]
Mv = len(images)


class CrossViewAttnProcessor:
    """Self-attention with K/V shared across the Mv views of each group; toggled by state."""
    def __init__(self, n_views, state):
        self.n_views = n_views; self.state = state

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *a, **k):
        residual = hidden_states
        is_self = encoder_hidden_states is None
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        B, T, _ = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        ehs = hidden_states if is_self else encoder_hidden_states
        if (not is_self) and attn.norm_cross:
            ehs = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(ehs); value = attn.to_v(ehs)

        share = (is_self and self.state["enable"] and self.n_views > 1 and B % self.n_views == 0
                 and T <= self.state["max_tokens"])
        if share:
            C = key.shape[-1]; G = B // self.n_views
            def _sh(x):
                xg = x.view(G, self.n_views, T, C).reshape(G, self.n_views * T, C)
                return xg.unsqueeze(1).expand(G, self.n_views, self.n_views * T, C).reshape(B, self.n_views * T, C)
            key = _sh(key); value = _sh(value)

        inner_dim = key.shape[-1]; head_dim = inner_dim // attn.heads
        query = query.view(B, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(B, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(B, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None: query = attn.norm_q(query)
        if attn.norm_k is not None: key = attn.norm_k(key)
        out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, -1, attn.heads * head_dim).to(query.dtype)
        out = attn.to_out[0](out); out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection: out = out + residual
        return out / attn.rescale_output_factor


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

xstate = {"enable": False, "max_tokens": 10 ** 9}
procs = {}
for name in pipe.unet.attn_processors.keys():
    if name.endswith("attn1.processor"):
        procs[name] = CrossViewAttnProcessor(Mv, xstate)
    else:
        procs[name] = AttnProcessor2_0()
pipe.unet.set_attn_processor(procs)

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

# trust gate S / Dt (view-m coords), and FB-only D for ungated baselines
D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
S, Dt = {}, torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
for m in range(Mv):
    for n in range(Mv):
        if m == n: continue
        D[m] += masks[(m, n)][0].to(latents.dtype)
        s = masks[(m, n)].to(latents.dtype) * (conf_n[m:m+1] ** KAPPA)
        S[(m, n)] = s
        Dt[m] += s[0]


def build_shared_noise():
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    return torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype).repeat(Mv, 1, 1, 1)


def field_c(noise, xview, max_tok):
    """field estimate; xview toggles cross-view attention INSIDE _u_estimate."""
    xstate["enable"] = xview; xstate["max_tokens"] = max_tok
    with torch.no_grad():
        c = pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                             float(params["t_start"]), params["t_delta"], use_coupling=False)
    return c


def highpass(x, k=5):
    """latent high-freq = x - local mean (avg_pool kxk). Carries texture/edit detail, not pose."""
    pad = k // 2
    lo = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    return x - lo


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


def decode(u, noise, xview, max_tok, t_end=T_END, n_prox=1):
    """n_prox proximal-refinement passes (ChordEdit optional component) at level t_end,
    target prompt only, cross-view attention ON -> amplify target semantics consistently."""
    xstate["enable"] = xview; xstate["max_tokens"] = max_tok
    with torch.no_grad():
        x = latents + params["step_scale"] * u
        idx = pipe._time_to_index(Mv, t_end, device=device)
        for _ in range(max(n_prox, 0)):
            x = pipe._pred_x0(x, idx, tgt_embed, noise)
        return pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())


# --- cross-view mode-consistency proxy: pairwise cosine of CLIP image features over views ---
@torch.no_grad()
def mode_consistency(imgs):
    inp = clip.proc(text=[target_prompt], images=list(imgs),
                    return_tensors="pt", padding=True).to(clip.device)
    out = clip.model(**inp)
    feat = F.normalize(out.image_embeds, dim=-1)
    sims = []
    for i in range(Mv):
        for j in range(i + 1, Mv):
            sims.append(float((feat[i] * feat[j]).sum()))
    return float(np.mean(sims))


def evl(imgs):
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    mc = mode_consistency(imgs)
    return ph, cd, mc


def save(imgs, tag):
    sub = os.path.join(results_dir, tag); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")
N = build_shared_noise()
log = {}


def run(tag, xview, max_tok, gamma, Smap, Dmap, iters, eta=0.0, proj_detail=False,
        t_end=T_END, n_prox=1):
    c = field_c(N, xview, max_tok)
    u = c if gamma <= 0 else jacobi(c, gamma, iters, Smap, Dmap)
    if eta > 0:
        hp = highpass(c)
        if proj_detail:
            hp = jacobi(hp, gamma, iters, Smap, Dmap)
        u = u + eta * hp
    imgs = decode(u, N, xview, max_tok, t_end=t_end, n_prox=n_prox)
    save(imgs, tag)
    ph, cd, mc = evl(imgs); log[tag] = {"ph_loss": ph, "clip_dir": cd, "mode_cons": mc}
    print(f"{tag:<32} | Ph={ph:.4f} | CLIP={cd:.4f} | ModeCons={mc:.4f}")


# committed locked corner = xview + P1 g50 (eta0). De-stony via ChordEdit's OPTIONAL component:
# proximal refinement (target-only denoise) -- amplify target semantics for this challenging edit,
# run with cross-view attention ON so the amplification stays multi-view consistent.
run("B1 shared CRN",            False, 0,            0.0,  S, Dt, 0)
run("LOCKED eta0 prox1@0.30",   True,  XVIEW_MAXTOK, 50.0, S, Dt, PROJ_ITERS)                 # current
# stronger single proximal refinement: raise re-noise level t_end
for te in (0.40, 0.50, 0.60):
    run(f"LOCKED prox1@{te}",   True,  XVIEW_MAXTOK, 50.0, S, Dt, PROJ_ITERS, t_end=te)
# iterated proximal refinement at moderate level
for npx in (2, 3):
    run(f"LOCKED prox{npx}@0.40", True, XVIEW_MAXTOK, 50.0, S, Dt, PROJ_ITERS, t_end=0.40, n_prox=npx)

print("\n" + "=" * 70)
print(f"GT floor = {floor:.4f}   (ModeCons = mean pairwise CLIP-img cosine across views)")
print(f"{'config':<30} | {'Ph':<7} | {'CLIP':<7} | {'ModeCons':<8}")
print("-" * 70)
for k, v in log.items():
    print(f"{k:<30} | {v['ph_loss']:<7.4f} | {v['clip_dir']:<7.4f} | {v['mode_cons']:<8.4f}")
print("=" * 70)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
