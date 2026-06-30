"""H5: training-free CROSS-VIEW attention. Share self-attention K/V across the M views so each
view attends into a shared pool -> the denoiser generates the SAME mode (identity/pose) in every
view, in each view's own geometry. No pixel warp (escapes the source-warp mismatch), no training.

RL3DEdit states cross-view attention is the FOUNDATION of consistency (FLUX-Kontext's native
cross-image self-attn); we inject it training-free into SD-turbo's self-attn (reference/extended
attention, cf. MasaCtrl / cross-frame attention).

Mechanism: in each self-attn (attn1) layer, K/V from all M views of the same (z-level, prompt)
group are concatenated; each view's queries attend to that shared pool. Cross-attn to text (attn2)
left untouched. Batch layout in _u_estimate = [G groups x M views]; _pred_x0 = [M views].

Sweep: off (baseline) vs on-all vs on-lowres (only feature maps <= MAXRES tokens, where structure
lives & cheaper). Shared noise (CRN) base. Run:
  docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HF_HOME=/app/.hf_cache -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_h5_xview.py
"""
import os, shutil, json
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
results_dir = "results/h6_h5_xview"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0

images = [Image.open(os.path.join(dataset_dir, n)).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
          for n in frame_names]
Mv = len(images)


class CrossViewAttnProcessor:
    """Self-attention with K/V shared across the Mv views of each consecutive group.
    state.enable toggles it; state.max_tokens restricts to feature maps with <= max_tokens (per view)."""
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

# install cross-view processors on self-attn (attn1); keep default on cross-attn (attn2)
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
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)


def build_shared_noise():
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    return torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype).repeat(Mv, 1, 1, 1)


def run_edit(noise):
    with torch.no_grad():
        u = pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                             float(params["t_start"]), params["t_delta"], use_coupling=False)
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
N = build_shared_noise()
log = {}

def go(tag, enable, max_tokens):
    xstate["enable"] = enable; xstate["max_tokens"] = max_tokens
    imgs = run_edit(N); save(imgs, tag)
    ph, cd = evl(imgs); log[tag] = {"ph_loss": ph, "clip_dir": cd}
    print(f"{tag:<26} | Ph={ph:.4f} | CLIP={cd:.4f}")

go("baseline (no xview)", False, 10**9)
go("xview lowres(<=256)", True, 256)        # 16x16 and below
go("xview midres(<=1024)", True, 1024)      # 32x32 and below
go("xview all", True, 10**9)

print("\n" + "=" * 54)
print(f"GT floor = {floor:.4f}   (H5 cross-view attention)")
print(f"{'config':<26} | {'Ph':<7} | {'CLIP':<7}")
print("-" * 54)
for k_, v in log.items():
    print(f"{k_:<26} | {v['ph_loss']:<7.4f} | {v['clip_dir']:<7.4f}")
print("=" * 54)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
