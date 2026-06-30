"""Unified multi-view-editing idea comparison engine.

One script to run and compare every mechanism we have explored, by name, on any IN2N scene.
It consolidates the scattered experiments/h6_*.py prototypes into a single recipe registry so
new ideas are expressed as a Recipe (a bag of knobs), not a new copy-pasted script.

Mechanisms (all training-free, single-step ChordEdit backbone):
  - noise        : "shared" (CRN, mode-locking) | "indep" (per-view)            [h6_star_h1]
  - xview        : cross-view self-attn K/V sharing -> locks edit MODE          [h6_h5_xview]
  - gamma/trust  : trust-gated damped-Jacobi consensus -> locks GEOMETRY        [h6_tgc]
                   gamma->big with trust = hard projection P_C onto warp-subspace
  - eta          : detail-residual u += eta*highpass(c) (proj_detail = consistent variant)
  - t_end/n_prox : ChordEdit OPTIONAL proximal refinement (target-only denoise) strength

Metrics: Ph-Loss (VGGT depth + GT pose reprojection; geometry consistency, floor printed),
         CLIP-dir (edit fidelity), ModeCons (cross-view CLIP-image cosine; semantic mode).

Usage (inside the chordedit-vggt docker, GPU set via CUDA_VISIBLE_DEVICES):
  python3 compare.py --scene bear --methods baseline,crn,tgc_t1,combo_xview_p1,prox06
  python3 compare.py --list                       # show all registered recipes
  python3 compare.py --scene face --frames 1,2,3,4 \
      --source-prompt "a photo of a man" --target-prompt "a photo of a clown" --methods crn,combo_xview_p1

  docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/app/.hf_cache \
    -w /app -v "$(pwd)":/app chordedit-vggt python3 compare.py --scene bear --methods all
"""
import os, json, argparse
from dataclasses import dataclass, field, asdict
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pipeline_chord import ChordEditPipeline
import metrics_mvc as M
from diffusers.models.attention_processor import AttnProcessor2_0

# ----------------------------------------------------------------------------- config
MODEL_ROOT = "weights/sd-turbo"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
KAPPA = 2.0                       # depth_conf sharpness in trust gate
DEFAULT_FRAMES = [1, 2, 3, 4]

# default prompts per IN2N scene (override on CLI for the rest)
SCENE_PROMPTS = {
    "bear": ("a photography of a stone bear statue", "a photography of a grizzly bear"),
}


@dataclass
class Recipe:
    """A bag of mechanism knobs. Every idea we tried is one of these."""
    desc: str = ""
    noise: str = "shared"            # "shared" (CRN) | "indep"
    xview: bool = False              # cross-view attention (mode-lock)
    xview_maxtok: int = 1024         # share K/V only on feature maps <= this many tokens
    gamma: float = 0.0               # consensus coupling strength (0 = off)
    trust: bool = True               # True: trust-gated S/Dt ; False: FB-only mask D
    jacobi_iters: int = 6            # damped-Jacobi iterations (use 30 for projection gamma>=20)
    eta: float = 0.0                 # detail-residual weight
    proj_detail: bool = False        # project the detail residual too (consistent fur)
    t_end: float = T_END             # proximal-refinement strength (re-noise level)
    n_prox: int = 1                  # number of proximal-refinement passes


# ----------------------------------------------------------------------------- registry
REGISTRY: dict[str, Recipe] = {
    # --- references ---
    "baseline":   Recipe("indep noise, no coupling (ChordEdit single-view baseline)", noise="indep"),
    "crn":        Recipe("shared noise only (CRN); best fidelity reference", noise="shared"),
    # --- TGC trust-gated consensus (geometry lock) ---
    "tgc_t1":     Recipe("CRN + trust-gate uniform gamma=1 (balanced TGC)", gamma=1.0),
    "tgc_t2":     Recipe("CRN + trust-gate uniform gamma=2", gamma=2.0),
    "tgc_p1":     Recipe("CRN + hard projection P_C (gamma=50); guarantee-on-support",
                         gamma=50.0, jacobi_iters=30),
    "uni_g1":     Recipe("CRN + UNgated uniform gamma=1 (FB mask only; ablation vs tgc_t1)",
                         gamma=1.0, trust=False),
    # --- cross-view attention (mode lock) ---
    "xview":      Recipe("CRN + cross-view attention midres (mode-lock only)", xview=True),
    "xview_all":  Recipe("CRN + cross-view attention all layers", xview=True, xview_maxtok=10**9),
    # --- COMBO: mode-lock x geometry-lock ---
    "combo_xview_t1": Recipe("xview + trust-gate gamma=1 (balanced combo)", xview=True, gamma=1.0),
    "combo_xview_t2": Recipe("xview + trust-gate gamma=2", xview=True, gamma=2.0),
    "combo_xview_p1": Recipe("xview + projection P_C gamma=50 (locked corner; soft)",
                             xview=True, gamma=50.0, jacobi_iters=30),
    # --- fidelity recovery on the locked corner ---
    "locked_eta03": Recipe("locked corner + detail-residual eta=0.3 (best fully-locked)",
                           xview=True, gamma=50.0, jacobi_iters=30, eta=0.3),
    "locked_eta06": Recipe("locked corner + detail-residual eta=0.6 (real fur, lock breaks)",
                           xview=True, gamma=50.0, jacobi_iters=30, eta=0.6),
    "locked_projeta": Recipe("locked corner + PROJECTED detail eta=1.0 (consistent, stays soft)",
                             xview=True, gamma=50.0, jacobi_iters=30, eta=1.0, proj_detail=True),
    "prox05":     Recipe("locked corner + stronger proximal refinement t_end=0.50",
                         xview=True, gamma=50.0, jacobi_iters=30, t_end=0.50),
    "prox06":     Recipe("locked corner + proximal refinement t_end=0.60 (best ModeCons)",
                         xview=True, gamma=50.0, jacobi_iters=30, t_end=0.60),
}


# ----------------------------------------------------------------------------- cross-view attn
class CrossViewAttnProcessor:
    """Self-attention with K/V shared across the Mv views of each group; toggled by `state`."""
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


def highpass(x, k=5):
    pad = k // 2
    lo = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    return x - lo


# ----------------------------------------------------------------------------- engine
class Comparator:
    def __init__(self, scene, frames, source_prompt, target_prompt, device="cuda"):
        self.device = device
        self.scene = scene
        self.frames = frames
        self.frame_names = [f"frame_{i:05d}.jpg" for i in frames]
        self.dataset_dir = f"data/in2n/{scene}/images"
        self.transforms_path = f"data/in2n/{scene}/transforms.json"
        self.source_prompt = source_prompt
        self.target_prompt = target_prompt

        self.images = [Image.open(os.path.join(self.dataset_dir, n)).convert("RGB")
                       .resize((512, 512), Image.Resampling.LANCZOS) for n in self.frame_names]
        self.Mv = len(self.images)

        cp = {"unet_path": f"{MODEL_ROOT}/unet", "scheduler_path": f"{MODEL_ROOT}/scheduler",
              "vae_path": f"{MODEL_ROOT}/vae", "tokenizer_path": f"{MODEL_ROOT}/tokenizer",
              "text_encoder_path": f"{MODEL_ROOT}/text_encoder"}
        self.cfg = {"noise_samples": 1, "n_steps": 1, "t_start": T_START, "t_end": T_END,
                    "t_delta": T_DELTA, "step_scale": STEP, "cleanup": True}
        print("Loading pipeline...")
        self.pipe = ChordEditPipeline.from_local_weights(component_paths=cp, default_edit_config=self.cfg,
                device=device, torch_dtype=torch.bfloat16, image_size=512,
                use_center_crop=False, compute_dtype=torch.bfloat16)
        from vggt.models.vggt import VGGT
        self.vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
        for p in self.vggt.parameters(): p.requires_grad = False
        self.clip = M.ClipDirectional(device)

        # install cross-view processors on self-attn (attn1); default on cross-attn (attn2)
        self.xstate = {"enable": False, "max_tokens": 10 ** 9}
        procs = {}
        for name in self.pipe.unet.attn_processors.keys():
            procs[name] = (CrossViewAttnProcessor(self.Mv, self.xstate)
                           if name.endswith("attn1.processor") else AttnProcessor2_0())
        self.pipe.unet.set_attn_processor(procs)

        self._precompute()

    def _precompute(self):
        p = self.pipe
        with torch.no_grad():
            pix = torch.cat([p._prepare_image_tensor(im) for im in self.images], dim=0)
            self.latents = p._encode_image_to_latent(pix)
            self.src_embed = p.encode_prompt([self.source_prompt]).repeat(self.Mv, 1, 1)
            self.tgt_embed = p.encode_prompt([self.target_prompt]).repeat(self.Mv, 1, 1)
            self.params = p._prepare_edit_params(self.cfg)
            self.flows, self.masks = p._compute_flows_and_masks(self.images, flow_threshold=2.0)
            _d, conf, _e = M.vggt_predict_depth(self.vggt, self.images, 518, self.device)
            conf_t = torch.from_numpy(conf).to(self.device, self.latents.dtype).unsqueeze(1)
            conf64 = F.interpolate(conf_t, size=(64, 64), mode="bilinear", align_corners=True)
            conf_n = torch.empty_like(conf64)
            for m in range(self.Mv):
                q = torch.quantile(conf64[m].flatten().float(), 0.95).clamp(min=1e-6)
                conf_n[m] = (conf64[m] / q).clamp(0, 1)
        # FB-only D, trust S/Dt
        dt = self.latents.dtype
        self.D = torch.zeros((self.Mv, 1, 64, 64), device=self.device, dtype=dt)
        self.S, self.Dt = {}, torch.zeros((self.Mv, 1, 64, 64), device=self.device, dtype=dt)
        for m in range(self.Mv):
            for n in range(self.Mv):
                if m == n: continue
                self.D[m] += self.masks[(m, n)][0].to(dt)
                s = self.masks[(m, n)].to(dt) * (conf_n[m:m+1] ** KAPPA)
                self.S[(m, n)] = s
                self.Dt[m] += s[0]
        self.floor = M.ph_loss(self.images, self.vggt, self.transforms_path,
                               self.frame_names, self.device)["ph_loss"]

    def _noise(self, mode):
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        if mode == "indep":
            return torch.randn_like(self.latents)
        n = torch.randn((1, 4, 64, 64), device=self.device, dtype=self.latents.dtype)
        return n.repeat(self.Mv, 1, 1, 1)

    def _field(self, noise, xview, max_tok):
        self.xstate["enable"] = xview; self.xstate["max_tokens"] = max_tok
        with torch.no_grad():
            return self.pipe._u_estimate(self.latents, self.src_embed, self.tgt_embed, [noise],
                                         float(self.params["t_start"]), self.params["t_delta"],
                                         use_coupling=False)

    def _jacobi(self, c, gamma, iters, Smap, Dmap):
        u = c.clone()
        for _ in range(iters):
            u_new = torch.empty_like(u)
            for m in range(self.Mv):
                acc = torch.zeros_like(u[m:m+1])
                for n in range(self.Mv):
                    if m == n: continue
                    acc = acc + Smap[(m, n)].to(u.dtype) * self.pipe._warp_tensor(u[n:n+1], self.flows[(m, n)])
                u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * Dmap[m:m+1])
            u = u_new
        return u

    def _decode(self, u, noise, xview, max_tok, t_end, n_prox):
        self.xstate["enable"] = xview; self.xstate["max_tokens"] = max_tok
        with torch.no_grad():
            x = self.latents + self.params["step_scale"] * u
            idx = self.pipe._time_to_index(self.Mv, t_end, device=self.device)
            for _ in range(max(n_prox, 0)):
                x = self.pipe._pred_x0(x, idx, self.tgt_embed, noise)
            return self.pipe._tensor_to_pil(self.pipe._decode_latent_to_image(x).detach().cpu())

    @torch.no_grad()
    def _mode_cons(self, imgs):
        inp = self.clip.proc(text=[self.target_prompt], images=list(imgs),
                             return_tensors="pt", padding=True).to(self.clip.device)
        feat = F.normalize(self.clip.model(**inp).image_embeds, dim=-1)
        sims = [float((feat[i] * feat[j]).sum()) for i in range(self.Mv) for j in range(i + 1, self.Mv)]
        return float(np.mean(sims))

    def run(self, r: Recipe):
        Smap, Dmap = (self.S, self.Dt) if r.trust else (self.masks, self.D)
        c = self._field(self._noise(r.noise), r.xview, r.xview_maxtok)
        u = c if r.gamma <= 0 else self._jacobi(c, r.gamma, r.jacobi_iters, Smap, Dmap)
        if r.eta > 0:
            hp = highpass(c)
            if r.proj_detail and r.gamma > 0:
                hp = self._jacobi(hp, r.gamma, r.jacobi_iters, Smap, Dmap)
            u = u + r.eta * hp
        noise = self._noise(r.noise)
        imgs = self._decode(u, noise, r.xview, r.xview_maxtok, r.t_end, r.n_prox)
        ph = M.ph_loss(imgs, self.vggt, self.transforms_path, self.frame_names, self.device)["ph_loss"]
        cd, _ = self.clip.score(self.images, imgs, self.source_prompt, self.target_prompt)
        mc = self._mode_cons(imgs)
        return imgs, {"ph_loss": ph, "clip_dir": cd, "mode_cons": mc}


# ----------------------------------------------------------------------------- figure
def grid(scene_imgs, rows, frames, out_path, cell=256, lbl=320):
    nf = len(frames)
    W = lbl + cell * nf; H = cell * len(rows)
    canvas = Image.new("RGB", (W, H), (245, 245, 245)); dr = ImageDraw.Draw(canvas)
    for ri, (label, imgs) in enumerate(rows):
        dr.text((8, ri * cell + cell // 2 - 8), label, fill=(0, 0, 0))
        for ci in range(nf):
            canvas.paste(imgs[ci].resize((cell, cell)), (lbl + ci * cell, ri * cell))
    canvas.save(out_path)
    return out_path


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="bear")
    ap.add_argument("--frames", default=",".join(map(str, DEFAULT_FRAMES)))
    ap.add_argument("--methods", default="baseline,crn,tgc_t1,combo_xview_p1,prox06",
                    help="comma list of recipe names, or 'all'")
    ap.add_argument("--source-prompt", default=None)
    ap.add_argument("--target-prompt", default=None)
    ap.add_argument("--out", default=None, help="output dir (default results/compare_<scene>)")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--list", action="store_true", help="list recipes and exit")
    args = ap.parse_args()

    if args.list:
        print(f"{'name':<18} | description")
        print("-" * 80)
        for k, v in REGISTRY.items():
            print(f"{k:<18} | {v.desc}")
        return

    names = list(REGISTRY.keys()) if args.methods == "all" else [m.strip() for m in args.methods.split(",")]
    bad = [m for m in names if m not in REGISTRY]
    if bad:
        raise SystemExit(f"unknown recipes: {bad}\nrun --list to see all.")

    sp, tp = SCENE_PROMPTS.get(args.scene, (None, None))
    sp = args.source_prompt or sp
    tp = args.target_prompt or tp
    if not sp or not tp:
        raise SystemExit(f"scene '{args.scene}' has no default prompts; pass --source-prompt/--target-prompt.")
    frames = [int(x) for x in args.frames.split(",")]
    out = args.out or f"results/compare_{args.scene}"
    os.makedirs(out, exist_ok=True)

    cmp = Comparator(args.scene, frames, sp, tp)
    print(f"\nscene={args.scene} frames={frames}\n  src='{sp}'\n  tgt='{tp}'")
    print(f"GT floor Ph-Loss = {cmp.floor:.4f}\n")
    print(f"{'method':<18} | {'Ph':<7} | {'CLIP':<7} | {'ModeCons':<8}")
    print("-" * 52)

    log, rows = {}, [("source", cmp.images)]
    for name in names:
        imgs, met = cmp.run(REGISTRY[name])
        log[name] = {**met, "recipe": asdict(REGISTRY[name])}
        sub = os.path.join(out, name); os.makedirs(sub, exist_ok=True)
        for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frames[i]:05d}.png"))
        rows.append((f"{name} {met['ph_loss']:.3f}/{met['clip_dir']:.3f}/{met['mode_cons']:.3f}", imgs))
        print(f"{name:<18} | {met['ph_loss']:<7.4f} | {met['clip_dir']:<7.4f} | {met['mode_cons']:<8.4f}")

    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"scene": args.scene, "frames": frames, "floor": cmp.floor,
                   "source_prompt": sp, "target_prompt": tp, "log": log}, f, indent=2)
    print(f"\nSaved metrics -> {out}/summary.json")
    if not args.no_figure:
        fig = grid(cmp.images, rows, frames, os.path.join(out, "compare.png"))
        print(f"Saved figure  -> {fig}")


if __name__ == "__main__":
    main()
