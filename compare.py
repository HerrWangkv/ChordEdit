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
    "face": ("a photography of a man", "a photography of Albert Einstein"),
    "fangzhou-small": ("a photography of a man", "a photography of a clown"),
    "person-small": ("a photography of a man", "a photography of Superman"),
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
    solver: str = "jacobi"           # "jacobi" (directed) | "cg" (symmetric, exact, faster at big gamma)
    weights: str = "conf"            # cross-view weight S: "conf" (heuristic VGGT-conf gate) |
                                     #   "wls" (principled inverse-variance + bias gate, sec 6) |
                                     #   "fb" (raw FB visibility mask, no trust) ; "fb" overrides trust


# ----------------------------------------------------------------------------- registry
REGISTRY: dict[str, Recipe] = {
    # --- references ---
    "baseline":   Recipe("indep noise, no coupling (ChordEdit single-view baseline)", noise="indep"),
    "crn":        Recipe("shared noise only (CRN); best fidelity reference", noise="shared"),
    # --- TGC trust-gated consensus (geometry lock) ---
    "tgc_t1":     Recipe("CRN + trust-gate uniform gamma=1 (balanced TGC)", gamma=1.0),
    "tgc_t2":     Recipe("CRN + trust-gate uniform gamma=2", gamma=2.0),
    "tgc_p1":     Recipe("CRN + hard projection P_C (gamma=50); guarantee-on-support [CG@30]",
                         gamma=50.0, jacobi_iters=30, solver="cg"),
    "uni_g1":     Recipe("CRN + UNgated uniform gamma=1 (FB mask only; ablation vs tgc_t1)",
                         gamma=1.0, trust=False),
    # --- cross-view attention (mode lock) ---
    "xview":      Recipe("CRN + cross-view attention midres (mode-lock only)", xview=True),
    "xview_all":  Recipe("CRN + cross-view attention all layers", xview=True, xview_maxtok=10**9),
    # --- COMBO: mode-lock x geometry-lock ---
    "combo_xview_t1": Recipe("xview + trust-gate gamma=1 (balanced combo)", xview=True, gamma=1.0),
    "combo_xview_t2": Recipe("xview + trust-gate gamma=2", xview=True, gamma=2.0),
    "combo_xview_p1": Recipe("xview + projection P_C gamma=50 (locked corner; soft) [CG@30]",
                             xview=True, gamma=50.0, jacobi_iters=30, solver="cg"),
    # --- fidelity recovery on the locked corner (all projection => CG@30) ---
    "locked_eta03": Recipe("locked corner + detail-residual eta=0.3 (best fully-locked)",
                           xview=True, gamma=50.0, jacobi_iters=30, eta=0.3, solver="cg"),
    "locked_eta06": Recipe("locked corner + detail-residual eta=0.6 (real fur, lock breaks)",
                           xview=True, gamma=50.0, jacobi_iters=30, eta=0.6, solver="cg"),
    "locked_projeta": Recipe("locked corner + PROJECTED detail eta=1.0 (consistent, stays soft)",
                             xview=True, gamma=50.0, jacobi_iters=30, eta=1.0, proj_detail=True, solver="cg"),
    "prox05":     Recipe("locked corner + stronger proximal refinement t_end=0.50",
                         xview=True, gamma=50.0, jacobi_iters=30, t_end=0.50, solver="cg"),
    "prox06":     Recipe("locked corner + proximal refinement t_end=0.60 (best ModeCons)",
                         xview=True, gamma=50.0, jacobi_iters=30, t_end=0.60, solver="cg"),
    # --- WLS / BLUE weights (wls_derivation.md sec 6): inverse-variance + reprojection bias gate,
    #     replacing the heuristic VGGT-conf trust gate. S = v * gate / sigma^2 (training-free). ---
    "wls_t1":     Recipe("CRN + WLS inverse-variance+bias-gate weights, gamma=1 (vs tgc_t1)",
                         gamma=1.0, weights="wls"),
    "wls_p1":     Recipe("CRN + WLS weights, projection gamma=50 [CG@30] (the BLUE estimate)",
                         gamma=50.0, jacobi_iters=30, solver="cg", weights="wls"),
    "combo_xview_wls": Recipe("xview + WLS weights gamma=1 (mode-lock x principled geometry-lock)",
                              xview=True, gamma=1.0, weights="wls"),
    "wls_blue":   Recipe("recommended: xview + WLS weights + projection gamma=50 symmetric-CG (BLUE)",
                         xview=True, gamma=50.0, jacobi_iters=30, solver="cg", weights="wls"),
    # --- directed-Jacobi references for the solver ablation (projection now defaults to CG) ---
    "tgc_p1_jac":  Recipe("tgc_p1 (NO xview) directed-Jacobi — solver ablation vs tgc_p1",
                          gamma=50.0, jacobi_iters=30, solver="jacobi"),
    "prox06_jac":  Recipe("prox06 directed-Jacobi — solver ablation vs prox06",
                          xview=True, gamma=50.0, jacobi_iters=30, t_end=0.60, solver="jacobi"),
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
        # capture the frozen cross-view affinity A (attention_laplacian_derivation sec 2/5): explicit
        # softmax(QK^T) over the pooled keys, head-averaged, at low-res layers (T <= cap_tokens).
        if is_self and self.state.get("capture"):
            self.state.setdefault("seen_T", {})
            cnt = self.state["seen_T"].get(T, (0, 0, 0))[0]
            self.state["seen_T"][T] = (cnt + 1, int(share), B)
        if (share and self.state.get("capture")
                and T <= self.state.get("cap_tokens", 0)):
            scale = head_dim ** -0.5
            G = B // self.n_views
            aw = torch.softmax((query.float() @ key.float().transpose(-1, -2)) * scale, dim=-1)
            # (B,heads,T,nv*T) -> (G,nv,heads,T,nv,T); avg heads, avg over G cond-groups -> (nv,T,nv,T)
            aw = aw.view(G, self.n_views, attn.heads, T, self.n_views, T).mean(2).mean(0)
            self.state["affinity"].setdefault(T, []).append(aw.detach())   # [m, p, n, q]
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
        self.dataset_dir = f"data/in2n/{scene}/images"
        ext = "jpg" if os.path.exists(os.path.join(self.dataset_dir, f"frame_{frames[0]:05d}.jpg")) else "png"
        self.frame_names = [f"frame_{i:05d}.{ext}" for i in frames]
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
        self.xstate = {"enable": False, "max_tokens": 10 ** 9,
                       "capture": False, "cap_tokens": 0, "affinity": {}}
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
        self._build_wls_weights()

    # ---- principled WLS weights (wls_derivation.md sec 6) -------------------------------------
    # The heuristic gate above is S = v * conf^kappa with conf = VGGT depth confidence. Sec 6 says
    # that is wrong: conf measures DIFFICULTY, not bias. The BLUE-valid weight is S = v * gate / s2,
    # with s2 (zero-mean observation noise) estimated training-free from the FB cycle-consistency
    # residual + the warp-Jacobian stretching, and `gate` (the geometric-BIAS detector) from the
    # cross-view REPROJECTION residual on the source latents -- large reprojection residual means
    # W_{m<-n} x^(n) does not align x^(m), i.e. the correspondence injects bias, so S -> 0 there.
    def _build_wls_weights(self, lam_cyc=1.0, lam_jac=1.0, bias_tau=2.0):
        dt = self.latents.dtype
        self.S_wls = {}
        self.Dt_wls = torch.zeros((self.Mv, 1, 64, 64), device=self.device, dtype=dt)
        self._wls_v, self._wls_inv = {}, {}          # cached visibility & inverse-variance (for IRLS)

        def med_pos(r, v):
            sel = r[v > 0.5]
            return (sel.median() if sel.numel() else r.median()).clamp(min=1e-8)

        def grad_sq(f):  # squared spatial gradient magnitude of a (1,2,64,64) flow field
            gx = F.pad(f[:, :, :, 1:] - f[:, :, :, :-1], (0, 1, 0, 0))
            gy = F.pad(f[:, :, 1:, :] - f[:, :, :-1, :], (0, 0, 0, 1))
            return (gx ** 2 + gy ** 2).sum(1, keepdim=True)

        for m in range(self.Mv):
            for n in range(self.Mv):
                if m == n:
                    continue
                f_mn = self.flows[(m, n)].float()      # warps view n into view m (W_{m<-n})
                f_nm = self.flows[(n, m)].float()
                v = self.masks[(m, n)].float()         # forward-backward visibility

                # (1) FB cycle-consistency residual: round-trip displacement at latent res.
                rt = f_mn + self.pipe._warp_tensor(f_nm, f_mn)
                r_cyc = (rt ** 2).sum(1, keepdim=True)
                # (2) warp-Jacobian stretching: bilinear resampling variance grows with |grad flow|.
                r_jac = grad_sq(f_mn)
                # observation noise variance (clean/unstretched pixel -> s2 ~= 1)
                s2 = 1.0 + lam_cyc * (r_cyc / med_pos(r_cyc, v)) + lam_jac * (r_jac / med_pos(r_jac, v))
                inv = 1.0 / s2

                # (3) reprojection residual on the SOURCE latents -> geometric-bias gate.
                xn_w = self.pipe._warp_tensor(self.latents[n:n+1].float(), f_mn)
                r_rep = ((self.latents[m:m+1].float() - xn_w) ** 2).sum(1, keepdim=True)
                z = r_rep / med_pos(r_rep, v)
                gate = torch.exp(-0.5 * (z / bias_tau) ** 2)   # ~1 at typical residual, ->0 when biased

                s = (v * gate * inv).to(dt)
                self.S_wls[(m, n)] = s
                self.Dt_wls[m] += s[0]
                self._wls_v[(m, n)] = v                 # cache for IRLS gate rebuild
                self._wls_inv[(m, n)] = inv

    # ---- IRLS: rebuild the bias gate from the EDITED field's cross-view residual --------------
    # wls_blue's gate uses the SOURCE-latent reprojection residual -> blind to EDIT-induced bias.
    # Here the gate is a redescending robust weight on the residual of the CURRENT field (Welsch
    # M-estimator), recomputed each iteration: couple where views already agree, back off where the
    # edit persistently diverges (= biased correspondence) instead of smearing it. (wls_derivation §10.)
    def _wls_weights_from_field(self, field, bias_tau=2.0):
        """S_{m<-n} = v * gate(||field^m - W field^n||) * inv_var, gate redescending (Welsch)."""
        dt = self.latents.dtype
        S = {}; D = torch.zeros((self.Mv, 1, 64, 64), device=self.device, dtype=dt)
        for m in range(self.Mv):
            for n in range(self.Mv):
                if m == n: continue
                v, inv = self._wls_v[(m, n)], self._wls_inv[(m, n)]
                fn_w = self.pipe._warp_tensor(field[n:n+1].float(), self.flows[(m, n)])
                r = ((field[m:m+1].float() - fn_w) ** 2).sum(1, keepdim=True)   # edited cross-view residual
                sel = r[v > 0.5]
                med = (sel.median() if sel.numel() else r.median()).clamp(min=1e-8)
                gate = torch.exp(-0.5 * (r / med / bias_tau) ** 2)
                s = (v * gate * inv).to(dt)
                S[(m, n)] = s; D[m] += s[0]
        return S, D

    def run_irls(self, gamma=50.0, iters_cg=30, n_irls=3, bias_tau=2.0, xview=True):
        """wls_blue with the bias gate driven by the edited field's residual, iterated (IRLS).
        returns (c, u_source_gate [= wls_blue], u_irls)."""
        c = self._field(self._noise("shared"), xview, 1024 if xview else 0)
        u_src = self._cg(c, gamma, self.S_wls, iters_cg)            # iter 0 = source-gate (wls_blue)
        u = u_src
        for _ in range(max(n_irls, 1)):
            S, _D = self._wls_weights_from_field(u, bias_tau)        # gate from current edit
            u = self._cg(c, gamma, S, iters_cg)
        return c, u_src, u

    def estimate_gamma_star(self):
        """Derive the coupling strength gamma from a COMMON VARIANCE SCALE (wls_derivation.md sec 9),
        instead of hand-tuning it. The data term (precision a) and the cross-view term (precision S)
        are both inverse-variances of observations of the same u-field; once measured in the same
        u-space units, gamma falls out:
            sigma_c^2   = measurement noise of the single-step Chord field c, from TWO noise seeds
                          (c is a noisy observation of u; two CRN seeds give an unbiased noise probe).
            sigma_dis^2 = cross-view disagreement var on visible support, ||c^(m)-W_{m<-n}c^(n)||^2.
                          Since c^(m) and c^(n) each carry sigma_c^2, the neighbor OBSERVATION noise
                          is sigma_warp^2 = sigma_dis^2 - sigma_c^2 (subtract the target's self-noise).
            gamma*      = sigma_c^2 / sigma_warp^2  (inverse-variance balance).
        If the cross-view disagreement is PURE independent estimation noise (sigma_dis^2 = 2 sigma_c^2),
        gamma* = 1 -- exactly the hand-tuned balanced working point (tgc_t1). Warp noise/bias inflates
        sigma_dis^2 -> gamma* < 1 (trust the warped neighbor less). This is the 'effective duration'
        calibration ChordEdit deferred (Remark iii): harmless single-view, load-bearing multi-view."""
        with torch.no_grad():
            def crn(seed):
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                n = torch.randn((1, 4, 64, 64), device=self.device, dtype=self.latents.dtype)
                return n.repeat(self.Mv, 1, 1, 1)
            ca = self._field(crn(42), False, 0)
            cb = self._field(crn(1234), False, 0)
            sigma_c2 = 0.5 * float(((ca - cb).float() ** 2).mean())   # per-element measurement var
            c = ca
            num = den = 0.0
            for m in range(self.Mv):
                for n in range(self.Mv):
                    if m == n: continue
                    v = self.masks[(m, n)].float()                    # visibility (1,1,64,64)
                    r = ((c[m:m+1].float() - self.pipe._warp_tensor(c[n:n+1], self.flows[(m, n)]).float()) ** 2
                         ).mean(1, keepdim=True)                      # per-element, over channels
                    num += float((v * r).sum()); den += float(v.sum())
        sigma_dis2 = num / (den + 1e-9)
        sigma_warp2 = max(sigma_dis2 - sigma_c2, 1e-9)
        gamma_star = sigma_c2 / sigma_warp2
        return {"sigma_c2": sigma_c2, "sigma_dis2": sigma_dis2,
                "sigma_warp2": sigma_warp2, "gamma_star": gamma_star}

    # ---- attention-Laplacian path (attention_laplacian_derivation.md) -----------------------
    # Replace the BIASED warp-Laplacian (wls_derivation sec 6) with the attention-affinity graph
    # Laplacian: A matches in the TARGET/edited domain (grizzly<->grizzly), not source geometry,
    # so it is the unbiased coupling for shape-changing foreground. Same convex WLS, same CG.
    def _capture_affinity(self, noise, cap_tokens=256):
        """one xview forward at the noised latent -> (frozen) cross-view affinity A + the one-shot
        xview field c_attn (= first Jacobi iterate of the solve, sec 7)."""
        self.xstate["enable"] = True; self.xstate["max_tokens"] = cap_tokens
        self.xstate["capture"] = True; self.xstate["affinity"] = {}
        self.xstate["cap_tokens"] = cap_tokens; self.xstate["seen_T"] = {}
        with torch.no_grad():
            c_attn = self.pipe._u_estimate(self.latents, self.src_embed, self.tgt_embed, [noise],
                                           float(self.params["t_start"]), self.params["t_delta"],
                                           use_coupling=False)
        self.xstate["capture"] = False
        buckets = self.xstate["affinity"]
        if not buckets:
            seen = self.xstate.get("seen_T", {})
            raise RuntimeError(f"no affinity captured. self-attn T seen (T:(count,share,B)): "
                               f"{dict(sorted(seen.items()))} ; cap_tokens={cap_tokens}")
        T = max(buckets)                                  # finest captured resolution
        A4 = torch.stack(buckets[T], 0).mean(0).float()   # (Mv,T,Mv,T), averaged over layers/steps
        self.A_T, self.A_r = T, int(round(T ** 0.5))
        self.A_sym = {}                                   # symmetric cross-view blocks (T,T)
        for m in range(self.Mv):
            for n in range(self.Mv):
                if m == n: continue
                self.A_sym[(m, n)] = 0.5 * (A4[m, :, n, :] + A4[n, :, m, :].t())
        return c_attn

    def _down(self, u):
        k = 64 // self.A_r
        return F.avg_pool2d(u.float(), k, stride=k)

    def _downT(self, v):
        """adjoint of _down (avg-pool) via autograd vjp -> keeps H = I + lam*Down^T L Down SPD."""
        x = torch.zeros((self.Mv, 4, 64, 64), device=self.device, dtype=torch.float32, requires_grad=True)
        with torch.enable_grad():
            y = self._down(x)
            (g,) = torch.autograd.grad(y, x, grad_outputs=v.float())
        return g.detach()

    def _Lattn_lr(self, vlr):
        """attention-graph Laplacian at low res: (L v)^m = deg_m . v^m - sum_{n!=m} A_sym_{m,n} v^n."""
        Mv, T = self.Mv, self.A_T
        v = vlr.reshape(Mv, 4, T).permute(0, 2, 1)        # (Mv, T, 4)
        out = torch.empty_like(v)
        for m in range(Mv):
            agg = torch.zeros((T, 4), device=v.device, dtype=v.dtype)
            deg = torch.zeros((T, 1), device=v.device, dtype=v.dtype)
            for n in range(Mv):
                if m == n: continue
                A = self.A_sym[(m, n)]
                agg = agg + A @ v[n]
                deg = deg + A.sum(1, keepdim=True)
            out[m] = deg * v[m] - agg
        return out.permute(0, 2, 1).reshape(Mv, 4, self.A_r, self.A_r)

    def _Lattn(self, u):
        return self._downT(self._Lattn_lr(self._down(u)))

    def _cg_attn(self, c, lam, iters=30, tol=1e-5):
        """solve (I + lam*L_attn) u = c by CG (SPD). data precision a normalized to 1."""
        H = lambda v: v + lam * self._Lattn(v)
        u = c.clone().float(); r = c.float() - H(u); p = r.clone()
        rs = float((r * r).sum()); cn = float((c.float() ** 2).sum()) ** 0.5 + 1e-12
        for _ in range(iters):
            Hp = H(p); alpha = rs / (float((p * Hp).sum()) + 1e-20)
            u = u + alpha * p; r = r - alpha * Hp
            rs_new = float((r * r).sum())
            if rs_new ** 0.5 / cn < tol: break
            p = r + (rs_new / (rs + 1e-20)) * p; rs = rs_new
        return u.to(c.dtype)

    def run_attn(self, lam=10.0, iters=30, cap_tokens=256):
        """data term = independent self-attn estimate c_self; coupling = solved attention-Laplacian.
        returns (c_self [baseline], c_attn [one-shot xview], u [solved L_attn])."""
        noise = self._noise("shared")
        c_self = self._field(noise, False, 0)
        c_attn = self._capture_affinity(noise, cap_tokens)
        u = self._cg_attn(c_self, lam, iters)
        return c_self, c_attn, u

    def _weights(self, r: Recipe):
        """select the cross-view weight maps (S, D) for a recipe."""
        if r.weights == "wls":
            return self.S_wls, self.Dt_wls
        if r.weights == "fb" or not r.trust:
            return self.masks, self.D
        return self.S, self.Dt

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

    # ---- symmetric solver path (matrix-free CG on H = I + gamma*L_sym) --------------------
    # Directed Jacobi (above) solves (I+gamma*L_dir)u=c; L_dir is not symmetric (W_{m<-n} has no
    # transpose). The variational objective's Hessian is H = I + gamma*L_sym (SPD, Prop 1), where
    # L_sym adds the adjoint warp W^T. We get W^T for free as the vjp (autograd) of the linear warp.
    def _warpT(self, r, flow):
        """adjoint of the (linear) warp: W^T r, via autograd vjp. r: (1,4,64,64)."""
        x = torch.zeros_like(r, requires_grad=True)
        with torch.enable_grad():
            y = self.pipe._warp_tensor(x, flow)
            (g,) = torch.autograd.grad(y, x, grad_outputs=r)
        return g.detach()

    def _Lsym(self, u, Smap):
        """L_sym u = grad of 1/2 * sum_{m!=n} || sqrt(S_{m,n})(u_m - W_{m<-n} u_n) ||^2 . SPD."""
        out = torch.zeros_like(u)
        for m in range(self.Mv):
            for n in range(self.Mv):
                if m == n: continue
                r = Smap[(m, n)].to(u.dtype) * (u[m:m+1] - self.pipe._warp_tensor(u[n:n+1], self.flows[(m, n)]))
                out[m:m+1] = out[m:m+1] + r                                   # d/du_m
                out[n:n+1] = out[n:n+1] - self._warpT(r, self.flows[(m, n)])  # d/du_n (adjoint)
        return out

    def _cg(self, c, gamma, Smap, iters, tol=1e-5, track=False):
        """solve (I + gamma*L_sym) u = c by conjugate gradient (SPD). returns (u, resids)."""
        H = lambda v: v + gamma * self._Lsym(v, Smap)
        u = c.clone()
        r = c - H(u)
        p = r.clone()
        rs = float((r * r).sum())
        c_norm = float((c * c).sum()) ** 0.5 + 1e-12
        resids = [float(r.abs().max())]
        for _ in range(iters):
            Hp = H(p)
            alpha = rs / (float((p * Hp).sum()) + 1e-20)
            u = u + alpha * p
            r = r - alpha * Hp
            rs_new = float((r * r).sum())
            if track:
                resids.append(float(r.abs().max()))
            if rs_new ** 0.5 / c_norm < tol:
                break
            p = r + (rs_new / (rs + 1e-20)) * p
            rs = rs_new
        return (u, resids) if track else u

    def _pcg(self, c, gamma, Smap, Dmap, iters, tol=1e-5, track=False):
        """preconditioned CG: M^-1 = 1/(1+gamma*D) (Jacobi preconditioner, kills the diagonal
        ill-conditioning that dominates at large gamma)."""
        H = lambda v: v + gamma * self._Lsym(v, Smap)
        Minv = lambda v: v / (1.0 + gamma * Dmap)
        u = c.clone()
        r = c - H(u)
        z = Minv(r); p = z.clone()
        rz = float((r * z).sum())
        c_norm = float((c * c).sum()) ** 0.5 + 1e-12
        resids = [float(r.abs().max())]
        for _ in range(iters):
            Hp = H(p)
            alpha = rz / (float((p * Hp).sum()) + 1e-20)
            u = u + alpha * p
            r = r - alpha * Hp
            if track:
                resids.append(float(r.abs().max()))
            if float((r * r).sum()) ** 0.5 / c_norm < tol:
                break
            z = Minv(r); rz_new = float((r * z).sum())
            p = z + (rz_new / (rz + 1e-20)) * p
            rz = rz_new
        return (u, resids) if track else u

    def _jacobi_resid(self, c, gamma, iters, Smap, Dmap):
        """directed Jacobi, also returning the directed residual ||c - K_dir u||_inf per iter."""
        u = c.clone(); resids = []
        for _ in range(iters):
            u_new = torch.empty_like(u); Ku = torch.empty_like(u)
            for m in range(self.Mv):
                acc = torch.zeros_like(u[m:m+1])
                for n in range(self.Mv):
                    if m == n: continue
                    acc = acc + Smap[(m, n)].to(u.dtype) * self.pipe._warp_tensor(u[n:n+1], self.flows[(m, n)])
                Ku[m:m+1] = (1.0 + gamma * Dmap[m:m+1]) * u[m:m+1] - gamma * acc   # K_dir u
                u_new[m:m+1] = (c[m:m+1] + gamma * acc) / (1.0 + gamma * Dmap[m:m+1])
            resids.append(float((c - Ku).abs().max()))
            u = u_new
        return u, resids

    def _time_solve(self, fn):
        torch.cuda.synchronize(); import time as _t; t0 = _t.perf_counter()
        u = fn(); torch.cuda.synchronize(); return u, (_t.perf_counter() - t0)

    def solver_sweep(self, gamma=50.0):
        """wall-clock + quality vs iteration budget at the projection working point (no xview)."""
        c = self._field(self._noise("shared"), False, 0)
        N = self._noise("shared")
        rows = []
        for it in (15, 30, 60, 120, 240):
            uj, tj = self._time_solve(lambda: self._jacobi(c, gamma, it, self.S, self.Dt))
            mj = self._eval(self._decode(uj, N, False, 0, T_END, 1))
            rows.append(("Jacobi", it, tj, mj))
        for it in (8, 15, 30, 60):
            uc, tc = self._time_solve(lambda: self._cg(c, gamma, self.S, it))
            mc = self._eval(self._decode(uc, N, False, 0, T_END, 1))
            rows.append(("CG", it, tc, mc))
        for it in (5, 8, 15, 30):
            up, tp = self._time_solve(lambda: self._pcg(c, gamma, self.S, self.Dt, it))
            mp = self._eval(self._decode(up, N, False, 0, T_END, 1))
            rows.append(("PCG", it, tp, mp))
        return rows

    def solver_benchmark(self, gammas=(1.0, 50.0), max_iters=40):
        """compare directed-Jacobi vs symmetric-CG: residual decay + that final fields agree."""
        c = self._field(self._noise("shared"), False, 0)   # CRN field, no xview (isolate solver)
        out = {}
        for g in gammas:
            uj, rj = self._jacobi_resid(c, g, max_iters, self.S, self.Dt)
            uc, rc = self._cg(c, g, self.S, max_iters, track=True)
            # end-to-end metrics for each solution (decode with same noise, no xview, no prox change)
            N = self._noise("shared")
            mj = self._eval(self._decode(uj, N, False, 0, T_END, 1))
            mc = self._eval(self._decode(uc, N, False, 0, T_END, 1))
            out[g] = {"jacobi_resid": rj, "cg_resid": rc, "jacobi_metrics": mj, "cg_metrics": mc,
                      "field_l2_diff": float((uj - uc).norm() / (uj.norm() + 1e-9))}
        return out

    def _eval(self, imgs):
        ph = M.ph_loss(imgs, self.vggt, self.transforms_path, self.frame_names, self.device)["ph_loss"]
        cd, _ = self.clip.score(self.images, imgs, self.source_prompt, self.target_prompt)
        return {"ph": ph, "clip": cd, "mode_cons": self._mode_cons(imgs)}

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

    def _solve(self, c, gamma, iters, Smap, Dmap, solver):
        if gamma <= 0:
            return c.clone()
        if solver == "cg":
            return self._cg(c, gamma, Smap, iters)
        return self._jacobi(c, gamma, iters, Smap, Dmap)

    def run(self, r: Recipe):
        Smap, Dmap = self._weights(r)
        c = self._field(self._noise(r.noise), r.xview, r.xview_maxtok)
        u = self._solve(c, r.gamma, r.jacobi_iters, Smap, Dmap, r.solver)
        if r.eta > 0:
            hp = highpass(c)
            if r.proj_detail and r.gamma > 0:
                hp = self._solve(hp, r.gamma, r.jacobi_iters, Smap, Dmap, r.solver)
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


def _plot_convergence(bench, out_path, W=900, H=360, pad=50):
    """log-residual vs iteration, one panel per gamma. Jacobi=red, CG=blue."""
    import math
    gammas = list(bench.keys()); nG = len(gammas)
    pw = (W - pad * (nG + 1)) // nG
    canvas = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(canvas)
    for gi, g in enumerate(gammas):
        x0 = pad + gi * (pw + pad); y0 = pad; y1 = H - pad
        series = {"Jacobi": (bench[g]["jacobi_resid"], (210, 40, 40)),
                  "CG": (bench[g]["cg_resid"], (40, 80, 210))}
        allv = [v for s, _ in series.values() for v in s if v > 0]
        lo, hi = math.log10(min(allv)), math.log10(max(allv))
        maxit = max(len(s) for s, _ in series.values()) - 1 or 1
        dr.rectangle([x0, y0, x0 + pw, y1], outline=(0, 0, 0))
        dr.text((x0 + 4, y0 - 16), f"gamma={g}  (log10 residual vs iter)", fill=(0, 0, 0))
        for name, (s, col) in series.items():
            pts = []
            for i, v in enumerate(s):
                if v <= 0: v = min(allv)
                px = x0 + pw * i / maxit
                py = y1 - (y1 - y0) * (math.log10(v) - lo) / (hi - lo + 1e-9)
                pts.append((px, py))
            if len(pts) > 1:
                dr.line(pts, fill=col, width=2)
        dr.text((x0 + pw - 70, y0 + 4), "Jacobi", fill=(210, 40, 40))
        dr.text((x0 + pw - 70, y0 + 18), "CG", fill=(40, 80, 210))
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
    ap.add_argument("--solver-bench", action="store_true",
                    help="benchmark directed-Jacobi vs symmetric-CG (residual decay + agreement)")
    ap.add_argument("--gamma-star", action="store_true",
                    help="derive coupling strength gamma from a common variance scale (sec 9); no tuning")
    ap.add_argument("--attn-lap", action="store_true",
                    help="attention-Laplacian coupling: baseline vs one-shot xview vs solved L_attn")
    ap.add_argument("--lam", type=float, default=10.0, help="attention-Laplacian strength")
    ap.add_argument("--irls", action="store_true",
                    help="wls_blue with edited-residual bias gate, iterated (IRLS)")
    ap.add_argument("--irls-iters", type=int, default=3, help="IRLS reweighting iterations")
    ap.add_argument("--irls-tau", type=float, default=2.0, help="IRLS bias-gate temperature")
    ap.add_argument("--lams", default=None, help="comma list of L_attn strengths (overrides --lam)")
    ap.add_argument("--cap-tokens", default="256",
                    help="comma list of affinity token caps (256=16x16, 1024=32x32)")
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

    if args.solver_bench:
        bench = cmp.solver_benchmark(gammas=(1.0, 50.0), max_iters=40)
        for g, b in bench.items():
            print(f"===== gamma={g} : directed-Jacobi vs symmetric-CG =====")
            print(f"  field agreement ||u_jac-u_cg||/||u_jac|| = {b['field_l2_diff']:.2e}")
            print(f"  Jacobi metrics  Ph/CLIP/MC = {b['jacobi_metrics']['ph']:.4f}/"
                  f"{b['jacobi_metrics']['clip']:.4f}/{b['jacobi_metrics']['mode_cons']:.4f}")
            print(f"  CG     metrics  Ph/CLIP/MC = {b['cg_metrics']['ph']:.4f}/"
                  f"{b['cg_metrics']['clip']:.4f}/{b['cg_metrics']['mode_cons']:.4f}")
            def _iters_to(resids, tol_frac=1e-2):
                r0 = resids[0]
                for i, r in enumerate(resids):
                    if r <= tol_frac * r0: return i
                return None
            print(f"  iters to 1% residual : Jacobi={_iters_to(b['jacobi_resid'])}  CG={_iters_to(b['cg_resid'])}")
            print(f"  Jacobi resid head: " + " ".join(f"{x:.2e}" for x in b['jacobi_resid'][:8]))
            print(f"  CG     resid head: " + " ".join(f"{x:.2e}" for x in b['cg_resid'][:8]))
        out_b = args.out or f"results/solver_bench_{args.scene}"
        os.makedirs(out_b, exist_ok=True)
        with open(os.path.join(out_b, "bench.json"), "w") as f:
            json.dump({g: {k: v for k, v in b.items()} for g, b in bench.items()}, f, indent=2)
        _plot_convergence(bench, os.path.join(out_b, "convergence.png"))
        print(f"\nSaved -> {out_b}/convergence.png")
        print("\n===== wall-clock + quality vs iteration budget (gamma=50, no xview) =====")
        print(f"{'solver':<8} {'iters':<6} {'time(ms)':<9} {'Ph':<7} {'CLIP':<7} {'ModeCons':<8}")
        for name, it, t, m in cmp.solver_sweep(50.0):
            print(f"{name:<8} {it:<6} {t*1000:<9.1f} {m['ph']:<7.4f} {m['clip']:<7.4f} {m['mode_cons']:<8.4f}")
        return
    if args.irls:
        c, u_src, u_irls = cmp.run_irls(gamma=50.0, iters_cg=30,
                                        n_irls=args.irls_iters, bias_tau=args.irls_tau)
        out_i = args.out or f"results/irls_{args.scene}"
        os.makedirs(out_i, exist_ok=True)
        N = cmp._noise("shared"); rows = [("source", cmp.images)]; res = {}
        print(f"GT floor Ph-Loss = {cmp.floor:.4f}")
        print(f"{'field':<28} | {'Ph':<7} | {'CLIP':<7} | {'ModeCons':<8}")
        print("-" * 60)
        for name, field in [("baseline_chord", c), ("wls_blue_srcgate", u_src),
                            (f"irls_x{args.irls_iters}_tau{args.irls_tau:g}", u_irls)]:
            imgs = cmp._decode(field, N, True, 1024, T_END, 1)   # decode with xview (wls_blue uses it)
            m = cmp._eval(imgs); res[name] = m
            sub = os.path.join(out_i, name); os.makedirs(sub, exist_ok=True)
            for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frames[i]:05d}.png"))
            rows.append((f"{name} {m['ph']:.3f}/{m['clip']:.3f}/{m['mode_cons']:.3f}", imgs))
            print(f"{name:<28} | {m['ph']:<7.4f} | {m['clip']:<7.4f} | {m['mode_cons']:<8.4f}")
        with open(os.path.join(out_i, "summary.json"), "w") as f:
            json.dump({"scene": args.scene, "irls_iters": args.irls_iters,
                       "irls_tau": args.irls_tau, "floor": cmp.floor, "results": res}, f, indent=2)
        grid(cmp.images, rows, frames, os.path.join(out_i, "compare.png"))
        print(f"\nSaved -> {out_i}/")
        return
    if args.attn_lap:
        caps = [int(x) for x in args.cap_tokens.split(",")]
        lams = [float(x) for x in (args.lams.split(",") if args.lams else [str(args.lam)])]
        out_a = args.out or f"results/attn_lap_{args.scene}"
        os.makedirs(out_a, exist_ok=True)
        N = cmp._noise("shared"); noise = cmp._noise("shared")
        rows = [("source", cmp.images)]; res = {}
        print(f"GT floor Ph-Loss = {cmp.floor:.4f}")
        print(f"{'field':<26} | {'Ph':<7} | {'CLIP':<7} | {'ModeCons':<8}")
        print("-" * 60)

        def _save_eval(name, field):
            imgs = cmp._decode(field, N, False, 0, T_END, 1)
            m = cmp._eval(imgs); res[name] = m
            sub = os.path.join(out_a, name); os.makedirs(sub, exist_ok=True)
            for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frames[i]:05d}.png"))
            rows.append((f"{name} {m['ph']:.3f}/{m['clip']:.3f}/{m['mode_cons']:.3f}", imgs))
            print(f"{name:<26} | {m['ph']:<7.4f} | {m['clip']:<7.4f} | {m['mode_cons']:<8.4f}")

        c_self = cmp._field(noise, False, 0)
        _save_eval("baseline_self", c_self)
        for cap in caps:
            c_attn = cmp._capture_affinity(noise, cap)         # capture once per resolution
            _save_eval(f"oneshot_xview_r{cmp.A_r}", c_attn)
            for lam in lams:
                u = cmp._cg_attn(c_self, lam, 30)              # reuse captured affinity over lams
                _save_eval(f"attnLap_r{cmp.A_r}_lam{lam:g}", u)
        with open(os.path.join(out_a, "summary.json"), "w") as f:
            json.dump({"scene": args.scene, "caps": caps, "lams": lams,
                       "floor": cmp.floor, "results": res}, f, indent=2)
        grid(cmp.images, rows, frames, os.path.join(out_a, "compare.png"))
        print(f"\nSaved -> {out_a}/  (Ph floor={cmp.floor:.4f})")
        return
    if args.gamma_star:
        g = cmp.estimate_gamma_star()
        print("===== derived coupling strength (sec 9: common-variance calibration) =====")
        print(f"  sigma_c^2    (data-obs noise, two-seed)     = {g['sigma_c2']:.5e}")
        print(f"  sigma_dis^2  (cross-view disagreement)      = {g['sigma_dis2']:.5e}")
        print(f"  sigma_warp^2 (neighbor-obs noise = dis - c) = {g['sigma_warp2']:.5e}")
        print(f"  --> gamma*  = sigma_c^2 / sigma_warp^2      = {g['gamma_star']:.4f}")
        print(f"  (hand-tuned balanced reference: tgc_t1 gamma=1)")
        out_g = args.out or f"results/gamma_star_{args.scene}"
        os.makedirs(out_g, exist_ok=True)
        with open(os.path.join(out_g, "gamma_star.json"), "w") as f:
            json.dump({"scene": args.scene, "frames": frames, **g}, f, indent=2)
        print(f"\nSaved -> {out_g}/gamma_star.json")
        return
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
