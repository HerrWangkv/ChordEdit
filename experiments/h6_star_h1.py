"""(star)+H1: does cross-view-consistent NOISE let high gamma keep CLIP-dir up?

Theory (theory_derivation): coupling edit *directions* (★) trades consistency for fidelity
because the data terms c^(m) pick different target modes (independent noise). If c^(m) are made
cross-view consistent via shared noise (H1), (★) should reach low Ph-Loss WITHOUT collapsing
CLIP-dir. We test 3 noise modes x gamma-sweep.

Noise modes:
  indep  : independent per-view (= h6_star baseline)
  shared : identical noise realization broadcast to all views
  warped : N_m = renorm( warp(N_ref -> view m) )  -- geometrically aligned (theory-intended)

Decisive signals:
  (A) at gamma=0, does shared/warped already lower Ph-Loss vs indep (0.2136)? -> confirms root-cause (a)
  (B) with (★), can we hit low Ph-Loss while CLIP-dir stays near indep's 0.23? -> H1 closes the loop

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=4 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_star_h1.py
"""
import os, shutil, json
import torch
from PIL import Image
from pipeline_chord import ChordEditPipeline
import metrics_mvc as M

device = "cuda"
model_root = "weights/sd-turbo"
dataset_dir = "data/in2n/bear/images"
transforms_path = "data/in2n/bear/transforms.json"
frame_indices = [1, 2, 3, 4]
frame_names = [f"frame_{i:05d}.jpg" for i in frame_indices]
results_dir = "results/h6_star_h1"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
GAMMAS = [0.0, 1.0, 2.0]
JACOBI_ITERS = 6
REF = 0  # reference view for shared/warped noise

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
    # D_m for (★)
    D = torch.zeros((Mv, 1, 64, 64), device=device, dtype=latents.dtype)
    for m in range(Mv):
        for n in range(Mv):
            if m != n: D[m] += masks[(m, n)][0].to(latents.dtype)

def build_noise(mode):
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    if mode == "indep":
        return torch.randn_like(latents)
    n_ref = torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype)
    if mode == "shared":
        return n_ref.repeat(Mv, 1, 1, 1)
    if mode == "warped":
        N = torch.empty_like(latents)
        for m in range(Mv):
            if m == REF:
                N[m:m+1] = n_ref
            else:
                w = pipe._warp_tensor(n_ref, flows[(m, REF)])      # ref -> view m
                w = (w - w.mean()) / (w.std() + 1e-6)               # restore ~unit variance
                N[m:m+1] = w
        return N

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
log = {}
for mode in ["indep", "shared", "warped"]:
    N = build_noise(mode)
    c = field_c(N)
    for g in GAMMAS:
        u = c if g == 0.0 else jacobi(c, g, JACOBI_ITERS)
        ph, cd = apply_eval(u, N, f"{mode}_g{g}")
        log[f"{mode} | gamma={g}"] = {"ph_loss": ph, "clip_dir": cd}
        print(f"{mode:<7} gamma={g:<4} | Ph-Loss={ph:.4f} | CLIP-dir={cd:.4f}")

print("\n" + "=" * 60)
print(f"GT floor = {floor:.4f}")
print(f"{'config':<26} | {'Ph-Loss↓':<9} | {'CLIP-dir↑':<9}")
print("-" * 60)
for k, v in log.items():
    print(f"{k:<26} | {v['ph_loss']:<9.4f} | {v['clip_dir']:<9.4f}")
print("=" * 60)
with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "log": log}, f, indent=2)
print(f"Saved -> {results_dir}/summary.json")
