"""B: VGGT-conf as GLOBAL verifier -> best-of-N inference-time selection (RL3DEdit reward, no RL).

RL3DEdit uses mean VGGT confidence (over pixels & views) as a SCALAR reward and claims (Fig 5)
avg-conf decays ~linearly with consistency degradation. First we VALIDATE that claim in our
SINGLE-STEP setting: sample N candidates (different shared-noise seeds), and for each compute
  - VGGT global conf score: mean(depth_conf) + mean(world_points_conf)   [the RL3DEdit reward proxy]
  - the TRUE Ph-Loss (consistency) and CLIP-dir (fidelity)
Then check: does conf RANK predict Ph-Loss RANK? If yes, best-of-N by conf finds consistent
candidates (training-free). We also report a fidelity-guarded selection (conf + CLIP) to avoid
the blur-reward-hack that RL3DEdit counters with its anchor-LPIPS term.

Run: docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       -e HF_HOME=/app/.hf_cache -w /app -v "$(pwd)":/app chordedit-vggt python3 h6_bestofN.py
"""
import os, shutil, json
import numpy as np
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
results_dir = "results/h6_bestofN"
shutil.rmtree(results_dir, ignore_errors=True); os.makedirs(results_dir, exist_ok=True)

source_prompt = "a photography of a stone bear statue"
target_prompt = "a photography of a grizzly bear"
T_START, T_DELTA, T_END, STEP = 0.90, 0.15, 0.30, 1.0
N_CAND = 12
SEEDS = list(range(N_CAND))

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


def vggt_conf_score(pil_list, size=518):
    t = M._to_tensor_batch(pil_list, size, device)
    with torch.no_grad():
        pred = vggt(t.unsqueeze(0).to(torch.float32))
    dconf = pred["depth_conf"][0].float().mean().item()
    wconf = pred["world_points_conf"][0].float().mean().item()
    return dconf, wconf


with torch.no_grad():
    pix = torch.cat([pipe._prepare_image_tensor(im) for im in images], dim=0)
    latents = pipe._encode_image_to_latent(pix)
    src_embed = pipe.encode_prompt([source_prompt]).repeat(Mv, 1, 1)
    tgt_embed = pipe.encode_prompt([target_prompt]).repeat(Mv, 1, 1)
    params = pipe._prepare_edit_params(cfg)
    t_end_idx = pipe._time_to_index(Mv, T_END, device=device)


def candidate(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    n_ref = torch.randn((1, 4, 64, 64), device=device, dtype=latents.dtype)
    noise = n_ref.repeat(Mv, 1, 1, 1)                      # shared noise (CRN), varies with seed
    with torch.no_grad():
        u = pipe._u_estimate(latents, src_embed, tgt_embed, [noise],
                             float(params["t_start"]), params["t_delta"], use_coupling=False)
        x = latents + params["step_scale"] * u
        x = pipe._pred_x0(x, t_end_idx, tgt_embed, noise)
        imgs = pipe._tensor_to_pil(pipe._decode_latent_to_image(x).detach().cpu())
    return imgs


def spearman(a, b):
    a = np.asarray(a); b = np.asarray(b)
    ra = a.argsort().argsort().astype(float); rb = b.argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.sqrt((ra @ ra) * (rb @ rb)) + 1e-12))


floor = M.ph_loss(images, vggt, transforms_path, frame_names, device)["ph_loss"]
print(f"\nGT floor = {floor:.4f}\n")

rows = []
for sd in SEEDS:
    imgs = candidate(sd)
    ph = M.ph_loss(imgs, vggt, transforms_path, frame_names, device)["ph_loss"]
    cd, _ = clip.score(images, imgs, source_prompt, target_prompt)
    dconf, wconf = vggt_conf_score(imgs)
    conf = dconf + wconf
    rows.append({"seed": sd, "ph": ph, "clip": cd, "dconf": dconf, "wconf": wconf, "conf": conf})
    sub = os.path.join(results_dir, f"seed{sd}"); os.makedirs(sub, exist_ok=True)
    for i, im in enumerate(imgs): im.save(os.path.join(sub, f"frame_{frame_indices[i]:05d}.png"))
    print(f"seed {sd:2d} | Ph={ph:.4f} | CLIP={cd:.4f} | dconf={dconf:.3f} wconf={wconf:.3f} conf={conf:.3f}")

ph = [r["ph"] for r in rows]; cl = [r["clip"] for r in rows]
dcf = [r["dconf"] for r in rows]; wcf = [r["wconf"] for r in rows]; cf = [r["conf"] for r in rows]

# Does higher conf predict LOWER Ph? -> spearman(conf, -ph) should be POSITIVE if verifier works
print("\n--- VGGT-conf as consistency verifier (Spearman corr) ---")
print(f"  corr(depth_conf, -Ph) = {spearman(dcf, [-x for x in ph]):+.3f}")
print(f"  corr(world_conf, -Ph) = {spearman(wcf, [-x for x in ph]):+.3f}")
print(f"  corr(conf_sum,   -Ph) = {spearman(cf,  [-x for x in ph]):+.3f}   (>0 = conf finds consistent)")
print(f"  corr(conf_sum,  CLIP) = {spearman(cf,  cl):+.3f}   (blur-hack check: >0 means conf~sharp too)")

# selection outcomes
i_oracle = int(np.argmin(ph))
i_conf = int(np.argmax(cf))
i_fid = int(np.argmax([ (cf[i]-min(cf))/(max(cf)-min(cf)+1e-9) + (cl[i]-min(cl))/(max(cl)-min(cl)+1e-9) for i in range(len(rows))]))
print("\n--- best-of-N selection (N=%d) ---" % N_CAND)
print(f"  mean over candidates : Ph={np.mean(ph):.4f}  CLIP={np.mean(cl):.4f}")
print(f"  oracle (min Ph)      : seed{rows[i_oracle]['seed']}  Ph={ph[i_oracle]:.4f}  CLIP={cl[i_oracle]:.4f}")
print(f"  pick by conf         : seed{rows[i_conf]['seed']}  Ph={ph[i_conf]:.4f}  CLIP={cl[i_conf]:.4f}")
print(f"  pick by conf+CLIP    : seed{rows[i_fid]['seed']}  Ph={ph[i_fid]:.4f}  CLIP={cl[i_fid]:.4f}")

with open(os.path.join(results_dir, "summary.json"), "w") as f:
    json.dump({"floor": floor, "rows": rows,
               "corr_conf_negPh": spearman(cf, [-x for x in ph]),
               "corr_conf_clip": spearman(cf, cl),
               "sel": {"oracle": rows[i_oracle], "by_conf": rows[i_conf], "by_conf_clip": rows[i_fid],
                       "mean_ph": float(np.mean(ph)), "mean_clip": float(np.mean(cl))}}, f, indent=2)
print(f"\nSaved -> {results_dir}/summary.json")
