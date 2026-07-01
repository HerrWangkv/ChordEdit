"""Compare sd-turbo vs FLUX-schnell ChordEdit under the SAME sd-turbo default
config: n_steps=1, t_start=0.90, t_end=0.30, t_delta=0.15, step_scale=1.0.

Rows: scenes (001 beard / 007 wolf / 006 winter); Cols: source | sd-turbo | flux-schnell.
Models are loaded sequentially (sd-turbo fp32, then FLUX bf16) to bound VRAM.
"""
from __future__ import annotations
import gc, json, os
from pathlib import Path
import torch
from PIL import Image, ImageDraw

IMAGES = ["images/001/i.jpg", "images/007/i.jpg", "images/006/i.jpg"]
OUT = "results/compare_sdturbo_flux"
SDT_ROOT = "weights/sd-turbo"
# sd-turbo default config (run_sdturbo_edit.py:42-43), used verbatim for both.
CFG = {"noise_samples": 1, "n_steps": 1, "t_start": 0.90, "t_end": 0.30,
       "t_delta": 0.15, "step_scale": 1.0, "cleanup": True}
CW = CH = 512


def load_meta(p: Path):
    r = json.loads((p.parent / "meta.jsonl").read_text().splitlines()[0])
    return r["original_prompt"], r["edited_prompt"]


def lab(img, t):
    img = img.copy(); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    d.text((3, 3), t, fill=(255, 255, 0)); return img


def main():
    os.makedirs(OUT, exist_ok=True)
    scenes = [(Path(p),) + load_meta(Path(p)) for p in IMAGES]
    sources = {p.parent.name: Image.open(p).convert("RGB") for p, _, _ in scenes}

    grid = Image.new("RGB", (CW * 3, CH * len(scenes)), (30, 30, 30))
    for r, (p, _, _) in enumerate(scenes):
        grid.paste(lab(sources[p.parent.name].resize((CW, CH)), f"src {p.parent.name}"), (0, r * CH))

    # --- sd-turbo (fp32) ---
    print("Loading sd-turbo...", flush=True)
    from pipeline_chord import ChordEditPipeline
    cp = {"unet_path": f"{SDT_ROOT}/unet", "scheduler_path": f"{SDT_ROOT}/scheduler",
          "vae_path": f"{SDT_ROOT}/vae", "tokenizer_path": f"{SDT_ROOT}/tokenizer",
          "text_encoder_path": f"{SDT_ROOT}/text_encoder"}
    sdt = ChordEditPipeline.from_local_weights(
        component_paths=cp, default_edit_config=CFG, device="cuda",
        torch_dtype=torch.float32, image_size=512, use_center_crop=False,
        compute_dtype=torch.float32)
    for r, (p, src, tgt) in enumerate(scenes):
        out = sdt(image=sources[p.parent.name], source_prompt=src, target_prompt=tgt,
                  seed=42, output_type="pil").images[0]
        out.save(f"{OUT}/{p.parent.name}_sdturbo.png")
        grid.paste(lab(out.resize((CW, CH)), f"{p.parent.name} sd-turbo"), (CW, r * CH))
        print(f"done sd-turbo {p.parent.name}", flush=True)
    del sdt; gc.collect(); torch.cuda.empty_cache()

    # --- FLUX-schnell (bf16) ---
    print("Loading FLUX-schnell...", flush=True)
    from pipeline_chord_flux import ChordEditFluxPipeline
    flux = ChordEditFluxPipeline.from_pretrained(
        default_edit_config=CFG, torch_dtype=torch.bfloat16, image_size=512)
    for r, (p, src, tgt) in enumerate(scenes):
        out = flux(image=sources[p.parent.name], source_prompt=src, target_prompt=tgt,
                   seed=42, output_type="pil").images[0]
        out.save(f"{OUT}/{p.parent.name}_flux.png")
        grid.paste(lab(out.resize((CW, CH)), f"{p.parent.name} flux"), (2 * CW, r * CH))
        print(f"done flux {p.parent.name}", flush=True)

    grid.save(f"{OUT}/grid.png")
    print(f"saved {OUT}/grid.png\nCOMPARE OK", flush=True)


if __name__ == "__main__":
    main()
