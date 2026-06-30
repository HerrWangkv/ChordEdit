"""Sanity-check Ph-Loss against view spacing: compute the GT-capture floor (unedited real
frames, which are perfectly 3D-consistent) for several baseline windows. A correct Ph-Loss
should approach RL3DEdit's ~0.076 as the baseline shrinks / co-visibility (valid_frac) rises."""
import torch
from PIL import Image
from vggt.models.vggt import VGGT
import metrics_mvc as M

device = "cuda"
dataset = "data/in2n/bear/images"
transforms = "data/in2n/bear/transforms.json"

windows = {
    "consecutive [1,2,3,4]": [1, 2, 3, 4],
    "step-2 [1,3,5,7]": [1, 3, 5, 7],
    "step-5 [1,6,11,16]": [1, 6, 11, 16],
    "step-10 [1,11,21,31] (current)": [1, 11, 21, 31],
}

vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
for p in vggt.parameters():
    p.requires_grad = False

print(f"{'window':<32} | {'Ph-Loss(floor)':<14} | {'valid_frac':<10} | scale")
print("-" * 74)
for name, idx in windows.items():
    names = [f"frame_{i:05d}.jpg" for i in idx]
    imgs = [Image.open(f"{dataset}/{n}").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            for n in names]
    r = M.ph_loss(imgs, vggt, transforms, names, device)
    print(f"{name:<32} | {r['ph_loss']:<14.4f} | {r['valid_frac']:<10.2f} | {r['scale']:.3f}")
