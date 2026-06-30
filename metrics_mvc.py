"""
Multi-view consistency + edit-fidelity metrics, aligned with RL3DEdit (arXiv:2603.03143).

Two metrics are implemented:

1. Ph-Loss (photometric reprojection loss) -- multi-view CONSISTENCY.
   Definition follows RL3DEdit metric (iii): warp each view into its neighbor using
   VGGT-predicted DEPTH + ground-truth camera poses (from transforms.json), then take the
   photometric L1 error over geometrically valid (in-frustum, positive-depth) pixels.
   VGGT depth is up-to-scale, so we align its global scale to the GT pose scale via the
   camera-center pairwise distances before reprojection. Lower is better.

2. CLIP directional similarity -- edit FIDELITY (RL3DEdit metric (ii)).
   cos( CLIP_img(edited) - CLIP_img(source) ,  CLIP_txt(target) - CLIP_txt(source) ),
   averaged over views. Higher is better. Guards against the "blurry but consistent"
   reward-hacking failure mode that RL3DEdit explicitly warns about.

All geometry uses the OpenCV camera convention (cam-from-world, +Z forward, +Y down).
"""
from __future__ import annotations

import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import depth_to_world_coords_points

# nerfstudio/OpenGL camera-to-world -> OpenCV camera-to-world (flip Y, Z axes)
_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _to_tensor_batch(pil_images, size, device):
    t = torch.stack([
        torch.from_numpy(np.asarray(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        for im in pil_images
    ])
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=True)
    return t.to(device)


def load_gt_cameras(transforms_path, frame_names, hw):
    """Return GT (extrinsics world->cam (M,3,4), intrinsics (M,3,3)) in OpenCV convention,
    intrinsics rescaled to the target (H, W)."""
    d = json.load(open(transforms_path))
    by_name = {f["file_path"].split("/")[-1]: f for f in d["frames"]}
    H, W = hw
    extr, intr = [], []
    for n in frame_names:
        f = by_name[n]
        # intrinsics may be per-frame (bear/face) or global at top level (person/fangzhou)
        g = lambda k: f[k] if k in f else d[k]
        c2w = np.asarray(f["transform_matrix"], dtype=np.float64) @ _GL_TO_CV
        w2c = np.linalg.inv(c2w)[:3, :4]
        extr.append(w2c)
        sx, sy = W / g("w"), H / g("h")
        intr.append(np.array([
            [g("fl_x") * sx, 0.0, g("cx") * sx],
            [0.0, g("fl_y") * sy, g("cy") * sy],
            [0.0, 0.0, 1.0],
        ]))
    return np.asarray(extr), np.asarray(intr)


def _centers(extr):
    return np.array([-extr[i, :3, :3].T @ extr[i, :3, 3] for i in range(len(extr))])


def _pairwise_dists(centers):
    out = []
    n = len(centers)
    for a in range(n):
        for b in range(a + 1, n):
            out.append(np.linalg.norm(centers[a] - centers[b]))
    return np.asarray(out)


def vggt_predict_depth(vggt_model, pil_images, size, device):
    """Run VGGT once. Returns depth (M,H,W), depth_conf (M,H,W), vggt extrinsics (M,3,4)."""
    t = _to_tensor_batch(pil_images, size, device)
    with torch.no_grad():
        pred = vggt_model(t.unsqueeze(0).to(torch.float32))
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()          # (M,H,W)
    conf = pred["depth_conf"][0].float().cpu().numpy()              # (M,H,W)
    extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"], (size, size))
    return depth, conf, extr[0].float().cpu().numpy()


def solve_global_scale(extr_vggt, extr_gt):
    """Least-squares scale s so that s * (VGGT camera spread) matches GT camera spread."""
    dv = _pairwise_dists(_centers(extr_vggt))
    dg = _pairwise_dists(_centers(extr_gt))
    return float((dv @ dg) / (dv @ dv + 1e-12))


def _reproject_pair(img_ref, depth_ref, extr_ref, intr_ref, img_src, extr_src, intr_src):
    """Warp src image into ref view using ref depth + GT poses. Returns (l1, valid_frac)."""
    H, W = depth_ref.shape
    device = img_ref.device
    # Unproject reference pixels to world (OpenCV cam-from-world convention).
    world = depth_to_world_coords_points(depth_ref, extr_ref, intr_ref)
    if isinstance(world, tuple):
        world = world[0]  # (H,W,3) world coords
    wp = torch.from_numpy(np.ascontiguousarray(world).reshape(-1, 3)).to(device, torch.float32)
    R = torch.from_numpy(extr_src[:3, :3]).to(device, torch.float32)
    tvec = torch.from_numpy(extr_src[:3, 3]).to(device, torch.float32)
    K = torch.from_numpy(intr_src).to(device, torch.float32)
    cam = wp @ R.T + tvec                     # (N,3) in src camera frame
    z = cam[:, 2]
    uvw = cam @ K.T                           # (N,3)
    u = uvw[:, 0] / uvw[:, 2].clamp(min=1e-6)
    v = uvw[:, 1] / uvw[:, 2].clamp(min=1e-6)
    valid = (z > 1e-3) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    gx = (2.0 * u / (W - 1) - 1.0).view(1, H, W, 1)
    gy = (2.0 * v / (H - 1) - 1.0).view(1, H, W, 1)
    grid = torch.cat([gx, gy], dim=-1)
    warped = F.grid_sample(img_src.unsqueeze(0), grid, align_corners=True,
                           mode="bilinear", padding_mode="zeros")[0]  # (3,H,W)
    l1 = torch.abs(img_ref - warped).mean(0).view(-1)                  # (N,)
    m = valid
    if m.sum() < 1:
        return float("nan"), 0.0
    return float(l1[m].mean()), float(m.float().mean())


def ph_loss(pil_images, vggt_model, transforms_path, frame_names, device, size=518):
    """Photometric reprojection loss over adjacent view pairs (both directions).
    Uses VGGT depth + GT poses. Lower = more multi-view consistent."""
    extr_gt, intr_gt = load_gt_cameras(transforms_path, frame_names, (size, size))
    depth, _conf, extr_vggt = vggt_predict_depth(vggt_model, pil_images, size, device)
    s = solve_global_scale(extr_vggt, extr_gt)
    depth = depth * s
    imgs = _to_tensor_batch(pil_images, size, device)
    M = len(pil_images)
    errs, valids = [], []
    for i in range(M - 1):
        for a, b in ((i, i + 1), (i + 1, i)):
            e, vf = _reproject_pair(imgs[a], depth[a], extr_gt[a], intr_gt[a],
                                    imgs[b], extr_gt[b], intr_gt[b])
            if not np.isnan(e):
                errs.append(e)
                valids.append(vf)
    return {
        "ph_loss": float(np.mean(errs)) if errs else float("nan"),
        "per_pair": errs,
        "valid_frac": float(np.mean(valids)) if valids else 0.0,
        "scale": s,
    }


class ClipDirectional:
    """CLIP directional similarity (InstructPix2Pix / RL3DEdit metric ii)."""

    def __init__(self, device, model_name="openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def score(self, source_images, edited_images, source_prompt, target_prompt):
        edited, source = list(edited_images), list(source_images)
        m = len(edited)
        inp = self.proc(text=[source_prompt, target_prompt],
                        images=edited + source,
                        return_tensors="pt", padding=True).to(self.device)
        out = self.model(**inp)
        img = F.normalize(out.image_embeds, dim=-1)   # (2M, D): first M edited, next M source
        txt = F.normalize(out.text_embeds, dim=-1)    # (2, D): source, target
        ie, i0 = img[:m], img[m:]
        d_img = F.normalize(ie - i0, dim=-1)
        d_txt = F.normalize(txt[1] - txt[0], dim=-1).unsqueeze(0)
        sim = (d_img * d_txt).sum(-1)
        return float(sim.mean()), [float(x) for x in sim]
