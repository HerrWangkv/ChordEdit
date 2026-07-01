"""ChordEdit on a FLUX.1-schnell (rectified-flow / MMDiT) backbone.

ChordEdit's edit field is a low-energy *velocity* transport: it queries the
model's drift under the source and target prompts in a time window [t-delta, t]
and averages the chord. SD-turbo is epsilon-predicting and adversarially
distilled, so its "velocity" is not a rectified flow. FLUX is a flow-matching
model whose velocity is modeled directly at every sigma, a cleaner fit.

Flow-matching conventions (verified against diffusers FluxPipeline):
    forward path : z_sigma = (1 - sigma) * x0 + sigma * eps      sigma in [0,1]
    model output : v = eps - x0           (rectified-flow velocity target)
    recover x0   : x0 = z_sigma - sigma * v
    transformer timestep arg == sigma (FluxPipeline passes timestep/1000, and
        timesteps == sigmas * 1000; schnell has use_dynamic_shifting=False so
        sigma == the chosen noise level directly).

We *compose* a real diffusers FluxPipeline rather than reimplement its packing,
dual text-encoder, and shifted-VAE conventions -- those are the easy things to
get subtly wrong. This module only owns the chord edit-field logic, mirroring
the public surface of ChordEditPipeline (`__call__`, `from_pretrained`,
`encode_prompt`) so existing drivers can swap backbones with minimal change.

The chord itself is x0-domain differencing (x0_tgt - x0_src) with the paper's
Eq 4.5 / B.10 two-sigma weighting, identical to the sd-turbo pipeline.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from diffusers import FluxPipeline
from diffusers.utils import BaseOutput

DEFAULT_SEED = 42
DEFAULT_MODEL_ID = "black-forest-labs/FLUX.1-schnell"
LOGGER = logging.getLogger(__name__)


@dataclass
class ChordEditPipelineOutput(BaseOutput):
    images: List[Image.Image] | torch.Tensor
    latents: torch.Tensor


@dataclass
class _Cond:
    """Encoded prompt: T5 sequence + CLIP pooled embedding."""
    t5: torch.Tensor       # (1, L, 4096)
    pooled: torch.Tensor   # (1, 768)


class ChordEditFluxPipeline:
    """ChordEdit edit-field transport on a FLUX.1-schnell backbone."""

    def __init__(
        self,
        flux: FluxPipeline,
        *,
        default_edit_config: Optional[Dict[str, Any]] = None,
        image_size: int = 512,
        device: Optional[str | torch.device] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        max_sequence_length: int = 256,
    ) -> None:
        self.flux = flux
        self._device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._compute_dtype = compute_dtype
        self.default_edit_config = default_edit_config or {}
        self.image_size = int(image_size)
        self.max_sequence_length = int(max_sequence_length)

        self.transformer = flux.transformer
        self.vae = flux.vae
        self.vae_scale_factor = flux.vae_scale_factor  # 8
        self.transformer.eval()
        self.vae.eval()

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        default_edit_config: Optional[Dict[str, Any]] = None,
        device: Optional[str | torch.device] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        image_size: int = 512,
        compute_dtype: torch.dtype = torch.bfloat16,
        max_sequence_length: int = 256,
    ) -> "ChordEditFluxPipeline":
        flux = FluxPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        dev = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        flux = flux.to(dev)
        return cls(
            flux,
            default_edit_config=default_edit_config,
            image_size=image_size,
            device=dev,
            compute_dtype=compute_dtype,
            max_sequence_length=max_sequence_length,
        )

    # ------------------------------------------------------------------ #
    # Public API (mirrors ChordEditPipeline)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image | torch.Tensor,
        *,
        source_prompt: str,
        target_prompt: str,
        edit_config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        output_type: str = "pil",
    ) -> ChordEditPipelineOutput:
        cfg = dict(self.default_edit_config)
        if edit_config:
            cfg.update(edit_config)
        required = ["noise_samples", "n_steps", "t_start", "t_end", "t_delta", "step_scale"]
        missing = [k for k in required if k not in cfg]
        if missing:
            raise ValueError(f"edit_config is missing required keys: {missing}")
        params = self._prepare_edit_params(cfg)

        pixel_values = self._prepare_image_tensor(image)
        latents = self._encode_image_to_latent(pixel_values)         # (1,16,h,w)
        src = self.encode_prompt(source_prompt)
        tgt = self.encode_prompt(target_prompt)

        seed_value = int(seed) if seed is not None else DEFAULT_SEED
        noise_list = self._prepare_noise_list(latents, seed_value, params["noise_samples"])

        x0 = self._run_edit(latents, src, tgt, noise_list, params)
        decoded = self._decode_latent_to_image(x0)

        images = self._tensor_to_pil(decoded) if output_type == "pil" else decoded
        return ChordEditPipelineOutput(images=images, latents=x0.detach().cpu())

    def encode_prompt(self, prompt: str) -> _Cond:
        t5, pooled, _ = self.flux.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            device=self._device,
            num_images_per_prompt=1,
            max_sequence_length=self.max_sequence_length,
        )
        return _Cond(t5=t5.to(self._compute_dtype), pooled=pooled.to(self._compute_dtype))

    # ------------------------------------------------------------------ #
    # Image <-> latent (FLUX VAE: shift + scale, 16ch)
    # ------------------------------------------------------------------ #
    def _prepare_image_tensor(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, Image.Image):
            img = image.convert("RGB").resize((self.image_size, self.image_size), Image.LANCZOS)
            import numpy as np
            arr = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
            tensor = (arr * 2.0 - 1.0).unsqueeze(0)
        elif torch.is_tensor(image):
            tensor = image.float()
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            if tensor.max() > 1.0:
                tensor = tensor / 255.0
            tensor = tensor * 2.0 - 1.0
        else:
            raise TypeError("image must be PIL.Image or torch.Tensor")
        return tensor.to(device=self._device, dtype=self._compute_dtype)

    def _encode_image_to_latent(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vc = self.vae.config
        z = self.vae.encode(pixel_values.to(self.vae.dtype)).latent_dist.mode()
        z = (z - vc.shift_factor) * vc.scaling_factor
        return z.to(device=self._device, dtype=self._compute_dtype)

    def _decode_latent_to_image(self, latents: torch.Tensor) -> torch.Tensor:
        vc = self.vae.config
        z = latents.to(self.vae.dtype) / vc.scaling_factor + vc.shift_factor
        decoded = self.vae.decode(z).sample
        decoded = (decoded.clamp(-1.0, 1.0) + 1.0) / 2.0
        return decoded.float()

    def _tensor_to_pil(self, tensor: torch.Tensor) -> List[Image.Image]:
        from torchvision import transforms
        tensor = tensor.detach().cpu().clamp(0.0, 1.0)
        to_pil = transforms.ToPILImage()
        return [to_pil(sample) for sample in tensor]

    # ------------------------------------------------------------------ #
    # Edit params / noise (mirrors ChordEditPipeline)
    # ------------------------------------------------------------------ #
    def _prepare_edit_params(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        p = dict(cfg)
        p["noise_samples"] = int(max(1, p["noise_samples"]))
        p["n_steps"] = int(max(1, p["n_steps"]))
        p["t_start"] = float(max(0.0, min(1.0, p["t_start"])))
        p["t_end"] = float(max(0.0, min(p["t_start"], p["t_end"])))
        t_delta = float(max(0.0, min(1.0, p["t_delta"])))
        if t_delta >= p["t_start"]:
            t_delta = max(0.0, p["t_start"] - 1e-3)
        p["t_delta"] = t_delta
        p["step_scale"] = float(p["step_scale"])
        p["cleanup"] = bool(p.get("cleanup", False))
        return p

    def _prepare_noise_list(self, latents, seed_value, num_noises) -> List[torch.Tensor]:
        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_value)
        return [torch.randn_like(latents) for _ in range(num_noises)]

    # ------------------------------------------------------------------ #
    # FLUX velocity -> x0
    # ------------------------------------------------------------------ #
    def _x0_pair(self, z: torch.Tensor, sigma: float, src: _Cond, tgt: _Cond):
        """Predict x0 under both prompts for a noised latent z at level sigma.

        Returns (x0_src, x0_tgt), each (B,16,h,w). One transformer call over a
        batch of 2B (source then target conditions on the same z).
        """
        B, C, H, W = z.shape
        z_packed = self.flux._pack_latents(z, B, C, H, W)               # (B, hw, 64)
        z2 = torch.cat([z_packed, z_packed], dim=0)                     # (2B, hw, 64)
        img_ids = self.flux._prepare_latent_image_ids(
            B, H // 2, W // 2, z.device, z.dtype)                       # (hw, 3)
        t5 = torch.cat([src.t5.expand(B, -1, -1), tgt.t5.expand(B, -1, -1)], dim=0)
        pooled = torch.cat([src.pooled.expand(B, -1), tgt.pooled.expand(B, -1)], dim=0)
        txt_ids = torch.zeros(t5.shape[1], 3, device=z.device, dtype=z.dtype)
        ts = torch.full((2 * B,), float(sigma), device=z.device, dtype=z.dtype)

        v_packed = self.transformer(
            hidden_states=z2,
            timestep=ts,                       # == sigma (flow-matching time)
            guidance=None,                     # schnell: guidance_embeds=False
            pooled_projections=pooled,
            encoder_hidden_states=t5,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        img_h = H * self.vae_scale_factor
        img_w = W * self.vae_scale_factor
        v = self.flux._unpack_latents(v_packed, img_h, img_w, self.vae_scale_factor)  # (2B,16,h,w)
        z_both = torch.cat([z, z], dim=0)
        x0 = z_both - float(sigma) * v                                  # x0 = z - sigma*v
        return x0[:B], x0[B:]

    def _u_estimate(self, x_anchor, src: _Cond, tgt: _Cond, noise, t_s: float, delta: float):
        """Chord control field: x0-domain difference averaged over [t-delta, t].

        Mirrors ChordEditPipeline._u_estimate -- dv = x0_tgt - x0_src at both
        sigma endpoints, combined by the Eq 4.5 / B.10 weighting.
        """
        s = float(t_s)
        s0 = max(0.0, t_s - delta)
        noises = noise if isinstance(noise, (list, tuple)) else [noise]
        n = len(noises)

        dv_s = None
        dv_s0 = None
        for eps in noises:
            z_s = (1.0 - s) * x_anchor + s * eps
            z_s0 = (1.0 - s0) * x_anchor + s0 * eps
            x0_src_s, x0_tgt_s = self._x0_pair(z_s, s, src, tgt)
            x0_src_s0, x0_tgt_s0 = self._x0_pair(z_s0, s0, src, tgt)
            d_s = x0_tgt_s - x0_src_s
            d_s0 = x0_tgt_s0 - x0_src_s0
            dv_s = d_s if dv_s is None else dv_s + d_s
            dv_s0 = d_s0 if dv_s0 is None else dv_s0 + d_s0
        dv_s = dv_s / n
        dv_s0 = dv_s0 / n

        denom = s + delta
        if denom <= 1e-6:
            return dv_s
        return (delta * dv_s + s * dv_s0) / denom

    def _pred_x0(self, x_anchor, sigma: float, cond: _Cond, noise):
        """Single-prompt x0 prediction (used for cleanup)."""
        z = (1.0 - sigma) * x_anchor + sigma * noise
        x0, _ = self._x0_pair(z, sigma, cond, cond)
        return x0

    def _run_edit(self, x_src, src: _Cond, tgt: _Cond, noise, params) -> torch.Tensor:
        if params["n_steps"] == 1:
            t_grid = [params["t_start"]]
        else:
            t_grid = torch.linspace(
                params["t_start"], params["t_end"], steps=params["n_steps"]
            ).tolist()

        x_curr = x_src
        for t_s in t_grid:
            u_hat = self._u_estimate(x_curr, src, tgt, noise, float(t_s), params["t_delta"])
            x_curr = x_curr + params["step_scale"] * u_hat

        if params["cleanup"]:
            x_curr = self._pred_x0(x_curr, params["t_end"], tgt, noise[0])
        return x_curr
