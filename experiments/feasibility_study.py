import os
import json
import numpy as np
import torch
import cv2
from PIL import Image

from pipeline_chord import ChordEditPipeline, ChordEditPipelineOutput

# ---------------------------------------------------------------------------
# PyTorch Warp Helper
# ---------------------------------------------------------------------------

def warp_tensor(tensor, flow):
    """
    Warp a PyTorch tensor using a flow map.
    tensor: (B, C, H, W)
    flow: (B, H, W, 2) - flow values in pixels
    """
    B, C, H, W = tensor.shape
    # Create normalized grid in [-1, 1]
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, H, device=tensor.device),
        torch.arange(0, W, device=tensor.device),
        indexing="ij"
    )
    grid = torch.stack((grid_x, grid_y), dim=-1).float()  # (H, W, 2)
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)        # (B, H, W, 2)
    
    # Add flow and normalize
    target_grid = grid + flow
    target_grid[..., 0] = 2.0 * target_grid[..., 0] / (W - 1) - 1.0
    target_grid[..., 1] = 2.0 * target_grid[..., 1] / (H - 1) - 1.0
    
    return torch.nn.functional.grid_sample(tensor, target_grid, align_corners=True, mode="bilinear", padding_mode="border")

# ---------------------------------------------------------------------------
# CorrChord Pipeline
# ---------------------------------------------------------------------------

class CorrChordPipeline(ChordEditPipeline):
    def set_flows(self, flow_0_to_1, flow_1_to_0):
        """
        flow_0_to_1: (1, 64, 64, 2)
        flow_1_to_0: (1, 64, 64, 2)
        """
        self.flow_0_to_1 = flow_0_to_1
        self.flow_1_to_0 = flow_1_to_0
        
    @torch.no_grad()
    def __call__(
        self,
        image_list: list[Image.Image],
        *,
        source_prompt: str,
        target_prompt: str,
        edit_config: dict = None,
        seed: int = None,
        output_type: str = "pil",
        use_coupling: bool = True
    ) -> ChordEditPipelineOutput:
        self.use_coupling = use_coupling
        cfg = dict(self.default_edit_config)
        if edit_config:
            cfg.update(edit_config)
            
        # Stack images into a batch tensor
        tensors = [self._prepare_image_tensor(img) for img in image_list]
        pixel_values = torch.cat(tensors, dim=0) # (B, 3, 512, 512)
        
        latents = self._encode_image_to_latent(pixel_values) # (B, 4, 64, 64)
        batch_size = latents.shape[0]
        
        # Repeat prompts
        src_embed = self.encode_prompt([source_prompt]).repeat(batch_size, 1, 1)
        tgt_embed = self.encode_prompt([target_prompt]).repeat(batch_size, 1, 1)

        edit_params = self._prepare_edit_params(cfg)
        seed_value = seed if seed is not None else 42

        noise_list = self._prepare_noise_list(
            latents=latents,
            seed_value=seed_value,
            num_noises=edit_params["noise_samples"],
        )

        x0_pred = self._run_edit(
            x_src=latents,
            src_embed=src_embed,
            edit_embed=tgt_embed,
            noise=noise_list,
            params=edit_params,
        )

        decoded = self._decode_latent_to_image(x0_pred)
        decoded, _ = self._apply_safety_checker(decoded)

        images = self._tensor_to_pil(decoded) if output_type == "pil" else decoded

        return ChordEditPipelineOutput(
            images=images,
            latents=x0_pred,
        )

    def _run_edit(
        self,
        x_src: torch.Tensor,
        src_embed: torch.Tensor,
        edit_embed: torch.Tensor,
        noise: list[torch.Tensor],
        params: dict,
    ) -> torch.Tensor:
        device = x_src.device
        if params["n_steps"] == 1:
            t_grid = [params["t_start"]]
        else:
            t_grid = torch.linspace(
                params["t_start"],
                params["t_end"],
                steps=params["n_steps"],
                device=device,
            ).tolist()

        x_curr = x_src
        for t_s in t_grid:
            u_hat = self._u_estimate(
                x_curr,
                src_embed,
                edit_embed,
                noise,
                float(t_s),
                params["t_delta"],
            )
            
            if self.use_coupling and x_src.shape[0] == 2:
                # Get fields for each view
                u0 = u_hat[0:1] # (1, 4, 64, 64)
                u1 = u_hat[1:2] # (1, 4, 64, 64)
                
                # Warp to counterpart views
                u1_warped = warp_tensor(u1, self.flow_1_to_0)
                u0_warped = warp_tensor(u0, self.flow_0_to_1)
                
                # Average/Couple
                u0_coupled = (u0 + u1_warped) / 2.0
                u1_coupled = (u1 + u0_warped) / 2.0
                
                u_hat = torch.cat([u0_coupled, u1_coupled], dim=0)
                
            x_curr = x_curr + params["step_scale"] * u_hat

        if params["cleanup"]:
            t_end_idx = self._time_to_index(x_src.shape[0], params["t_end"], device=device)
            x_curr = self._pred_x0(x_curr, t_end_idx, edit_embed, noise[0])

        return x_curr

# ---------------------------------------------------------------------------
# Feasibility Study Main Script
# ---------------------------------------------------------------------------

def main():
    print("=== Starting CorrChord Feasibility Study ===")
    
    # 1. Paths
    model_root = "weights/sd-turbo"
    dataset_dir = "data/in2n/bear/images"
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    img1_path = os.path.join(dataset_dir, "frame_00001.jpg")
    img2_path = os.path.join(dataset_dir, "frame_00002.jpg")
    
    print(f"Loading images:\n- View A: {img1_path}\n- View B: {img2_path}")
    img1 = Image.open(img1_path).convert("RGB")
    img2 = Image.open(img2_path).convert("RGB")
    
    # Resize to 512x512 for pipeline consistency
    img1 = img1.resize((512, 512), Image.Resampling.LANCZOS)
    img2 = img2.resize((512, 512), Image.Resampling.LANCZOS)
    
    img1.save(os.path.join(results_dir, "viewA_original.png"))
    img2.save(os.path.join(results_dir, "viewB_original.png"))
    
    # 2. Compute Optical Flow via OpenCV Farneback
    print("Computing optical flow...")
    gray1 = cv2.cvtColor(np.array(img1), cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(np.array(img2), cv2.COLOR_RGB2GRAY)
    
    # flow_1_to_2 computes vector from img1 to img2 (used to warp img2 to img1)
    flow_1_to_2 = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    # flow_2_to_1 computes vector from img2 to img1 (used to warp img1 to img2)
    flow_2_to_1 = cv2.calcOpticalFlowFarneback(gray2, gray1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    
    # Resize flows to 64x64 latent space and scale by 1/8
    flow_1_to_2_64 = cv2.resize(flow_1_to_2, (64, 64), interpolation=cv2.INTER_LINEAR) / 8.0
    flow_2_to_1_64 = cv2.resize(flow_2_to_1, (64, 64), interpolation=cv2.INTER_LINEAR) / 8.0
    
    # Convert to PyTorch tensors
    flow_0_to_1_tensor = torch.from_numpy(flow_2_to_1_64).unsqueeze(0).cuda().float() # warp view 0 to view 1 coords
    flow_1_to_0_tensor = torch.from_numpy(flow_1_to_2_64).unsqueeze(0).cuda().float() # warp view 1 to view 0 coords
    
    # 3. Instantiate CorrChord Pipeline
    print("Loading SD-Turbo weights and initializing pipeline...")
    component_paths = {
        "unet_path": os.path.join(model_root, "unet"),
        "scheduler_path": os.path.join(model_root, "scheduler"),
        "vae_path": os.path.join(model_root, "vae"),
        "tokenizer_path": os.path.join(model_root, "tokenizer"),
        "text_encoder_path": os.path.join(model_root, "text_encoder"),
    }
    
    default_edit_config = {
        "noise_samples": 1,
        "n_steps": 1,
        "t_start": 0.90,
        "t_end": 0.30,
        "t_delta": 0.15,
        "step_scale": 1.0,
        "cleanup": True,
    }
    
    pipeline = CorrChordPipeline.from_local_weights(
        component_paths=component_paths,
        default_edit_config=default_edit_config,
        device="cuda",
        torch_dtype=torch.float32,
        image_size=512,
        use_center_crop=False,
        compute_dtype=torch.float32,
    )
    pipeline.set_flows(flow_0_to_1_tensor, flow_1_to_0_tensor)
    
    source_prompt = "a photography of a toy bear"
    target_prompt = "a photography of a grizzly bear"
    
    # 4. Run Independent Edit (Baseline)
    print("Running independent editing (Baseline)...")
    res_ind = pipeline(
        [img1, img2],
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        use_coupling=False,
        seed=42
    )
    img1_ind, img2_ind = res_ind.images
    img1_ind.save(os.path.join(results_dir, "viewA_independent.png"))
    img2_ind.save(os.path.join(results_dir, "viewB_independent.png"))
    
    # 5. Run Coupled Edit (CorrChord)
    print("Running correspondence-coupled editing (CorrChord)...")
    res_coup = pipeline(
        [img1, img2],
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        use_coupling=True,
        seed=42
    )
    img1_coup, img2_coup = res_coup.images
    img1_coup.save(os.path.join(results_dir, "viewA_coupled.png"))
    img2_coup.save(os.path.join(results_dir, "viewB_coupled.png"))
    
    # 6. Evaluate Consistency quantitatively
    print("Evaluating view-consistency metrics...")
    
    # Helper to calculate consistency (warping image 2 to image 1, and computing L1 error)
    def compute_warp_error(imgA, imgB, flow_B_to_A_pixels):
        # Convert PIL images to tensors
        tensorA = torch.from_numpy(np.array(imgA)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
        tensorB = torch.from_numpy(np.array(imgB)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
        
        flow_tensor = torch.from_numpy(flow_B_to_A_pixels).unsqueeze(0).cuda().float()
        
        # Warp B to A coords
        warped_B = warp_tensor(tensorB, flow_tensor)
        
        # Compute L1 error in RGB space
        error = torch.mean(torch.abs(tensorA - warped_B)).item()
        
        # Save warped images for inspection
        warped_B_np = (warped_B[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        return error, Image.fromarray(warped_B_np)

    # flow_1_to_2 is used to warp view B (img2) to view A (img1) coords
    error_ind, warped_ind = compute_warp_error(img1_ind, img2_ind, flow_1_to_2)
    error_coup, warped_coup = compute_warp_error(img1_coup, img2_coup, flow_1_to_2)
    
    warped_ind.save(os.path.join(results_dir, "viewB_warped_to_viewA_independent.png"))
    warped_coup.save(os.path.join(results_dir, "viewB_warped_to_viewA_coupled.png"))
    
    print("\nConsistency Results (L1 distance to warped image, lower is better):")
    print(f"Independent (Baseline) L1 Error: {error_ind:.4f}")
    print(f"CorrChord (Coupled) L1 Error:    {error_coup:.4f}")
    improvement = (error_ind - error_coup) / error_ind * 100
    print(f"Consistency Improvement:         {improvement:.2f}%")
    
    print(f"\nAll results saved to: {results_dir}")
    print("=== Study Complete ===")

if __name__ == "__main__":
    main()
