import os
import torch
from PIL import Image
from pipeline_chord import ChordEditPipeline

def test_vggt_guidance():
    print("=== Testing VGGT Consistency Guidance Integration ===")
    
    # 1. Setup paths
    model_root = "weights/sd-turbo"
    dataset_dir = "data/in2n/bear/images"
    results_dir = "results/test_vggt"
    os.makedirs(results_dir, exist_ok=True)
    
    img1_path = os.path.join(dataset_dir, "frame_00001.jpg")
    img2_path = os.path.join(dataset_dir, "frame_00002.jpg")
    
    print(f"Loading images:\n- View A: {img1_path}\n- View B: {img2_path}")
    img1 = Image.open(img1_path).convert("RGB")
    img2 = Image.open(img2_path).convert("RGB")
    
    # 2. Setup pipeline components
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
    
    print("Initializing pipeline...")
    pipeline = ChordEditPipeline.from_local_weights(
        component_paths=component_paths,
        default_edit_config=default_edit_config,
        device="cuda",
        torch_dtype=torch.float32,
        image_size=512,
        use_center_crop=False,
        compute_dtype=torch.float32,
    )
    
    source_prompt = "a photography of a toy bear"
    target_prompt = "a photography of a grizzly bear"
    
    # 3. Run integrated multi-view editing with coupling AND VGGT guidance
    print("Running integrated pipeline with use_coupling=True, use_vggt_guidance=True...")
    res = pipeline(
        [img1, img2],
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        use_coupling=True,
        coupling_alpha=0.3,
        flow_threshold=1.5,
        use_vggt_guidance=True,
        vggt_steps=2,
        vggt_lr=0.01,
        seed=42
    )
    
    images = res.images
    print(f"Generated {len(images)} images.")
    
    # Save outputs
    images[0].save(os.path.join(results_dir, "viewA_vggt_coupled.png"))
    images[1].save(os.path.join(results_dir, "viewB_vggt_coupled.png"))
    
    # 4. Compute warping error to confirm consistency
    import numpy as np
    import cv2
    
    gray1 = cv2.cvtColor(np.array(img1.resize((512, 512))), cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(np.array(img2.resize((512, 512))), cv2.COLOR_RGB2GRAY)
    flow_1_to_2 = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    
    from feasibility_study import warp_tensor
    tensorA = torch.from_numpy(np.array(images[0])).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
    tensorB = torch.from_numpy(np.array(images[1])).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
    flow_tensor = torch.from_numpy(flow_1_to_2).unsqueeze(0).cuda().float()
    warped_B = warp_tensor(tensorB, flow_tensor)
    error = torch.mean(torch.abs(tensorA - warped_B)).item()
    
    print(f"Integrated Pipeline with VGGT L1 Consistency Error: {error:.4f}")
    print(f"Results saved to: {results_dir}")
    print("=== VGGT Guidance Test Complete ===")

if __name__ == "__main__":
    test_vggt_guidance()
