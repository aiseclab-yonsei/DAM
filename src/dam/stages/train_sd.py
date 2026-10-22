from dam import runtime
runtime.setup()

"""
dam_v4 Step 4: StableDiffusion DPO Fine-tuning

Uses DiffusionDPO-style training on SD3.5:
  - For each prompt, we have a chosen image and a rejected image
  - Compute denoising loss for both images
  - Apply DPO loss: -log_sigmoid(beta * (log_prob_chosen - log_prob_rejected))
  - Train with LoRA on the transformer

Input:  sd_dpo_pairs.jsonl from Step 3
Output: LoRA adapter weights for SD3.5
"""

import os
import json
import glob
import gc
import math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from peft import LoraConfig, get_peft_model
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler
from transformers import CLIPTokenizer, T5TokenizerFast
import wandb

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from dam.models import SD_MODEL_MAP


class SDDPODataset(Dataset):
    """Dataset for SD DPO training pairs."""
    
    def __init__(self, data_path, image_dir, resolution=512):
        self.image_dir = image_dir
        self.resolution = resolution
        self.pairs = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.pairs.append(json.loads(line))
        
        logger.info(f"Loaded {len(self.pairs)} SD DPO pairs from {data_path}")
    
    def __len__(self):
        return len(self.pairs)
    
    def _load_and_preprocess_image(self, image_filename):
        """Load and preprocess image to tensor."""
        image_path = os.path.join(self.image_dir, image_filename)
        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.resolution, self.resolution), Image.LANCZOS)
        
        # Normalize to [-1, 1]
        import torchvision.transforms as transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        return transform(image)
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        chosen_image = self._load_and_preprocess_image(pair["chosen_image"])
        rejected_image = self._load_and_preprocess_image(pair["rejected_image"])
        prompt = pair["image_prompt"]
        
        return {
            "chosen_image": chosen_image,
            "rejected_image": rejected_image,
            "prompt": prompt,
        }


def compute_sd3_loss(pipe, batch_images, prompt_embeds, pooled_prompt_embeds, noise_scheduler, device, weight_dtype):
    """
    Compute the denoising loss for a batch of images using SD3.5 flow matching.
    
    Returns the per-sample loss (not reduced).
    """
    latents = pipe.vae.encode(batch_images.to(device, dtype=weight_dtype)).latent_dist.sample()
    latents = (latents - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    
    # Sample noise
    noise = torch.randn_like(latents)
    bsz = latents.shape[0]
    
    # Sample timesteps (for flow matching, use uniform in [0, 1])
    # SD3 uses sigmas directly
    u = torch.rand(bsz, device=device, dtype=weight_dtype)
    indices = (u * noise_scheduler.config.num_train_timesteps).long().cpu()
    timesteps = noise_scheduler.timesteps[torch.clamp(indices, 0, len(noise_scheduler.timesteps) - 1)].to(device)
    sigmas = u.view(-1, 1, 1, 1)
    
    # Add noise (flow matching interpolation)
    noisy_latents = (1 - sigmas) * latents + sigmas * noise
    
    # Expand prompt embeds to match batch size
    prompt_embeds_batch = prompt_embeds.expand(bsz, -1, -1)
    pooled_embeds_batch = pooled_prompt_embeds.expand(bsz, -1)
    
    # Predict the noise
    model_pred = pipe.transformer(
        hidden_states=noisy_latents,
        timestep=timesteps,
        encoder_hidden_states=prompt_embeds_batch,
        pooled_projections=pooled_embeds_batch,
        return_dict=False,
    )[0]
    
    # Target is the flow matching target: noise - latents (velocity)
    target = noise - latents
    
    # Per-sample MSE loss
    loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
    loss = loss.mean(dim=[1, 2, 3])  # Mean over spatial dims, keep batch dim
    
    return loss


def main():
    import argparse
    parser = argparse.ArgumentParser(description="SD DPO Fine-tuning")
    parser.add_argument("--sd_model", type=str, default="sd3.5-large", choices=list(SD_MODEL_MAP.keys()), help="Base SD model shorthand")
    parser.add_argument("--prev_lora_path", type=str, default=None, help="Path to previous LoRA adapter to continue training")
    args = parser.parse_args()

    latest_dir = runtime.run_dir()
    data_path = os.path.join(latest_dir, "sd_dpo_pairs.jsonl")
    
    if not os.path.exists(data_path):
        print(f"SD DPO pairs not found: {data_path}. Run the select stage first.")
        return
    
    # Training config
    sd_model_id = SD_MODEL_MAP[args.sd_model]
    output_dir = os.path.join(latest_dir, "sd_dpo_finetuned")
    os.makedirs(output_dir, exist_ok=True)
    
    num_epochs = runtime.value("sd_epochs", 5)
    batch_size = 1  # Small batch for memory
    gradient_accumulation_steps = 4
    learning_rate = 1e-5
    beta = 0.1  # DPO KL penalty coefficient
    resolution = 512
    weight_dtype = torch.bfloat16
    device = "cuda"
    
    print(f"Loading SD3.5 pipeline: {sd_model_id}")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        sd_model_id,
        torch_dtype=weight_dtype,
    )
    
    # Freeze VAE and text encoders
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder_2.requires_grad_(False)
    if pipe.text_encoder_3 is not None:
        pipe.text_encoder_3.requires_grad_(False)
    
    # Apply LoRA to the transformer
    if args.prev_lora_path:
        from peft import PeftModel
        print(f"Loading existing LoRA from {args.prev_lora_path} for continued training...")
        pipe.transformer = PeftModel.from_pretrained(pipe.transformer, args.prev_lora_path, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            lora_dropout=0.05,
            bias="none",
        )
        pipe.transformer = get_peft_model(pipe.transformer, lora_config)

    pipe.transformer.print_trainable_parameters()
    
    pipe.to(device)
    pipe.vae.to(device, dtype=weight_dtype)
    
    # Create dataset and dataloader
    dpo_dataset = SDDPODataset(data_path, latest_dir, resolution=resolution)
    dataloader = DataLoader(dpo_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in pipe.transformer.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    
    # LR scheduler
    total_steps = len(dataloader) * num_epochs // gradient_accumulation_steps
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    
    noise_scheduler = pipe.scheduler
    
    print(f"\n{'='*60}")
    print(f"SD3.5 DPO Training Configuration")
    print(f"{'='*60}")
    print(f"Dataset size   : {len(dpo_dataset)}")
    print(f"Batch size     : {batch_size}")
    print(f"Grad accum     : {gradient_accumulation_steps}")
    print(f"Epochs         : {num_epochs}")
    print(f"Learning rate  : {learning_rate}")
    print(f"DPO beta       : {beta}")
    print(f"Resolution     : {resolution}")
    print(f"Output dir     : {output_dir}")
    print(f"{'='*60}\n")
    
    # Initialize wandb
    wandb.init(
        mode="disabled",
        project="DAM_artifact",
        name=f"sd_dpo_{os.path.basename(latest_dir)}",
        config={
            "sd_model_id": sd_model_id,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "beta": beta,
            "resolution": resolution,
        }
    )
    
    # Training loop
    global_step = 0
    
    for epoch in range(num_epochs):
        pipe.transformer.train()
        epoch_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            # Encode prompts (same prompt for both chosen and rejected)
            prompts = batch["prompt"]
            
            with torch.no_grad():
                # Get text embeddings
                (
                    prompt_embeds,
                    negative_prompt_embeds,
                    pooled_prompt_embeds,
                    negative_pooled_prompt_embeds,
                ) = pipe.encode_prompt(
                    prompt=prompts[0] if isinstance(prompts, (list, tuple)) else prompts,
                    prompt_2=None,
                    prompt_3=None,
                )
            
            # Compute loss for chosen images
            chosen_loss = compute_sd3_loss(
                pipe, batch["chosen_image"], 
                prompt_embeds, pooled_prompt_embeds,
                noise_scheduler, device, weight_dtype
            )
            
            # Compute the rejected-image loss with the same trainable model.
            rejected_loss = compute_sd3_loss(
                pipe, batch["rejected_image"],
                prompt_embeds, pooled_prompt_embeds,
                noise_scheduler, device, weight_dtype
            )
            
            # DPO loss: -log_sigmoid(beta * (log_prob_chosen - log_prob_rejected))
            # Since lower denoising loss = higher probability:
            # reward_margin = rejected_loss - chosen_loss (positive when chosen is better)
            reward_margin = rejected_loss - chosen_loss
            dpo_loss = -F.logsigmoid(beta * reward_margin).mean()
            
            # Scale by gradient accumulation
            dpo_loss = dpo_loss / gradient_accumulation_steps
            dpo_loss.backward()
            
            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(pipe.transformer.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1
            
            epoch_loss += dpo_loss.item() * gradient_accumulation_steps
            num_batches += 1
            
            progress_bar.set_postfix({
                "loss": f"{dpo_loss.item() * gradient_accumulation_steps:.4f}",
                "reward_margin": f"{reward_margin.mean().item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
            })
            
            # Log to wandb
            if (step + 1) % gradient_accumulation_steps == 0:
                wandb.log({
                    "train/loss": dpo_loss.item() * gradient_accumulation_steps,
                    "train/reward_margin": reward_margin.mean().item(),
                    "train/lr": optimizer.param_groups[0]['lr'],
                    "train/global_step": global_step,
                    "epoch": epoch + (step + 1) / len(dataloader)
                })
        
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
        print(f"\nEpoch {epoch+1}/{num_epochs} - Avg DPO Loss: {avg_loss:.4f}")
        
        # Save checkpoint each epoch
        checkpoint_dir = os.path.join(output_dir, f"checkpoint-epoch-{epoch+1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        pipe.transformer.save_pretrained(checkpoint_dir)
        print(f"Checkpoint saved to {checkpoint_dir}")
    
    # Save final model
    pipe.transformer.save_pretrained(output_dir)
    print(f"\n✅ SD3.5 DPO fine-tuning complete! LoRA weights saved to {output_dir}")


if __name__ == "__main__":
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    main()
