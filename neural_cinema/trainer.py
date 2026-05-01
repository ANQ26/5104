import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
import os
from tqdm import tqdm
import json
from datetime import datetime


class Trainer:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None
    ):
        self.config = config or {}
        
        training_config = self.config.get("training", {})
        
        self.batch_size = training_config.get("batch_size", 16)
        self.learning_rate = training_config.get("learning_rate", 1e-4)
        self.epochs = training_config.get("epochs", 100)
        self.gradient_accumulation_steps = training_config.get(
            "gradient_accumulation_steps", 4
        )
        self.mixed_precision = training_config.get("mixed_precision", "fp16")
        self.save_every = training_config.get("save_every", 10)
        self.eval_every = training_config.get("eval_every", 5)
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.output_dir = Path("./outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.scaler = torch.amp.GradScaler(enabled=self.mixed_precision == "fp16")
        
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": []
        }
    
    def setup(
        self,
        eeg_encoder: nn.Module,
        diffusion_model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None
    ):
        self.eeg_encoder = eeg_encoder.to(self.device)
        self.diffusion_model = diffusion_model.to(self.device)
        
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        self.optimizer = optim.AdamW(
            list(self.eeg_encoder.parameters()) + list(self.diffusion_model.parameters()),
            lr=self.learning_rate,
            weight_decay=0.01
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs,
            eta_min=1e-6
        )
    
    def training_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        eeg = batch["eeg"].to(self.device)
        image = batch["image"].to(self.device)
        
        with torch.amp.autocast(
            device_type=self.device,
            dtype=torch.float16 if self.mixed_precision == "fp16" else torch.float32
        ):
            conditioning, _ = self.eeg_encoder(eeg)
            
            if hasattr(self.diffusion_model, "unet"):
                loss = self.diffusion_model.get_loss(image, conditioning)
            else:
                noise = torch.randn_like(image)
                batch_size = image.shape[0]
                timesteps = torch.randint(
                    0, self.diffusion_model.scheduler.timesteps,
                    (batch_size,), device=self.device
                )
                
                x_noisy, noise = self.diffusion_model.scheduler.add_noise(
                    image, noise, timesteps
                )
                
                model_output = self.diffusion_model.unet(
                    x_noisy, timesteps, conditioning
                )
                
                loss = nn.functional.mse_loss(model_output, noise)
        
        return {"loss": loss}
    
    def validation_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.training_step(batch)
    
    def train_epoch(self) -> float:
        self.eeg_encoder.train()
        self.diffusion_model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.epoch + 1}/{self.epochs}",
            leave=False
        )
        
        self.optimizer.zero_grad()
        
        for step, batch in enumerate(pbar):
            outputs = self.training_step(batch)
            loss = outputs["loss"] / self.gradient_accumulation_steps
            
            self.scaler.scale(loss).backward()
            
            if (step + 1) % self.gradient_accumulation_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                
                self.global_step += 1
            
            total_loss += outputs["loss"].item()
            num_batches += 1
            
            pbar.set_postfix({"loss": f"{outputs['loss'].item():.4f}"})
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    @torch.no_grad()
    def validate(self) -> float:
        if self.val_dataloader is None:
            return float("inf")
        
        self.eeg_encoder.eval()
        self.diffusion_model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.val_dataloader, desc="Validating", leave=False)
        
        for batch in pbar:
            outputs = self.validation_step(batch)
            total_loss += outputs["loss"].item()
            num_batches += 1
            
            pbar.set_postfix({"val_loss": f"{outputs['loss'].item():.4f}"})
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def save_checkpoint(self, is_best: bool = False):
        checkpoint = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "eeg_encoder_state_dict": self.eeg_encoder.state_dict(),
            "diffusion_state_dict": self.diffusion_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "history": self.history
        }
        
        checkpoint_path = self.output_dir / f"checkpoint_epoch_{self.epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        latest_path = self.output_dir / "checkpoint_latest.pt"
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = self.output_dir / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
        
        history_path = self.output_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        
        self.eeg_encoder.load_state_dict(checkpoint["eeg_encoder_state_dict"])
        self.diffusion_model.load_state_dict(checkpoint["diffusion_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.history = checkpoint["history"]
    
    def fit(self):
        print(f"Starting training for {self.epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Batch size: {self.batch_size}")
        print("-" * 50)
        
        start_time = datetime.now()
        
        for epoch in range(self.epoch, self.epochs):
            self.epoch = epoch
            
            train_loss = self.train_epoch()
            self.history["train_loss"].append(train_loss)
            self.history["learning_rate"].append(self.scheduler.get_last_lr()[0])
            
            val_loss = float("inf")
            if (epoch + 1) % self.eval_every == 0:
                val_loss = self.validate()
                self.history["val_loss"].append(val_loss)
                
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
            else:
                is_best = False
            
            self.scheduler.step()
            
            if (epoch + 1) % self.save_every == 0 or is_best or epoch == self.epochs - 1:
                self.save_checkpoint(is_best=is_best)
            
            print(
                f"Epoch {epoch + 1}/{self.epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Loss: {val_loss:.4f} - "
                f"LR: {self.scheduler.get_last_lr()[0]:.2e}"
            )
        
        end_time = datetime.now()
        duration = end_time - start_time
        print(f"\nTraining completed in {duration}")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
