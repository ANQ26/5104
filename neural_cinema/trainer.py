import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
import os
import sys
import logging
from tqdm import tqdm
import json
from datetime import datetime

from neural_cinema.lora import (
    apply_lora, freeze_backbone, unfreeze_lora,
    get_lora_parameters, get_lora_state_dict, load_lora_state_dict,
    print_trainable_parameters, apply_gradient_checkpointing,
    apply_qlora, estimate_memory_usage
)

logger = logging.getLogger("NeuralCinema")


class TrainingProgressBar:
    def __init__(self, total_epochs: int, bar_width: int = 30):
        self.total_epochs = total_epochs
        self.bar_width = bar_width
        self.start_time = datetime.now()

    def render(self, current_epoch: int, train_loss: float, val_loss: float, lr: float) -> str:
        progress = current_epoch / self.total_epochs
        filled = int(self.bar_width * progress)
        bar = "█" * filled + "░" * (self.bar_width - filled)

        elapsed = (datetime.now() - self.start_time).total_seconds()
        if current_epoch > 0:
            eta = elapsed / current_epoch * (self.total_epochs - current_epoch)
            eta_str = self._format_time(eta)
        else:
            eta_str = "--:--"

        return (
            f"[{bar}] {current_epoch}/{self.total_epochs} "
            f"({progress*100:.1f}%) | "
            f"loss: {train_loss:.4f} | "
            f"val: {val_loss:.4f} | "
            f"lr: {lr:.2e} | "
            f"ETA: {eta_str}"
        )

    def _format_time(self, seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            return f"{seconds/60:.1f}m"
        else:
            return f"{seconds/3600:.1f}h"


class Trainer:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None
    ):
        self.config = config or {}

        training_config = self.config.get("training", {})
        lora_config = self.config.get("model", {}).get("lora", {})

        self.batch_size = training_config.get("batch_size", 16)
        self.learning_rate = training_config.get("learning_rate", 1e-4)
        self.epochs = training_config.get("epochs", 100)
        self.gradient_accumulation_steps = training_config.get(
            "gradient_accumulation_steps", 4
        )
        self.mixed_precision = training_config.get("mixed_precision", "fp16")
        self.save_every = training_config.get("save_every", 10)
        self.eval_every = training_config.get("eval_every", 5)

        self.use_lora = lora_config.get("enabled", False)
        self.lora_rank = lora_config.get("rank", 8)
        self.lora_alpha = lora_config.get("alpha", 16.0)
        self.lora_target_modules = lora_config.get(
            "target_modules", ["qkv", "proj", "q_proj", "v_proj"]
        )
        self.lora_dropout = lora_config.get("dropout", 0.0)

        self.use_gradient_checkpointing = training_config.get("gradient_checkpointing", True)
        self.use_qlora = training_config.get("qlora", False)
        self.qlora_bits = training_config.get("qlora_bits", 8)
        self.dynamic_batch = training_config.get("dynamic_batch", False)
        self.max_grad_norm = training_config.get("max_grad_norm", 1.0)

        bridge_config = self.config.get("model", {}).get("pretrained_bridge", {})
        self.contrastive_weight = bridge_config.get("contrastive_weight", 0.1)
        
        rendering_config = self.config.get("model", {}).get("rendering", {})
        self.use_advanced_optimization = rendering_config.get("advanced_optimization", False)
        self.optimization_loss_weight = rendering_config.get("optimization_loss_weight", 0.1)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.output_dir = Path("./outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.training_log_path = self.output_dir / "training_log.log"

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
        val_dataloader: Optional[DataLoader] = None,
        video_generator: Optional[nn.Module] = None
    ):
        self.eeg_encoder = eeg_encoder.to(self.device)
        self.diffusion_model = diffusion_model.to(self.device)
        self.video_generator = video_generator

        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        if self.use_advanced_optimization:
            from neural_cinema.generative.rendering_optimizer import AdvancedRenderingOptimizer
            self.rendering_optimizer = AdvancedRenderingOptimizer(self.config).to(self.device)
            logger.info("已加载高级渲染优化器用于训练")
        else:
            self.rendering_optimizer = None

        if self.use_gradient_checkpointing:
            apply_gradient_checkpointing(self.eeg_encoder)
            apply_gradient_checkpointing(self.diffusion_model)

        if self.use_lora:
            logger.info("=" * 50)
            logger.info("启用 LoRA 轻量微调模式")
            logger.info(f"  Rank: {self.lora_rank}")
            logger.info(f"  Alpha: {self.lora_alpha}")
            logger.info(f"  目标模块: {self.lora_target_modules}")
            if self.use_qlora:
                logger.info(f"  QLoRA量化: {self.qlora_bits}bit")
            logger.info("=" * 50)

            freeze_backbone(self.eeg_encoder)
            freeze_backbone(self.diffusion_model)

            if self.use_qlora:
                apply_qlora(
                    self.eeg_encoder,
                    target_modules=self.lora_target_modules,
                    rank=self.lora_rank,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout,
                    quantize_bits=self.qlora_bits
                )
                apply_qlora(
                    self.diffusion_model,
                    target_modules=self.lora_target_modules,
                    rank=self.lora_rank,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout,
                    quantize_bits=self.qlora_bits
                )
            else:
                apply_lora(
                    self.eeg_encoder,
                    target_modules=self.lora_target_modules,
                    rank=self.lora_rank,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout
                )
                apply_lora(
                    self.diffusion_model,
                    target_modules=self.lora_target_modules,
                    rank=self.lora_rank,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout
                )

            unfreeze_lora(self.eeg_encoder)
            unfreeze_lora(self.diffusion_model)

            if hasattr(self.eeg_encoder, 'semantic_bridge') and self.eeg_encoder.semantic_bridge is not None:
                for param in self.eeg_encoder.semantic_bridge.fusion_gate.parameters():
                    param.requires_grad = True
                for param in self.eeg_encoder.semantic_bridge.semantic_projection.parameters():
                    param.requires_grad = True

            print_trainable_parameters(self.eeg_encoder, "EEG编码器")
            print_trainable_parameters(self.diffusion_model, "扩散模型")

            mem_info = estimate_memory_usage(self.eeg_encoder)
            logger.info(
                f"EEG编码器显存估计: 模型={mem_info['total_mb']:.1f}MB, "
                f"训练={mem_info['estimated_training_mb']:.1f}MB"
            )

        trainable_params = [
            p for p in self.eeg_encoder.parameters() if p.requires_grad
        ] + [
            p for p in self.diffusion_model.parameters() if p.requires_grad
        ]

        self.optimizer = optim.AdamW(
            trainable_params,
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
            conditioning, context_tokens = self.eeg_encoder.encode_for_generation(eeg)

            if hasattr(self.diffusion_model, "unet"):
                loss = self.diffusion_model.get_loss(
                    image, conditioning, context=context_tokens
                )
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
                    x_noisy, timesteps, conditioning, context=context_tokens
                )

                loss = nn.functional.mse_loss(model_output, noise)

            if (hasattr(self.eeg_encoder, 'semantic_bridge') and
                    self.eeg_encoder.semantic_bridge is not None and
                    self.contrastive_weight > 0):
                contrastive_loss = self.eeg_encoder.semantic_bridge.get_contrastive_loss(
                    eeg, conditioning.detach()
                )
                loss = loss + self.contrastive_weight * contrastive_loss
            
            if (self.use_advanced_optimization and 
                    self.rendering_optimizer is not None and
                    self.optimization_loss_weight > 0):
                with torch.no_grad():
                    generated = self.diffusion_model.sample(
                        conditioning,
                        batch_size=conditioning.shape[0],
                        device=self.device,
                        context=context_tokens
                    )
                opt_loss = self.rendering_optimizer.get_optimization_loss(
                    generated, image, is_video=False
                )
                loss = loss + self.optimization_loss_weight * opt_loss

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
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.eeg_encoder.parameters() if p.requires_grad] +
                    [p for p in self.diffusion_model.parameters() if p.requires_grad],
                    self.max_grad_norm
                )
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
            "history": self.history,
            "use_lora": self.use_lora
        }
        
        if self.rendering_optimizer is not None:
            checkpoint["rendering_optimizer_state_dict"] = self.rendering_optimizer.state_dict()

        checkpoint_path = self.output_dir / f"checkpoint_epoch_{self.epoch}.pt"
        torch.save(checkpoint, checkpoint_path)

        latest_path = self.output_dir / "checkpoint_latest.pt"
        torch.save(checkpoint, latest_path)

        if is_best:
            best_path = self.output_dir / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)

        if self.use_lora:
            lora_state = {
                "eeg_encoder_lora": get_lora_state_dict(self.eeg_encoder),
                "diffusion_lora": get_lora_state_dict(self.diffusion_model),
                "lora_config": {
                    "rank": self.lora_rank,
                    "alpha": self.lora_alpha,
                    "target_modules": self.lora_target_modules
                }
            }
            lora_path = self.output_dir / "lora_weights_latest.pt"
            torch.save(lora_state, lora_path)
            if is_best:
                lora_best_path = self.output_dir / "lora_weights_best.pt"
                torch.save(lora_state, lora_best_path)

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
        
        if "rendering_optimizer_state_dict" in checkpoint and self.rendering_optimizer is not None:
            self.rendering_optimizer.load_state_dict(checkpoint["rendering_optimizer_state_dict"])
            logger.info("已加载高级渲染优化器检查点")
    
    def _log_training_event(self, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] {message}\n"
        with open(self.training_log_path, "a", encoding="utf-8") as f:
            f.write(log_line)

    def fit(self):
        logger.info(f"开始训练: {self.epochs} 轮")
        logger.info(f"设备: {self.device}")
        logger.info(f"学习率: {self.learning_rate}")
        logger.info(f"批次大小: {self.batch_size}")
        logger.info("-" * 50)

        self._log_training_event(
            f"训练开始 | epochs={self.epochs}, lr={self.learning_rate}, "
            f"batch_size={self.batch_size}, device={self.device}"
        )

        progress_bar = TrainingProgressBar(total_epochs=self.epochs)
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

            current_lr = self.scheduler.get_last_lr()[0]
            progress_str = progress_bar.render(epoch + 1, train_loss, val_loss, current_lr)
            logger.info(progress_str)

            self._log_training_event(
                f"Epoch {epoch + 1}/{self.epochs} | "
                f"train_loss={train_loss:.6f} | "
                f"val_loss={val_loss:.6f} | "
                f"lr={current_lr:.2e} | "
                f"best={'Y' if is_best else 'N'}"
            )

        end_time = datetime.now()
        duration = end_time - start_time
        self._log_training_event(
            f"训练完成 | 总耗时={duration} | best_val_loss={self.best_val_loss:.6f}"
        )
        logger.info("")
        logger.info(f"训练完成，耗时: {duration}")
        logger.info(f"最佳验证损失: {self.best_val_loss:.4f}")
