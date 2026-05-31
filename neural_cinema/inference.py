import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
import numpy as np
from PIL import Image
import json
import logging

logger = logging.getLogger("NeuralCinema")


class InferenceEngine:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None
    ):
        self.config = config or {}

        inference_config = self.config.get("inference", {})
        model_config = self.config.get("model", {})

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.image_size = model_config.get("diffusion", {}).get("image_size", 256)
        self.output_dir = Path(inference_config.get("output_dir", "./outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.eeg_encoder: Optional[nn.Module] = None
        self.diffusion_model: Optional[nn.Module] = None
        self.video_generator: Optional[nn.Module] = None
        self.refiner: Optional[nn.Module] = None
        self.rendering_optimizer: Optional[nn.Module] = None

        self._models_loaded = False

        rendering_config = model_config.get("rendering", {})
        self.use_refiner = rendering_config.get("refinement_enabled", True)
        self.use_advanced_optimization = rendering_config.get("advanced_optimization", True)

    def load_models(
        self,
        eeg_encoder: nn.Module,
        diffusion_model: nn.Module,
        video_generator: Optional[nn.Module] = None,
        checkpoint_path: Optional[str] = None,
        refiner: Optional[nn.Module] = None,
        rendering_optimizer: Optional[nn.Module] = None
    ):
        self.eeg_encoder = eeg_encoder.to(self.device).eval()
        self.diffusion_model = diffusion_model.to(self.device).eval()

        if video_generator is not None:
            self.video_generator = video_generator.to(self.device).eval()

        if refiner is not None:
            self.refiner = refiner.to(self.device).eval()
        elif self.use_refiner:
            from neural_cinema.generative.refiner import DreamRefiner
            self.refiner = DreamRefiner(self.config).to(self.device).eval()

        if rendering_optimizer is not None:
            self.rendering_optimizer = rendering_optimizer.to(self.device).eval()
        elif self.use_advanced_optimization:
            from neural_cinema.generative.rendering_optimizer import AdvancedRenderingOptimizer
            self.rendering_optimizer = AdvancedRenderingOptimizer(self.config).to(self.device).eval()

        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

        self._models_loaded = True

    def _load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if "eeg_encoder_state_dict" in checkpoint:
            self.eeg_encoder.load_state_dict(checkpoint["eeg_encoder_state_dict"])

        if "diffusion_state_dict" in checkpoint:
            self.diffusion_model.load_state_dict(checkpoint["diffusion_state_dict"])

    def encode_eeg(
        self,
        eeg: torch.Tensor,
        return_context: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self._models_loaded or self.eeg_encoder is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        eeg = eeg.to(self.device)

        with torch.no_grad():
            if return_context and hasattr(self.eeg_encoder, 'encode_for_generation'):
                conditioning, context_tokens = self.eeg_encoder.encode_for_generation(eeg)
                return conditioning, None, context_tokens
            else:
                conditioning, sequences = self.eeg_encoder(eeg, return_sequences=True)
                return conditioning, sequences, None

    def generate_image(
        self,
        conditioning: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        return_all_timesteps: bool = False,
        context: Optional[torch.Tensor] = None,
        apply_refinement: bool = True,
        apply_advanced_optimization: bool = True
    ) -> torch.Tensor:
        if not self._models_loaded or self.diffusion_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        conditioning = conditioning.to(self.device)
        if context is not None:
            context = context.to(self.device)

        with torch.no_grad():
            image = self.diffusion_model.sample(
                conditioning,
                batch_size=conditioning.shape[0],
                device=self.device,
                generator=generator,
                return_all_timesteps=return_all_timesteps,
                context=context
            )

            if apply_refinement and self.refiner is not None and not return_all_timesteps:
                image = self.refiner.refine(image)

            if apply_advanced_optimization and self.rendering_optimizer is not None and not return_all_timesteps:
                image = self.rendering_optimizer.optimize_image(image)

        return image

    def generate_image_from_eeg(
        self,
        eeg: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        save_output: bool = False,
        output_filename: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        conditioning, _, context_tokens = self.encode_eeg(eeg, return_context=True)
        image = self.generate_image(
            conditioning, generator=generator, context=context_tokens
        )

        if save_output:
            self._save_image(image, output_filename)

        return image, conditioning

    def generate_batch_images(
        self,
        eegs: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        batch_size: int = 4
    ) -> torch.Tensor:
        if not self._models_loaded or self.eeg_encoder is None or self.diffusion_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        n_samples = eegs.shape[0]
        all_images = []

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            batch_eeg = eegs[start_idx:end_idx].to(self.device)

            conditioning, _, context_tokens = self.encode_eeg(batch_eeg, return_context=True)
            images = self.generate_image(
                conditioning, generator=generator, context=context_tokens
            )

            all_images.append(images)

        return torch.cat(all_images, dim=0)

    def generate_video(
        self,
        conditionings: torch.Tensor,
        num_frames: int = 16,
        generator: Optional[torch.Generator] = None,
        apply_advanced_optimization: bool = True
    ) -> torch.Tensor:
        if self.video_generator is None:
            video = self._generate_video_from_images(conditionings, num_frames, generator)
        else:
            conditionings = conditionings.to(self.device)

            with torch.no_grad():
                video = self.video_generator.generate_video(
                    conditionings,
                    num_frames=num_frames,
                    device=self.device,
                    generator=generator
                )

        if apply_advanced_optimization and self.rendering_optimizer is not None:
            with torch.no_grad():
                video = self.rendering_optimizer.optimize_video(video)

        if self.refiner is not None and hasattr(self.refiner, 'refine_video'):
            with torch.no_grad():
                video = self.refiner.refine_video(video)

        return video

    def _generate_video_from_images(
        self,
        conditionings: torch.Tensor,
        num_frames: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        batch_size = conditionings.shape[0]

        interpolated_conditionings = []
        for i in range(batch_size):
            cond = conditionings[i]
            next_cond = conditionings[min(i + 1, batch_size - 1)]

            for t in np.linspace(0, 1, num_frames // batch_size):
                interpolated = cond * (1 - t) + next_cond * t
                interpolated_conditionings.append(interpolated)

        interpolated_conditionings = torch.stack(interpolated_conditionings)

        frames = []
        for i in range(0, interpolated_conditionings.shape[0], 4):
            batch_cond = interpolated_conditionings[i:i+4]
            batch_frames = self.generate_image(
                batch_cond, generator=generator, apply_refinement=False, apply_advanced_optimization=False
            )
            frames.append(batch_frames)

        video_frames = torch.cat(frames, dim=0)

        if self.refiner is not None:
            with torch.no_grad():
                video_frames = self.refiner.refine(video_frames)

        video_frames = video_frames.unsqueeze(0)

        return video_frames

    def _save_image(
        self,
        image_tensor: torch.Tensor,
        filename: Optional[str] = None
    ) -> str:
        image = (image_tensor.cpu().numpy() + 1) / 2
        image = np.clip(image, 0, 1)
        image = (image * 255).astype(np.uint8)

        if image.ndim == 4:
            image = image[0]

        if image.shape[0] == 3:
            image = image.transpose(1, 2, 0)

        pil_image = Image.fromarray(image)

        if filename is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dream_image_{timestamp}.png"

        output_path = self.output_dir / filename
        pil_image.save(output_path)

        return str(output_path)

    def save_video(
        self,
        video_tensor: torch.Tensor,
        filename: Optional[str] = None,
        fps: int = 24
    ) -> str:
        video = (video_tensor.cpu().numpy() + 1) / 2
        video = np.clip(video, 0, 1)
        video = (video * 255).astype(np.uint8)

        if video.ndim == 5:
            video = video[0]

        if video.shape[1] == 3:
            video = video.transpose(0, 2, 3, 1)

        if filename is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"dream_video_{timestamp}.mp4"

        output_path = self.output_dir / filename

        try:
            import cv2

            height, width = video.shape[1], video.shape[2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

            for frame in video:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(frame_bgr)

            writer.release()

        except ImportError:
            frames_dir = self.output_dir / filename.replace(".mp4", "_frames")
            frames_dir.mkdir(parents=True, exist_ok=True)

            for i, frame in enumerate(video):
                pil_image = Image.fromarray(frame)
                pil_image.save(frames_dir / f"frame_{i:04d}.png")

            output_path = frames_dir

        return str(output_path)

    def run_pipeline(
        self,
        eeg: torch.Tensor,
        generate_video: bool = False,
        num_frames: int = 16,
        save_output: bool = True,
        generator: Optional[torch.Generator] = None
    ) -> Dict[str, Any]:
        results = {}

        logger.info("编码脑电信号 → 语义特征...")
        if hasattr(self.eeg_encoder, 'semantic_bridge') and self.eeg_encoder.semantic_bridge is not None:
            logger.info("  使用预训练 Transformer 大模型进行语义提取")
            logger.info("  提取维度: 全局语义 + 节律特征 + 情绪状态 + 梦境意图")
        conditioning, sequences, context_tokens = self.encode_eeg(
            eeg, return_context=True
        )
        results["conditioning"] = conditioning
        results["sequences"] = sequences
        results["context_tokens"] = context_tokens
        logger.info(f"  语义条件向量: shape={conditioning.shape}")
        if context_tokens is not None:
            logger.info(f"  上下文token: shape={context_tokens.shape}")

        logger.info("生成梦境图像...")
        image = self.generate_image(
            conditioning, generator=generator, context=context_tokens
        )
        results["image"] = image

        if self.refiner is not None:
            logger.info("  已应用: 图像精炼 (纹理增强+光影重建+锐化)")
        if self.rendering_optimizer is not None:
            logger.info("  已应用: 高级渲染优化 (去模糊+去噪+纹理增强+光照归一化)")

        if save_output:
            image_path = self._save_image(image)
            results["image_path"] = image_path
            logger.info(f"图像已保存: {image_path}")

        if generate_video:
            logger.info("生成梦境视频...")
            video = self.generate_video(
                conditioning.unsqueeze(0),
                num_frames=num_frames,
                generator=generator
            )
            results["video"] = video
            logger.info(f"  视频形状: {video.shape}")
            if self.rendering_optimizer is not None:
                logger.info("  已应用: 渲染优化 (帧级去模糊+去噪+光影+纹理)")
                logger.info("  已应用: 时序防闪烁 (光流对齐+时域滤波)")
            if self.refiner is not None:
                logger.info("  已应用: 时序精炼 (3D卷积平滑+运动感知融合)")

            if save_output:
                video_path = self.save_video(video)
                results["video_path"] = video_path
                logger.info(f"视频已保存: {video_path}")

        return results
