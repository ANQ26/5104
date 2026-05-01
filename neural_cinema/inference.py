import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
import numpy as np
from PIL import Image
import json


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
        
        self._models_loaded = False
    
    def load_models(
        self,
        eeg_encoder: nn.Module,
        diffusion_model: nn.Module,
        video_generator: Optional[nn.Module] = None,
        checkpoint_path: Optional[str] = None
    ):
        self.eeg_encoder = eeg_encoder.to(self.device).eval()
        self.diffusion_model = diffusion_model.to(self.device).eval()
        
        if video_generator is not None:
            self.video_generator = video_generator.to(self.device).eval()
        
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
        return_sequences: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self._models_loaded or self.eeg_encoder is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        eeg = eeg.to(self.device)
        
        with torch.no_grad():
            conditioning, sequences = self.eeg_encoder(eeg, return_sequences=return_sequences)
        
        return conditioning, sequences
    
    def generate_image(
        self,
        conditioning: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        return_all_timesteps: bool = False
    ) -> torch.Tensor:
        if not self._models_loaded or self.diffusion_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        conditioning = conditioning.to(self.device)
        
        with torch.no_grad():
            image = self.diffusion_model.sample(
                conditioning,
                batch_size=conditioning.shape[0],
                device=self.device,
                generator=generator,
                return_all_timesteps=return_all_timesteps
            )
        
        return image
    
    def generate_image_from_eeg(
        self,
        eeg: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        save_output: bool = False,
        output_filename: Optional[str] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        conditioning, _ = self.encode_eeg(eeg)
        image = self.generate_image(conditioning, generator=generator)
        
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
            
            conditioning, _ = self.encode_eeg(batch_eeg)
            images = self.generate_image(conditioning, generator=generator)
            
            all_images.append(images)
        
        return torch.cat(all_images, dim=0)
    
    def generate_video(
        self,
        conditionings: torch.Tensor,
        num_frames: int = 16,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        if self.video_generator is None:
            return self._generate_video_from_images(conditionings, num_frames, generator)
        
        conditionings = conditionings.to(self.device)
        
        with torch.no_grad():
            video = self.video_generator.generate_video(
                conditionings,
                num_frames=num_frames,
                device=self.device,
                generator=generator
            )
        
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
            batch_frames = self.generate_image(batch_cond, generator=generator)
            frames.append(batch_frames)
        
        video_frames = torch.cat(frames, dim=0)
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
        
        print("Encoding EEG...")
        conditioning, sequences = self.encode_eeg(eeg, return_sequences=True)
        results["conditioning"] = conditioning
        results["sequences"] = sequences
        
        print("Generating image...")
        image = self.generate_image(conditioning, generator=generator)
        results["image"] = image
        
        if save_output:
            image_path = self._save_image(image)
            results["image_path"] = image_path
            print(f"Image saved to: {image_path}")
        
        if generate_video:
            print("Generating video...")
            video = self.generate_video(
                conditioning.unsqueeze(0),
                num_frames=num_frames,
                generator=generator
            )
            results["video"] = video
            
            if save_output:
                video_path = self.save_video(video)
                results["video_path"] = video_path
                print(f"Video saved to: {video_path}")
        
        return results
