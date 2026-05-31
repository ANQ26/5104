import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger("NeuralCinema")


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class PerceptualFeatureExtractor(nn.Module):
    def __init__(self, channels: int = 3, hidden_channels: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, hidden_channels, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.GELU(),
            ),
            nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, padding=1),
                nn.GELU(),
            ),
            nn.Sequential(
                nn.Conv2d(hidden_channels * 2, hidden_channels * 4, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden_channels * 4, hidden_channels * 4, kernel_size=3, padding=1),
                nn.GELU(),
            ),
        ])

    def forward(self, x: torch.Tensor):
        features = []
        h = x
        for layer in self.layers:
            h = layer(h)
            features.append(h)
        return features


class ImageRefinementModule(nn.Module):
    def __init__(
        self,
        channels: int = 3,
        hidden_channels: int = 64,
        num_blocks: int = 4
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU()
        )

        self.res_blocks = nn.Sequential(
            *[ResBlock(hidden_channels) for _ in range(num_blocks)]
        )

        self.texture_branch = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, dilation=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=4, dilation=4),
            nn.GELU()
        )

        self.sharpening_branch = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
        )

        self.lighting_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(16),
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 2, hidden_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * 3, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=3, padding=1)
        )

        self.refinement_scale = nn.Parameter(torch.tensor(0.1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        features = self.res_blocks(features)

        texture = self.texture_branch(features)
        sharpened = self.sharpening_branch(features)

        light_map = self.lighting_branch(features)
        light_map = F.interpolate(light_map, size=features.shape[2:], mode="bilinear", align_corners=False)
        lit_features = features * light_map

        combined = torch.cat([texture, sharpened, lit_features], dim=1)
        fused = self.fusion(combined)

        residual = self.decoder(fused)
        refined = x + self.refinement_scale * residual

        return refined


class TemporalRefinementModule(nn.Module):
    def __init__(self, channels: int = 3, hidden_channels: int = 32):
        super().__init__()

        self.temporal_conv = nn.Sequential(
            nn.Conv3d(channels, hidden_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
        )

        self.motion_aware_blend = nn.Sequential(
            nn.Conv3d(hidden_channels, hidden_channels // 2, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.GELU(),
            nn.Conv3d(hidden_channels // 2, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.Tanh()
        )

        self.consistency_gate = nn.Sequential(
            nn.Conv3d(channels, 1, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.Sigmoid()
        )

        self.scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = video.shape
        x = video.permute(0, 2, 1, 3, 4)

        features = self.temporal_conv(x)
        residual = self.motion_aware_blend(features)
        gate = self.consistency_gate(x)

        refined = x + self.scale * residual * gate
        return refined.permute(0, 2, 1, 3, 4)


class DreamRefiner(nn.Module):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()

        if config is None:
            config = {}

        rendering_config = config.get("model", {}).get("rendering", {})
        diffusion_config = config.get("model", {}).get("diffusion", {})

        channels = diffusion_config.get("channels", 3)
        hidden = rendering_config.get("refiner_hidden_channels", 64)
        num_blocks = rendering_config.get("refiner_num_blocks", 4)

        self.refiner = ImageRefinementModule(
            channels=channels,
            hidden_channels=hidden,
            num_blocks=num_blocks
        )

        self.temporal_refiner = TemporalRefinementModule(
            channels=channels,
            hidden_channels=hidden // 2
        )

        self.perceptual_extractor = PerceptualFeatureExtractor(
            channels=channels,
            hidden_channels=hidden
        )

        self.use_advanced_optimizer = rendering_config.get("advanced_optimization", False)
        self.advanced_optimizer = None

        self.enabled = rendering_config.get("refinement_enabled", True)

        params = sum(p.numel() for p in self.parameters())
        logger.info(f"DreamRefiner 初始化: {params:,} 参数, enabled={self.enabled}")

    def _get_advanced_optimizer(self):
        if self.advanced_optimizer is None and self.use_advanced_optimizer:
            from neural_cinema.generative.rendering_optimizer import AdvancedRenderingOptimizer
            self.advanced_optimizer = AdvancedRenderingOptimizer(
                {"model": {"rendering": self._get_rendering_config(), "diffusion": {"channels": 3}}}
            )
            if next(self.parameters()).is_cuda:
                self.advanced_optimizer = self.advanced_optimizer.to(next(self.parameters()).device)
        return self.advanced_optimizer

    def _get_rendering_config(self):
        return {
            "enable_deblur": True,
            "enable_denoise": True,
            "enable_antiflicker": True,
            "enable_lighting": True,
            "enable_texture": True,
        }

    @torch.no_grad()
    def refine(self, image: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return image
        return self.refiner(image)

    @torch.no_grad()
    def refine_video(self, video: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return video

        B, T, C, H, W = video.shape
        frames = []
        for t in range(T):
            frames.append(self.refiner(video[:, t]))
        refined = torch.stack(frames, dim=1)

        refined = self.temporal_refiner(refined)

        return refined

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.refiner(image)

    def get_refinement_loss(
        self,
        coarse_image: torch.Tensor,
        target_image: torch.Tensor
    ) -> torch.Tensor:
        refined = self.refiner(coarse_image)

        pixel_loss = F.l1_loss(refined, target_image)

        refined_fft = torch.fft.rfft2(refined, norm="ortho")
        target_fft = torch.fft.rfft2(target_image, norm="ortho")
        freq_loss = F.l1_loss(torch.abs(refined_fft), torch.abs(target_fft))

        edge_kernel = torch.tensor(
            [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
            dtype=refined.dtype, device=refined.device
        ).unsqueeze(0).unsqueeze(0).expand(refined.shape[1], 1, 3, 3)

        refined_edges = F.conv2d(refined, edge_kernel, padding=1, groups=refined.shape[1])
        target_edges = F.conv2d(target_image, edge_kernel, padding=1, groups=target_image.shape[1])
        edge_loss = F.l1_loss(refined_edges, target_edges)

        perceptual_loss = self._perceptual_loss(refined, target_image)

        return pixel_loss + 0.1 * freq_loss + 0.05 * edge_loss + 0.02 * perceptual_loss

    def _perceptual_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_feats = self.perceptual_extractor(pred)
        target_feats = self.perceptual_extractor(target)
        loss = sum(F.l1_loss(pf, tf) for pf, tf in zip(pred_feats, target_feats))
        return loss / len(pred_feats)
