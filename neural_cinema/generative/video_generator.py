import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, List
from einops import rearrange, repeat
import math
import logging

logger = logging.getLogger("NeuralCinema")


class TemporalSelfAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_frames: int,
        num_heads: int = 4,
        groups: int = 8
    ):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.num_frames = num_frames
        
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        
        self.scale = self.head_dim ** -0.5
        self.register_buffer("mask", self._build_causal_mask())
    
    def _build_causal_mask(self) -> torch.Tensor:
        mask = torch.ones(self.num_frames, self.num_frames)
        mask = torch.tril(mask)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n_frames = self.num_frames
        
        x = rearrange(x, "(b t) c h w -> b t c h w", t=n_frames)
        
        x_norm = self.norm(rearrange(x, "b t c h w -> (b t) c h w"))
        
        qkv = self.qkv(x_norm)
        qkv = rearrange(qkv, "(b t) (three c) h w -> b three t c (h w)", three=3, t=n_frames)
        qkv = rearrange(qkv, "b three t (heads head_dim) n -> b three t heads n head_dim", heads=self.num_heads)
        
        q, k, v = qkv.chunk(3, dim=1)
        q, k, v = q.squeeze(1), k.squeeze(1), v.squeeze(1)
        
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        
        attn = attn + self.mask[None, :, :, None, None]
        attn = attn.softmax(dim=-2)
        
        out = attn @ v
        out = rearrange(out, "b t heads n head_dim -> b t (heads head_dim) n")
        out = rearrange(out, "b t c (h w) -> (b t) c h w", h=h, w=w)
        
        out = self.proj(out)
        
        return rearrange(x, "b t c h w -> (b t) c h w") + out


class TemporalResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        num_frames: int,
        groups: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.spatial_block1 = nn.Sequential(
            nn.GroupNorm(groups, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.temporal_block1 = nn.Sequential(
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        )
        
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.spatial_block2 = nn.Sequential(
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.temporal_block2 = nn.Sequential(
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        )
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
        
        self.num_frames = num_frames
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor
    ) -> torch.Tensor:
        h = self.spatial_block1(x)
        
        h_3d = rearrange(h, "(b t) c h w -> b c t h w", t=self.num_frames)
        h_temporal = self.temporal_block1(h_3d)
        h = rearrange(h_temporal, "b c t h w -> (b t) c h w")
        
        time_emb = self.time_proj(time_emb)
        time_emb = repeat(time_emb, "b c -> (b t) c h w", t=self.num_frames, h=h.shape[-2], w=h.shape[-1])
        h = h + time_emb[:, :, :h.shape[-2], :h.shape[-1]]
        
        h = self.spatial_block2(h)
        
        h_3d = rearrange(h, "(b t) c h w -> b c t h w", t=self.num_frames)
        h_temporal = self.temporal_block2(h_3d)
        h = rearrange(h_temporal, "b c t h w -> (b t) c h w")
        
        return h + self.residual_conv(x)


class TemporalUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions: Tuple[int, ...] = (16, 8),
        channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
        num_heads: int = 4,
        groups: int = 8,
        dropout: float = 0.1,
        num_frames: int = 16,
        with_conditioning: bool = True,
        conditioning_dim: int = 512
    ):
        super().__init__()
        
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.channel_mult = channel_mult
        self.num_frames = num_frames
        self.with_conditioning = with_conditioning
        
        time_emb_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(model_channels),
            nn.Linear(model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        if with_conditioning:
            self.cond_mlp = nn.Sequential(
                nn.Linear(conditioning_dim, time_emb_dim),
                nn.SiLU(),
                nn.Linear(time_emb_dim, time_emb_dim)
            )
        
        self.input_conv = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        
        self.down_blocks = nn.ModuleList([])
        current_channels = model_channels
        
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    TemporalResidualBlock(
                        current_channels,
                        model_channels * mult,
                        time_emb_dim,
                        num_frames,
                        groups,
                        dropout
                    )
                ]
                current_channels = model_channels * mult
                
                resolution = 256 // (2 ** level)
                if resolution in attention_resolutions:
                    layers.extend([
                        AttentionBlock(current_channels, num_heads, groups),
                        TemporalSelfAttention(current_channels, num_frames, num_heads, groups)
                    ])
                
                self.down_blocks.append(nn.ModuleList(layers))
            
            if level != len(channel_mult) - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(current_channels)]))
        
        self.middle_blocks = nn.ModuleList([
            TemporalResidualBlock(current_channels, current_channels, time_emb_dim, num_frames, groups, dropout),
            AttentionBlock(current_channels, num_heads, groups),
            TemporalSelfAttention(current_channels, num_frames, num_heads, groups),
            TemporalResidualBlock(current_channels, current_channels, time_emb_dim, num_frames, groups, dropout)
        ])
        
        self.up_blocks = nn.ModuleList([])
        
        for level, mult in reversed(list(enumerate(channel_mult))):
            actual_level = len(channel_mult) - 1 - level
            
            for _ in range(num_res_blocks + 1):
                layers = [
                    TemporalResidualBlock(
                        current_channels + (model_channels * mult if _ < num_res_blocks else current_channels),
                        model_channels * mult,
                        time_emb_dim,
                        num_frames,
                        groups,
                        dropout
                    )
                ]
                current_channels = model_channels * mult
                
                resolution = 256 // (2 ** actual_level)
                if resolution in attention_resolutions:
                    layers.extend([
                        AttentionBlock(current_channels, num_heads, groups),
                        TemporalSelfAttention(current_channels, num_frames, num_heads, groups)
                    ])
                
                self.up_blocks.append(nn.ModuleList(layers))
            
            if actual_level > 0:
                self.up_blocks.append(nn.ModuleList([Upsample(current_channels)]))
        
        self.output_norm = nn.GroupNorm(groups, current_channels)
        self.output_conv = nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        conditioning: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = x.shape[0] // self.num_frames
        
        t = self.time_mlp(timesteps)
        if conditioning is not None:
            cond_emb = self.cond_mlp(conditioning)
            t = t + cond_emb
        
        h = self.input_conv(x)
        skips = [h]
        
        for blocks in self.down_blocks:
            for block in blocks:
                if isinstance(block, TemporalResidualBlock):
                    h = block(h, t)
                    skips.append(h)
                elif isinstance(block, (AttentionBlock, TemporalSelfAttention)):
                    h = block(h)
                elif isinstance(block, Downsample):
                    h = block(h)
                    skips.append(h)
        
        for block in self.middle_blocks:
            if isinstance(block, TemporalResidualBlock):
                h = block(h, t)
            elif isinstance(block, (AttentionBlock, TemporalSelfAttention)):
                h = block(h)
        
        for blocks in self.up_blocks:
            for block in blocks:
                if isinstance(block, TemporalResidualBlock):
                    if skips:
                        skip = skips.pop()
                        h = torch.cat([h, skip], dim=1)
                    h = block(h, t)
                elif isinstance(block, (AttentionBlock, TemporalSelfAttention)):
                    h = block(h)
                elif isinstance(block, Upsample):
                    h = block(h)
        
        h = self.output_norm(h)
        h = F.silu(h)
        h = self.output_conv(h)
        
        return h


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=time.device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm)
        qkv = rearrange(qkv, "b (three c) h w -> b three c (h w)", three=3)
        qkv = rearrange(qkv, "b three (heads head_dim) n -> b three heads n head_dim", heads=self.num_heads)
        
        q, k, v = qkv.chunk(3, dim=1)
        q, k, v = q.squeeze(1), k.squeeze(1), v.squeeze(1)
        
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        
        out = attn @ v
        out = rearrange(out, "b heads n head_dim -> b (heads head_dim) n")
        out = rearrange(out, "b c (h w) -> b c h w", h=h, w=w)
        
        out = self.proj(out)
        
        return x + out


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class MotionCompensationModule(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.flow_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, 2, kernel_size=3, padding=1),
            nn.Tanh()
        )
        self.blend_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([current, previous], dim=1)
        flow = self.flow_net(pair)
        warped = self._warp(previous, flow)
        blend_input = torch.cat([current, warped], dim=1)
        blend_weight = self.blend_net(blend_input)
        return current * blend_weight + warped * (1 - blend_weight)

    def _warp(self, x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij"
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        flow_permuted = flow.permute(0, 2, 3, 1)
        new_grid = grid + flow_permuted * 0.1
        warped = F.grid_sample(x, new_grid, mode="bilinear", padding_mode="border", align_corners=True)
        return warped


class VideoGenerator(nn.Module):
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__()

        if config is None:
            config = {}

        self.config = config

        inference_config = config.get("inference", {})
        diffusion_config = config.get("model", {}).get("diffusion", {})
        rendering_config = config.get("model", {}).get("rendering", {})

        self.image_size = diffusion_config.get("image_size", 256)
        self.channels = diffusion_config.get("channels", 3)
        self.fps = inference_config.get("fps", 24)
        self.num_frames = 16

        self.temporal_coherence_weight = rendering_config.get("temporal_coherence_weight", 0.05)
        self.use_motion_compensation = rendering_config.get("motion_compensation", False)

        self.scheduler = DiffusionScheduler(
            timesteps=diffusion_config.get("timesteps", 1000),
            beta_start=diffusion_config.get("beta_start", 0.0001),
            beta_end=diffusion_config.get("beta_end", 0.02),
            schedule=diffusion_config.get("schedule", "linear")
        )

        model_channels = 128
        self.unet = TemporalUNet(
            in_channels=self.channels,
            out_channels=self.channels,
            model_channels=model_channels,
            num_res_blocks=2,
            attention_resolutions=(16, 8),
            channel_mult=(1, 2, 4, 8),
            num_heads=4,
            num_frames=self.num_frames,
            with_conditioning=True,
            conditioning_dim=512
        )

        if self.use_motion_compensation:
            self.motion_comp = MotionCompensationModule(self.channels)
            logger.info("VideoGenerator: 已启用运动补偿模块")
        else:
            self.motion_comp = None

        if self.temporal_coherence_weight > 0:
            logger.info(
                f"VideoGenerator: 已启用时序一致性损失 (权重={self.temporal_coherence_weight})"
            )
    
    def get_loss(
        self,
        video_frames: torch.Tensor,
        conditioning: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, num_frames, c, h, w = video_frames.shape

        x_start = rearrange(video_frames, "b t c h w -> (b t) c h w")

        if noise is None:
            noise = torch.randn_like(x_start)

        timesteps = torch.randint(
            0, self.scheduler.timesteps, (batch_size,), device=x_start.device
        )
        timesteps = repeat(timesteps, "b -> (b t)", t=num_frames)

        x_noisy, noise = self.scheduler.add_noise(x_start, noise, timesteps)

        model_output = self.unet(x_noisy, timesteps, conditioning)

        mse_loss = F.mse_loss(model_output, noise)

        loss = mse_loss

        if self.temporal_coherence_weight > 0:
            pred_frames = rearrange(model_output, "(b t) c h w -> b t c h w", t=num_frames)
            temporal_loss = self._temporal_coherence_loss(pred_frames)
            loss = loss + self.temporal_coherence_weight * temporal_loss

        return loss

    def _temporal_coherence_loss(self, frames: torch.Tensor) -> torch.Tensor:
        frame_diffs = frames[:, 1:] - frames[:, :-1]
        smoothness_loss = torch.mean(torch.abs(frame_diffs))

        if frames.shape[1] >= 3:
            second_order_diff = frames[:, 2:] - 2 * frames[:, 1:-1] + frames[:, :-2]
            acceleration_loss = torch.mean(torch.abs(second_order_diff))
            return smoothness_loss + 0.5 * acceleration_loss

        return smoothness_loss
    
    @torch.no_grad()
    def generate_video(
        self,
        conditioning: torch.Tensor,
        num_frames: Optional[int] = None,
        device: Optional[torch.device] = None,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        if num_frames is None:
            num_frames = self.num_frames

        if device is None:
            device = conditioning.device

        self.scheduler.to(device)

        batch_size = conditioning.shape[0]
        image_shape = (
            batch_size * num_frames,
            self.channels,
            self.image_size,
            self.image_size
        )

        img = torch.randn(image_shape, device=device, generator=generator)

        for i in reversed(range(0, self.scheduler.timesteps)):
            timesteps = torch.full(
                (batch_size * num_frames,), i, device=device, dtype=torch.long
            )

            model_output = self.unet(img, timesteps, conditioning)

            img = self.scheduler.step(model_output, i, img, predict_epsilon=True, generator=generator)

        video = rearrange(img, "(b t) c h w -> b t c h w", t=num_frames)

        if self.motion_comp is not None:
            video = self._apply_motion_compensation(video)

        return video

    def _apply_motion_compensation(self, video: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = video.shape
        compensated = [video[:, 0]]

        for t in range(1, T):
            current = video[:, t]
            previous = compensated[-1]
            refined = self.motion_comp(current, previous)
            compensated.append(refined)

        return torch.stack(compensated, dim=1)
    
    @torch.no_grad()
    def generate_long_video(
        self,
        conditionings: torch.Tensor,
        overlap_frames: int = 4,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        num_segments = conditionings.shape[0]
        all_frames = []
        
        for i in range(num_segments):
            conditioning = conditionings[i:i+1]
            segment = self.generate_video(conditioning, device=device)
            
            if i == 0:
                all_frames.append(segment[0])
            else:
                segment_frames = segment[0]
                
                if overlap_frames > 0:
                    prev_last = all_frames[-1][-overlap_frames:]
                    curr_first = segment_frames[:overlap_frames]
                    
                    alpha = torch.linspace(0, 1, overlap_frames, device=device)
                    alpha = alpha[:, None, None, None]
                    
                    blended = (1 - alpha) * prev_last + alpha * curr_first
                    
                    all_frames[-1] = torch.cat([
                        all_frames[-1][:-overlap_frames],
                        blended
                    ], dim=0)
                    
                    segment_frames = segment_frames[overlap_frames:]
                
                all_frames.append(segment_frames)
        
        return torch.cat(all_frames, dim=0)
