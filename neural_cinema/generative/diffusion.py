import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, List
from abc import ABC, abstractmethod
from einops import rearrange
import math
import logging

logger = logging.getLogger("NeuralCinema")


class DiffusionScheduler:
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        schedule: str = "linear"
    ):
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.schedule = schedule
        
        self.betas = self._get_beta_schedule()
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
    
    def _get_beta_schedule(self) -> torch.Tensor:
        if self.schedule == "linear":
            return torch.linspace(self.beta_start, self.beta_end, self.timesteps)
        elif self.schedule == "cosine":
            return self._cosine_beta_schedule()
        elif self.schedule == "quadratic":
            return torch.linspace(self.beta_start ** 0.5, self.beta_end ** 0.5, self.timesteps) ** 2
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")
    
    def _cosine_beta_schedule(self, s: float = 0.008) -> torch.Tensor:
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps)
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def to(self, device: torch.device) -> "DiffusionScheduler":
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, torch.Tensor):
                setattr(self, attr_name, attr.to(device))
        return self
    
    def add_noise(
        self,
        x_start: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape
        )
        
        x_noisy = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        
        return x_noisy, noise
    
    def _extract(
        self,
        a: torch.Tensor,
        t: torch.Tensor,
        x_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        b = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))
    
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        x: torch.Tensor,
        predict_epsilon: bool = True,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        t = torch.tensor([timestep], device=x.device)
        
        if predict_epsilon:
            pred_xstart = (
                self._extract(self.sqrt_alphas_cumprod, t, x.shape) * x - 
                self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * model_output
            ) / self._extract(self.sqrt_alphas_cumprod, t, x.shape)
        else:
            pred_xstart = model_output
        
        pred_xstart = torch.clamp(pred_xstart, -1.0, 1.0)
        
        model_mean = (
            self._extract(self.posterior_mean_coef1, t, x.shape) * pred_xstart +
            self._extract(self.posterior_mean_coef2, t, x.shape) * x
        )
        
        model_log_variance = self._extract(self.posterior_log_variance_clipped, t, x.shape)
        
        noise = torch.randn(x.shape, generator=generator, device=x.device) if timestep > 0 else 0
        
        pred_prev_sample = model_mean + torch.exp(0.5 * model_log_variance) * noise
        
        return pred_prev_sample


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


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        groups: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(groups, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor
    ) -> torch.Tensor:
        h = self.block1(x)
        
        time_emb = self.time_proj(time_emb)[:, :, None, None]
        h = h + time_emb
        
        h = self.block2(h)
        
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        groups: int = 8
    ):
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


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        attn = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn_map = torch.cat([avg_out, max_out], dim=1)
        attn_map = self.sigmoid(self.conv(attn_map))
        return x * attn_map


class DetailEnhancementBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size=7)
        self.detail_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended = self.channel_attn(x)
        attended = self.spatial_attn(attended)
        detail = self.detail_conv(attended)
        gate_weight = self.gate(x).unsqueeze(-1).unsqueeze(-1)
        return x + gate_weight * detail


class SemanticCrossAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        context_dim: int = 512,
        num_heads: int = 4,
        groups: int = 8
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.GroupNorm(groups, channels)
        self.to_q = nn.Conv2d(channels, channels, kernel_size=1)
        self.to_k = nn.Linear(context_dim, channels)
        self.to_v = nn.Linear(context_dim, channels)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        x_norm = self.norm(x)
        q = self.to_q(x_norm)
        q = rearrange(q, "b (heads d) h w -> b heads (h w) d", heads=self.num_heads)

        k = self.to_k(context)
        v = self.to_v(context)
        k = rearrange(k, "b n (heads d) -> b heads n d", heads=self.num_heads)
        v = rearrange(v, "b n (heads d) -> b heads n d", heads=self.num_heads)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = rearrange(out, "b heads (h w) d -> b (heads d) h w", h=h, w=w)
        out = self.proj(out)

        return x + out


class UNet(nn.Module):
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
        with_conditioning: bool = True,
        conditioning_dim: int = 512,
        detail_enhancement: bool = False,
        context_dim: int = 512,
        use_cross_attention: bool = False
    ):
        super().__init__()

        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.channel_mult = channel_mult
        self.with_conditioning = with_conditioning
        self.detail_enhancement = detail_enhancement
        self.use_cross_attention = use_cross_attention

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
        self.down_cross_attns = nn.ModuleList([])
        current_channels = model_channels

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResidualBlock(
                        current_channels,
                        model_channels * mult,
                        time_emb_dim,
                        groups,
                        dropout
                    )
                ]
                current_channels = model_channels * mult

                resolution = 256 // (2 ** level)
                if resolution in attention_resolutions:
                    layers.append(
                        AttentionBlock(current_channels, num_heads, groups)
                    )

                self.down_blocks.append(nn.ModuleList(layers))

                if use_cross_attention and resolution in attention_resolutions:
                    self.down_cross_attns.append(
                        SemanticCrossAttention(current_channels, context_dim, num_heads, groups)
                    )
                else:
                    self.down_cross_attns.append(None)

            if level != len(channel_mult) - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(current_channels)]))
                self.down_cross_attns.append(None)

        self.middle_blocks = nn.ModuleList([
            ResidualBlock(current_channels, current_channels, time_emb_dim, groups, dropout),
            AttentionBlock(current_channels, num_heads, groups),
            ResidualBlock(current_channels, current_channels, time_emb_dim, groups, dropout)
        ])

        if use_cross_attention:
            self.middle_cross_attn = SemanticCrossAttention(
                current_channels, context_dim, num_heads, groups
            )
        else:
            self.middle_cross_attn = None

        self.up_blocks = nn.ModuleList([])
        self.up_cross_attns = nn.ModuleList([])

        for level, mult in reversed(list(enumerate(channel_mult))):
            actual_level = len(channel_mult) - 1 - level

            for _ in range(num_res_blocks + 1):
                layers = [
                    ResidualBlock(
                        current_channels + (model_channels * mult if _ < num_res_blocks else current_channels),
                        model_channels * mult,
                        time_emb_dim,
                        groups,
                        dropout
                    )
                ]
                current_channels = model_channels * mult

                resolution = 256 // (2 ** actual_level)
                if resolution in attention_resolutions:
                    layers.append(
                        AttentionBlock(current_channels, num_heads, groups)
                    )

                self.up_blocks.append(nn.ModuleList(layers))

                if use_cross_attention and resolution in attention_resolutions:
                    self.up_cross_attns.append(
                        SemanticCrossAttention(current_channels, context_dim, num_heads, groups)
                    )
                else:
                    self.up_cross_attns.append(None)

            if actual_level > 0:
                self.up_blocks.append(nn.ModuleList([Upsample(current_channels)]))
                self.up_cross_attns.append(None)

        self.output_norm = nn.GroupNorm(groups, current_channels)
        self.output_conv = nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1)

        if detail_enhancement:
            self.detail_blocks = nn.ModuleList([
                DetailEnhancementBlock(current_channels),
                DetailEnhancementBlock(current_channels)
            ])
        else:
            self.detail_blocks = None

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        conditioning: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        t = self.time_mlp(timesteps)

        if self.with_conditioning and conditioning is not None:
            cond_emb = self.cond_mlp(conditioning)
            t = t + cond_emb

        h = self.input_conv(x)

        skips = [h]

        for i, blocks in enumerate(self.down_blocks):
            for block in blocks:
                if isinstance(block, ResidualBlock):
                    h = block(h, t)
                    skips.append(h)
                elif isinstance(block, AttentionBlock):
                    h = block(h)
                elif isinstance(block, Downsample):
                    h = block(h)
                    skips.append(h)

            if (self.use_cross_attention and context is not None
                    and i < len(self.down_cross_attns)
                    and self.down_cross_attns[i] is not None):
                h = self.down_cross_attns[i](h, context)

        for block in self.middle_blocks:
            if isinstance(block, ResidualBlock):
                h = block(h, t)
            elif isinstance(block, AttentionBlock):
                h = block(h)

        if self.middle_cross_attn is not None and context is not None:
            h = self.middle_cross_attn(h, context)

        for i, blocks in enumerate(self.up_blocks):
            for block in blocks:
                if isinstance(block, ResidualBlock):
                    if skips:
                        skip = skips.pop()
                        h = torch.cat([h, skip], dim=1)
                    h = block(h, t)
                elif isinstance(block, AttentionBlock):
                    h = block(h)
                elif isinstance(block, Upsample):
                    h = block(h)

            if (self.use_cross_attention and context is not None
                    and i < len(self.up_cross_attns)
                    and self.up_cross_attns[i] is not None):
                h = self.up_cross_attns[i](h, context)

        if self.detail_blocks is not None:
            for detail_block in self.detail_blocks:
                h = detail_block(h)

        h = self.output_norm(h)
        h = F.silu(h)
        h = self.output_conv(h)

        return h


class DreamDiffuser(nn.Module):
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__()

        if config is None:
            config = {}

        self.config = config

        diffusion_config = config.get("model", {}).get("diffusion", {})
        rendering_config = config.get("model", {}).get("rendering", {})
        bridge_config = config.get("model", {}).get("pretrained_bridge", {})

        self.image_size = diffusion_config.get("image_size", 256)
        self.channels = diffusion_config.get("channels", 3)
        self.timesteps = diffusion_config.get("timesteps", 1000)

        self.freq_loss_weight = rendering_config.get("freq_loss_weight", 0.1)
        self.use_detail_enhancement = rendering_config.get("detail_attention", False)
        self.use_cross_attention = bridge_config.get("enabled", False)
        context_dim = bridge_config.get("output_dim", 512)

        self.scheduler = DiffusionScheduler(
            timesteps=self.timesteps,
            beta_start=diffusion_config.get("beta_start", 0.0001),
            beta_end=diffusion_config.get("beta_end", 0.02),
            schedule=diffusion_config.get("schedule", "linear")
        )

        self.unet = UNet(
            in_channels=self.channels,
            out_channels=self.channels,
            model_channels=128,
            num_res_blocks=2,
            attention_resolutions=(16, 8),
            channel_mult=(1, 2, 4, 8),
            num_heads=4,
            with_conditioning=True,
            conditioning_dim=512,
            detail_enhancement=self.use_detail_enhancement,
            context_dim=context_dim,
            use_cross_attention=self.use_cross_attention
        )

        if self.use_cross_attention:
            logger.info("DreamDiffuser: 已启用语义交叉注意力条件注入")
        if self.use_detail_enhancement:
            logger.info("DreamDiffuser: 已启用细节增强注意力模块")
        if self.freq_loss_weight > 0:
            logger.info(f"DreamDiffuser: 已启用频率感知损失 (权重={self.freq_loss_weight})")
    
    def get_loss(
        self,
        x_start: torch.Tensor,
        conditioning: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)

        batch_size = x_start.shape[0]
        timesteps = torch.randint(
            0, self.timesteps, (batch_size,), device=x_start.device
        )

        x_noisy, noise = self.scheduler.add_noise(x_start, noise, timesteps)

        model_output = self.unet(x_noisy, timesteps, conditioning, context=context)

        mse_loss = F.mse_loss(model_output, noise)

        if self.freq_loss_weight > 0:
            freq_loss = self._frequency_loss(model_output, noise)
            loss = mse_loss + self.freq_loss_weight * freq_loss
        else:
            loss = mse_loss

        return loss

    def _frequency_loss(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred_fft = torch.fft.rfft2(predicted, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")

        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        h, w = pred_mag.shape[-2], pred_mag.shape[-1]
        high_freq_mask = torch.ones_like(pred_mag)
        cutoff_h = h // 4
        cutoff_w = w // 4
        high_freq_mask[:, :, :cutoff_h, :cutoff_w] = 0.0

        freq_loss = F.l1_loss(
            pred_mag * high_freq_mask,
            target_mag * high_freq_mask
        )
        return freq_loss
    
    @torch.no_grad()
    def sample(
        self,
        conditioning: torch.Tensor,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        generator: Optional[torch.Generator] = None,
        return_all_timesteps: bool = False,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if device is None:
            device = conditioning.device

        self.scheduler.to(device)

        image_shape = (
            batch_size,
            self.channels,
            self.image_size,
            self.image_size
        )

        img = torch.randn(image_shape, device=device, generator=generator)

        all_images = [img]

        for i in reversed(range(0, self.timesteps)):
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)

            model_output = self.unet(img, timesteps, conditioning, context=context)

            img = self.scheduler.step(model_output, i, img, predict_epsilon=True, generator=generator)

            if return_all_timesteps:
                all_images.append(img)

        if return_all_timesteps:
            return torch.stack(all_images)
        return img

    @torch.no_grad()
    def sample_batch(
        self,
        conditionings: torch.Tensor,
        device: Optional[torch.device] = None,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = conditionings.shape[0]
        images = []

        for i in range(batch_size):
            cond_i = conditionings[i:i+1]
            ctx_i = context[i:i+1] if context is not None else None
            img = self.sample(cond_i, batch_size=1, device=device, context=ctx_i)
            images.append(img)

        return torch.cat(images, dim=0)
