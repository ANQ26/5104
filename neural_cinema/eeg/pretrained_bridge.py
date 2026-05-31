import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, List
from einops import rearrange, repeat
import math
import logging
import os

logger = logging.getLogger("NeuralCinema")


class RotaryPositionEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_len = max_len

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class BandSpecificSpectralEncoder(nn.Module):
    def __init__(self, n_channels: int = 32, hidden_dim: int = 768, sampling_rate: int = 250):
        super().__init__()
        self.n_channels = n_channels
        self.hidden_dim = hidden_dim
        self.sampling_rate = sampling_rate

        self.band_ranges = {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 45.0),
        }

        self.band_encoders = nn.ModuleDict()
        for band_name in self.band_ranges:
            self.band_encoders[band_name] = nn.Sequential(
                nn.Linear(n_channels, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, hidden_dim // len(self.band_ranges)),
                nn.LayerNorm(hidden_dim // len(self.band_ranges))
            )

        band_feat_dim = (hidden_dim // len(self.band_ranges)) * len(self.band_ranges)
        self.band_fusion = nn.Sequential(
            nn.Linear(band_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        self.band_interaction = nn.MultiheadAttention(
            embed_dim=hidden_dim // len(self.band_ranges),
            num_heads=4,
            batch_first=True
        )

        self.cross_band_coupling = nn.Sequential(
            nn.Linear(len(self.band_ranges) * (hidden_dim // len(self.band_ranges)), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.band_ranges)),
            nn.Softmax(dim=-1)
        )

        self.temporal_dynamics = nn.GRU(
            input_size=n_channels,
            hidden_size=hidden_dim // 4,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.temporal_proj = nn.Linear(hidden_dim // 2, hidden_dim)

    def compute_band_power(self, eeg: torch.Tensor, low: float, high: float) -> torch.Tensor:
        B, C, T = eeg.shape
        n_fft = min(T, self.sampling_rate * 2)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sampling_rate, device=eeg.device)

        windowed = eeg[:, :, :n_fft] * torch.hann_window(n_fft, device=eeg.device)
        fft_vals = torch.fft.rfft(windowed, dim=-1)
        power = torch.abs(fft_vals) ** 2

        band_mask = (freqs >= low) & (freqs <= high)
        band_power = power[:, :, band_mask].mean(dim=-1)

        return band_power

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        band_features = []
        for band_name, (low, high) in self.band_ranges.items():
            power = self.compute_band_power(eeg, low, high)
            feat = self.band_encoders[band_name](power)
            band_features.append(feat)

        band_stack = torch.stack(band_features, dim=1)
        band_interacted, _ = self.band_interaction(band_stack, band_stack, band_stack)
        band_interacted = band_interacted + band_stack

        band_concat = rearrange(band_interacted, "b n d -> b (n d)")

        coupling_weights = self.cross_band_coupling(band_concat)
        weighted_bands = (band_interacted * coupling_weights.unsqueeze(-1)).sum(dim=1)

        B, C, T = eeg.shape
        segment_len = min(T, self.sampling_rate)
        temporal_input = eeg[:, :, :segment_len].transpose(1, 2)
        temporal_out, _ = self.temporal_dynamics(temporal_input)
        temporal_feat = self.temporal_proj(temporal_out.mean(dim=1))

        spectral_embedding = self.band_fusion(band_concat)
        spectral_embedding = spectral_embedding + 0.3 * weighted_bands + 0.2 * temporal_feat

        return spectral_embedding


class RhythmAwareAttention(nn.Module):
    def __init__(self, hidden_dim: int = 768, num_heads: int = 12, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.rotary_emb = RotaryPositionEmbedding(self.head_dim)

        self.rhythm_bias = nn.Parameter(torch.zeros(num_heads, 1, 1))
        self.temporal_decay = nn.Parameter(torch.ones(num_heads) * 0.95)

        self.band_gate = nn.Sequential(
            nn.Linear(hidden_dim, num_heads * 5),
            nn.Sigmoid()
        )
        self.band_periods = nn.Parameter(
            torch.tensor([2.0, 4.0, 8.0, 16.0, 32.0]).unsqueeze(0).unsqueeze(0)
        )

        self.local_context = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=hidden_dim
        )
        self.context_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape

        local_feat = self.local_context(x.transpose(1, 2)).transpose(1, 2)
        ctx_gate = self.context_gate(torch.cat([x, local_feat], dim=-1))
        x_enhanced = x + ctx_gate * local_feat

        q = self.q_proj(x_enhanced).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_enhanced).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_enhanced).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(N, x.device)
        cos = cos[:N].unsqueeze(0).unsqueeze(0)
        sin = sin[:N].unsqueeze(0).unsqueeze(0)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        positions = torch.arange(N, device=x.device).float()
        dist = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs()
        decay = self.temporal_decay.view(1, self.num_heads, 1, 1)
        temporal_bias = -(dist.unsqueeze(0).unsqueeze(0)) * (1 - decay) * 0.1

        band_weights = self.band_gate(x.mean(dim=1))
        band_weights = band_weights.view(B, self.num_heads, 5)
        periods = self.band_periods.to(x.device)
        rhythm_modulation = torch.zeros(B, self.num_heads, N, N, device=x.device)
        for band_idx in range(5):
            period = periods[0, 0, band_idx]
            cos_dist = torch.cos(2 * math.pi * dist / period)
            rhythm_modulation += band_weights[:, :, band_idx:band_idx+1].unsqueeze(-1) * cos_dist.unsqueeze(0).unsqueeze(0) * 0.05

        attn_weights = attn_weights + temporal_bias + self.rhythm_bias.unsqueeze(0) + rhythm_modulation

        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.out_proj(out)


class EnhancedTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 768,
        num_heads: int = 12,
        mlp_dim: int = 3072,
        dropout: float = 0.1,
        use_rhythm_attention: bool = False
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)

        if use_rhythm_attention:
            self.attn = RhythmAwareAttention(hidden_dim, num_heads, dropout)
            self._use_custom_attn = True
        else:
            self.attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            self._use_custom_attn = False

        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout)
        )

        self.layer_scale_1 = nn.Parameter(torch.ones(hidden_dim) * 0.1)
        self.layer_scale_2 = nn.Parameter(torch.ones(hidden_dim) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        if self._use_custom_attn:
            attn_out = self.attn(normed)
        else:
            attn_out, _ = self.attn(normed, normed, normed)
        x = x + self.layer_scale_1 * attn_out
        x = x + self.layer_scale_2 * self.mlp(self.norm2(x))
        return x


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(query_dim)
        self.norm_ctx = nn.LayerNorm(context_dim)
        self.to_q = nn.Linear(query_dim, query_dim)
        self.to_k = nn.Linear(context_dim, query_dim)
        self.to_v = nn.Linear(context_dim, query_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.out_proj = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.to_q(self.norm_q(query))
        k = self.to_k(self.norm_ctx(context))
        v = self.to_v(self.norm_ctx(context))
        attn_out, _ = self.attn(q, k, v)
        return query + self.out_proj(attn_out)


class MultiScaleTemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, num_scales: int = 3):
        super().__init__()
        self.scales = num_scales
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=2**(i+1)+1, padding=2**i, groups=hidden_dim)
            for i in range(num_scales)
        ])
        self.scale_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        x_t = x.transpose(1, 2)
        weights = F.softmax(self.scale_weights, dim=0)
        multi_scale = torch.zeros_like(x)
        for i, conv in enumerate(self.convs):
            scale_feat = conv(x_t).transpose(1, 2)
            multi_scale = multi_scale + weights[i] * scale_feat
        attn_out, _ = self.scale_attention(multi_scale, multi_scale, multi_scale)
        gate = self.gate(torch.cat([x, attn_out], dim=-1))
        return self.norm(x + gate * attn_out)


class SpatialChannelAttention(nn.Module):
    def __init__(self, n_channels: int, hidden_dim: int):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.Linear(n_channels, n_channels * 4),
            nn.GELU(),
            nn.Linear(n_channels * 4, n_channels),
            nn.Sigmoid()
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(n_channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, eeg: torch.Tensor, hidden_dim: int) -> torch.Tensor:
        B, C, T = eeg.shape
        channel_stats = eeg.mean(dim=-1)
        channel_weights = self.channel_attn(channel_stats)
        weighted_eeg = eeg * channel_weights.unsqueeze(-1)
        spatial_feat = self.spatial_proj(weighted_eeg.mean(dim=-1))
        return self.norm(spatial_feat)


class EEGTokenizer(nn.Module):
    def __init__(
        self,
        n_channels: int = 32,
        patch_size: int = 50,
        hidden_dim: int = 768,
        max_tokens: int = 256,
        sampling_rate: int = 250
    ):
        super().__init__()
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.max_tokens = max_tokens

        patch_dim = n_channels * patch_size
        self.patch_projection = nn.Sequential(
            nn.Linear(patch_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

        self.fine_patch_projection = nn.Sequential(
            nn.Linear(n_channels * (patch_size // 2), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.fine_patch_size = patch_size // 2

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(n_channels, hidden_dim, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.Identity()
        )
        self.temporal_norm = nn.LayerNorm(hidden_dim)

        self.multi_scale_temporal = MultiScaleTemporalAttention(
            hidden_dim=hidden_dim, num_heads=4, num_scales=3
        )

        self.spatial_channel_attn = SpatialChannelAttention(n_channels, hidden_dim)

        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.rhythm_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.emotion_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.intent_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.position_embedding = nn.Parameter(
            torch.randn(1, max_tokens + 4, hidden_dim) * 0.02
        )

        self.band_encoder = BandSpecificSpectralEncoder(
            n_channels=n_channels,
            hidden_dim=hidden_dim,
            sampling_rate=sampling_rate
        )

        self.token_quality_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        B, C, T = eeg.shape

        n_patches = T // self.patch_size
        if n_patches > self.max_tokens:
            n_patches = self.max_tokens

        eeg_trimmed = eeg[:, :, :n_patches * self.patch_size]
        patches = rearrange(eeg_trimmed, "b c (n p) -> b n (c p)", p=self.patch_size)
        tokens = self.patch_projection(patches)

        n_fine = T // self.fine_patch_size
        fine_trimmed = eeg[:, :, :n_fine * self.fine_patch_size]
        fine_patches = rearrange(fine_trimmed, "b c (n p) -> b n (c p)", p=self.fine_patch_size)
        fine_tokens = self.fine_patch_projection(fine_patches)
        fine_pooled = F.adaptive_avg_pool1d(
            fine_tokens.transpose(1, 2), tokens.shape[1]
        ).transpose(1, 2)
        tokens = tokens + 0.3 * fine_pooled

        temporal_feat = self.temporal_conv(eeg_trimmed)
        temporal_feat = rearrange(temporal_feat, "b d n -> b n d")
        temporal_feat = self.temporal_norm(temporal_feat)

        min_len = min(tokens.shape[1], temporal_feat.shape[1])
        tokens[:, :min_len] = tokens[:, :min_len] + 0.5 * temporal_feat[:, :min_len]

        tokens = self.multi_scale_temporal(tokens)

        quality = self.token_quality_gate(tokens)
        tokens = tokens * quality

        spectral_feat = self.band_encoder(eeg).unsqueeze(1)
        spatial_feat = self.spatial_channel_attn(eeg, self.hidden_dim)

        cls = self.cls_token.expand(B, -1, -1) + spatial_feat.unsqueeze(1)
        rhythm = self.rhythm_token.expand(B, -1, -1) + spectral_feat
        emotion = self.emotion_token.expand(B, -1, -1)
        intent = self.intent_token.expand(B, -1, -1)

        tokens = torch.cat([cls, rhythm, emotion, intent, tokens], dim=1)

        seq_len = tokens.shape[1]
        tokens = tokens + self.position_embedding[:, :seq_len, :]

        return tokens


class HierarchicalFeatureExtractor(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, num_layers: int = 12, tap_layers: Optional[List[int]] = None):
        super().__init__()
        if tap_layers is None:
            tap_layers = [num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers - 1]
        self.tap_layers = tap_layers

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in tap_layers
        ])
        self.layer_projections = nn.ModuleList([
            nn.Linear(hidden_dim, output_dim) for _ in tap_layers
        ])

        self.layer_weights = nn.Parameter(torch.ones(len(tap_layers)) / len(tap_layers))

        self.aggregator = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, layer_outputs: List[torch.Tensor]) -> torch.Tensor:
        weights = F.softmax(self.layer_weights, dim=0)

        aggregated = torch.zeros_like(
            self.layer_projections[0](self.layer_norms[0](layer_outputs[0][:, 0]))
        )

        for i, (norm, proj) in enumerate(zip(self.layer_norms, self.layer_projections)):
            feat = proj(norm(layer_outputs[i][:, 0]))
            aggregated = aggregated + weights[i] * feat

        return self.aggregator(aggregated)


class SemanticExtractionHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, name: str = ""):
        super().__init__()
        self.name = name
        self.extract = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.LayerNorm(output_dim)
        )
        self.confidence_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
        self.residual_refine = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim)
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, token: torch.Tensor) -> torch.Tensor:
        confidence = self.confidence_gate(token)
        features = self.extract(token) * confidence
        refined = features + 0.1 * self.residual_refine(features)
        return self.output_norm(refined)


class MultiScaleSemanticAggregator(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, num_scales: int = 3):
        super().__init__()
        self.scales = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool1d(2 ** (num_scales - i)),
                nn.Flatten(start_dim=1),
                nn.Linear(hidden_dim * (2 ** (num_scales - i)), output_dim),
                nn.GELU()
            )
            for i in range(num_scales)
        ])
        self.combine = nn.Sequential(
            nn.Linear(output_dim * num_scales, output_dim * 2),
            nn.GELU(),
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        seq_t = sequence.transpose(1, 2)
        scale_features = [scale(seq_t) for scale in self.scales]
        combined = torch.cat(scale_features, dim=-1)
        return self.combine(combined)


class ContrastiveAlignmentModule(nn.Module):
    def __init__(self, eeg_dim: int, semantic_dim: int, projection_dim: int = 256):
        super().__init__()
        self.eeg_projection = nn.Sequential(
            nn.Linear(eeg_dim, projection_dim * 2),
            nn.GELU(),
            nn.Linear(projection_dim * 2, projection_dim),
            nn.LayerNorm(projection_dim)
        )
        self.semantic_projection = nn.Sequential(
            nn.Linear(semantic_dim, projection_dim * 2),
            nn.GELU(),
            nn.Linear(projection_dim * 2, projection_dim),
            nn.LayerNorm(projection_dim)
        )
        self.temperature = nn.Parameter(torch.tensor(0.07))

        self.hard_negative_weight = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("_queue_eeg", torch.randn(256, projection_dim))
        self.register_buffer("_queue_ptr", torch.zeros(1, dtype=torch.long))
        self._queue_size = 256

    @torch.no_grad()
    def _update_queue(self, features: torch.Tensor):
        batch_size = features.shape[0]
        ptr = int(self._queue_ptr)
        space = self._queue_size - ptr
        if batch_size <= space:
            self._queue_eeg[ptr:ptr + batch_size] = features.detach()
        else:
            self._queue_eeg[ptr:] = features[:space].detach()
            self._queue_eeg[:batch_size - space] = features[space:].detach()
        self._queue_ptr[0] = (ptr + batch_size) % self._queue_size

    def forward(self, eeg_features: torch.Tensor, semantic_features: torch.Tensor) -> torch.Tensor:
        eeg_proj = F.normalize(self.eeg_projection(eeg_features), dim=-1)
        sem_proj = F.normalize(self.semantic_projection(semantic_features), dim=-1)

        logits = torch.matmul(eeg_proj, sem_proj.T) / self.temperature.exp()

        B = logits.shape[0]
        labels = torch.arange(B, device=logits.device)
        loss_eeg = F.cross_entropy(logits, labels)
        loss_sem = F.cross_entropy(logits.T, labels)
        base_loss = (loss_eeg + loss_sem) / 2

        queue_negatives = F.normalize(self._queue_eeg[:self._queue_size], dim=-1)
        neg_logits = torch.matmul(eeg_proj, queue_negatives.T) / self.temperature.exp()
        hard_neg_loss = torch.logsumexp(neg_logits, dim=-1).mean()

        self._update_queue(eeg_proj)

        return base_loss + self.hard_negative_weight * hard_neg_loss * 0.1

    def get_alignment_score(self, eeg_features: torch.Tensor, semantic_features: torch.Tensor) -> torch.Tensor:
        eeg_proj = F.normalize(self.eeg_projection(eeg_features), dim=-1)
        sem_proj = F.normalize(self.semantic_projection(semantic_features), dim=-1)
        return (eeg_proj * sem_proj).sum(dim=-1)


class EEGSemanticBridge(nn.Module):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()

        if config is None:
            config = {}

        eeg_config = config.get("eeg", {})
        bridge_config = config.get("model", {}).get("pretrained_bridge", {})

        n_channels = eeg_config.get("n_channels", 32)
        sampling_rate = eeg_config.get("sampling_rate", 250)
        epoch_length = eeg_config.get("epoch_length", 30)

        self.hidden_dim = bridge_config.get("hidden_dim", 768)
        num_layers = bridge_config.get("num_layers", 12)
        num_heads = bridge_config.get("num_heads", 12)
        mlp_dim = bridge_config.get("mlp_dim", 3072)
        dropout = bridge_config.get("dropout", 0.1)
        self.output_dim = bridge_config.get("output_dim", 512)
        self.context_length = bridge_config.get("context_length", 16)
        self.freeze_backbone = bridge_config.get("freeze_backbone", True)

        n_timepoints = int(sampling_rate * epoch_length)
        patch_size = bridge_config.get("patch_size", 50)
        max_tokens = (n_timepoints // patch_size) + 16

        self.num_layers = num_layers
        rhythm_layers = bridge_config.get("rhythm_attention_layers", 3)

        self.tokenizer = EEGTokenizer(
            n_channels=n_channels,
            patch_size=patch_size,
            hidden_dim=self.hidden_dim,
            max_tokens=max_tokens,
            sampling_rate=sampling_rate
        )

        self.transformer_layers = nn.ModuleList()
        for i in range(num_layers):
            use_rhythm = (i >= num_layers - rhythm_layers)
            self.transformer_layers.append(
                EnhancedTransformerBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                    use_rhythm_attention=use_rhythm
                )
            )

        self.final_norm = nn.LayerNorm(self.hidden_dim)

        tap_layers = [num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers - 1]
        self.hierarchical_extractor = HierarchicalFeatureExtractor(
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            num_layers=num_layers,
            tap_layers=tap_layers
        )
        self.tap_indices = set(tap_layers)

        self.rhythm_head = SemanticExtractionHead(
            self.hidden_dim, self.output_dim, name="rhythm"
        )
        self.emotion_head = SemanticExtractionHead(
            self.hidden_dim, self.output_dim, name="emotion"
        )
        self.intent_head = SemanticExtractionHead(
            self.hidden_dim, self.output_dim, name="intent"
        )

        self.global_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        self.multi_scale_aggregator = MultiScaleSemanticAggregator(
            self.hidden_dim, self.output_dim, num_scales=3
        )

        self.semantic_fusion = nn.Sequential(
            nn.Linear(self.output_dim * 5, self.output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.output_dim * 2, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        self.emotion_state_modulator = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.GELU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.Tanh(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        self.dream_intent_decoder = nn.Sequential(
            nn.Linear(self.output_dim * 2, self.output_dim),
            nn.GELU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.GELU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        self.arousal_estimator = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim // 4),
            nn.GELU(),
            nn.Linear(self.output_dim // 4, self.output_dim // 8),
            nn.GELU(),
            nn.Linear(self.output_dim // 8, 1),
            nn.Sigmoid()
        )

        self.emotion_rhythm_interaction = CrossAttentionFusion(
            query_dim=self.output_dim,
            context_dim=self.output_dim,
            num_heads=4,
            dropout=dropout
        )

        self.intent_emotion_interaction = CrossAttentionFusion(
            query_dim=self.output_dim,
            context_dim=self.output_dim,
            num_heads=4,
            dropout=dropout
        )

        self.context_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        self.cross_attention_fusion = CrossAttentionFusion(
            query_dim=self.output_dim,
            context_dim=self.output_dim,
            num_heads=8,
            dropout=dropout
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(self.output_dim * 2, self.output_dim),
            nn.GELU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.Sigmoid()
        )

        self.semantic_projection = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim)
        )

        self.contrastive_module = ContrastiveAlignmentModule(
            eeg_dim=self.output_dim,
            semantic_dim=self.output_dim,
            projection_dim=256
        )

        self._init_weights()

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"EEGSemanticBridge 初始化完成: {num_layers}层 Transformer "
            f"(末{rhythm_layers}层使用节律感知注意力), "
            f"hidden={self.hidden_dim}, heads={num_heads}, "
            f"总参数={total_params:,}, 可训练={trainable_params:,}"
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def load_pretrained_weights(self, weights_path: Optional[str] = None) -> int:
        if weights_path is None:
            weights_path = self._find_pretrained_weights()

        if weights_path is None:
            logger.info("本地未找到预训练权重，尝试从 HuggingFace 下载 CLIP ViT-B/16...")
            state_dict = self._download_clip_weights()
            if state_dict is None:
                logger.warning("无法下载预训练权重，尝试使用 torchvision ViT 权重...")
                state_dict = self._load_torchvision_vit_weights()
            if state_dict is None:
                logger.warning("所有预训练权重来源均不可用，使用随机初始化")
                return 0
            source_name = "HuggingFace/CLIP-ViT-B-16"
        else:
            try:
                state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
                source_name = os.path.basename(weights_path)
            except Exception as e:
                logger.warning(f"加载本地权重失败: {e}，尝试在线下载...")
                state_dict = self._download_clip_weights()
                if state_dict is None:
                    logger.warning("所有预训练权重来源均不可用，使用随机初始化")
                    return 0
                source_name = "HuggingFace/CLIP-ViT-B-16"

        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "model" in state_dict:
            state_dict = state_dict["model"]

        compatible_keys = {}
        model_state = self.state_dict()

        for key, value in state_dict.items():
            mapped_key = self._map_pretrained_key(key)
            if mapped_key and mapped_key in model_state:
                if model_state[mapped_key].shape == value.shape:
                    compatible_keys[mapped_key] = value

        if not compatible_keys:
            logger.info("标准映射未匹配任何参数，尝试直接匹配 Transformer 层...")
            compatible_keys = self._direct_transformer_matching(state_dict, model_state)

        if compatible_keys:
            self.load_state_dict(compatible_keys, strict=False)
            if self.freeze_backbone:
                self._freeze_pretrained_layers(compatible_keys.keys())

        logger.info(
            f"加载预训练权重: {len(compatible_keys)}/{len(model_state)} 个参数匹配 "
            f"(来源: {source_name})"
        )
        return len(compatible_keys)

    def _download_clip_weights(self) -> Optional[Dict[str, torch.Tensor]]:
        try:
            from transformers import CLIPModel
            logger.info("正在从 HuggingFace 下载 openai/clip-vit-base-patch16 ...")
            model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch16",
                cache_dir=os.path.expanduser("~/.cache/neural_cinema")
            )
            vision_state = {}
            for name, param in model.vision_model.named_parameters():
                vision_state[name] = param.data.clone()
            for name, buf in model.vision_model.named_buffers():
                vision_state[name] = buf.clone()

            text_state = {}
            for name, param in model.text_model.named_parameters():
                text_state[name] = param.data.clone()
            for name, buf in model.text_model.named_buffers():
                text_state[name] = buf.clone()

            merged = {}
            merged.update({f"vision.{k}": v for k, v in vision_state.items()})
            merged.update({f"text.{k}": v for k, v in text_state.items()})

            cache_path = os.path.expanduser("~/.cache/neural_cinema/clip-vit-base.pt")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(merged, cache_path)
            logger.info(f"已缓存预训练权重到: {cache_path}")

            del model
            return merged

        except ImportError:
            logger.info("transformers 库不可用，尝试 torch.hub...")
            return self._download_via_torch_hub()
        except Exception as e:
            logger.warning(f"HuggingFace 下载失败: {e}")
            return self._download_via_torch_hub()

    def _download_via_torch_hub(self) -> Optional[Dict[str, torch.Tensor]]:
        try:
            import urllib.request
            import tempfile

            url = "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb82f328b5f01/ViT-B-16.pt"
            cache_path = os.path.expanduser("~/.cache/neural_cinema/clip-vit-base.pt")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)

            if not os.path.exists(cache_path):
                logger.info("正在从 OpenAI CDN 下载 CLIP ViT-B/16 权重...")
                urllib.request.urlretrieve(url, cache_path)
                logger.info(f"下载完成: {cache_path}")

            state_dict = torch.load(cache_path, map_location="cpu", weights_only=False)
            if hasattr(state_dict, "state_dict"):
                state_dict = state_dict.state_dict()
            return state_dict

        except Exception as e:
            logger.warning(f"torch.hub 下载失败: {e}")
            return None

    def _load_torchvision_vit_weights(self) -> Optional[Dict[str, torch.Tensor]]:
        try:
            from torchvision.models import vit_b_16, ViT_B_16_Weights
            logger.info("加载 torchvision ViT-B/16 (ImageNet-1k) 权重...")
            model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            state_dict = {}
            for name, param in model.encoder.named_parameters():
                state_dict[f"encoder.{name}"] = param.data.clone()
            for name, buf in model.encoder.named_buffers():
                state_dict[f"encoder.{name}"] = buf.clone()
            state_dict["final_norm.weight"] = model.encoder.ln.weight.data.clone()
            state_dict["final_norm.bias"] = model.encoder.ln.bias.data.clone()
            del model
            return state_dict
        except Exception as e:
            logger.warning(f"torchvision 加载失败: {e}")
            return None

    def _direct_transformer_matching(
        self,
        pretrained_state: Dict[str, torch.Tensor],
        model_state: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        compatible = {}

        pretrained_layers = {}
        for key, value in pretrained_state.items():
            for prefix in [
                "vision.encoder.layers.", "text.encoder.layers.",
                "encoder.layers.", "visual.transformer.resblocks.",
                "transformer.resblocks.", "resblocks."
            ]:
                if prefix in key:
                    rest = key.split(prefix, 1)[1]
                    parts = rest.split(".", 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        layer_idx = int(parts[0])
                        sub_key = parts[1]
                        if layer_idx not in pretrained_layers:
                            pretrained_layers[layer_idx] = {}
                        pretrained_layers[layer_idx][sub_key] = value
                    break

        norm_mapping = {
            "layer_norm1.weight": "norm1.weight",
            "layer_norm1.bias": "norm1.bias",
            "layer_norm2.weight": "norm2.weight",
            "layer_norm2.bias": "norm2.bias",
            "ln_1.weight": "norm1.weight",
            "ln_1.bias": "norm1.bias",
            "ln_2.weight": "norm2.weight",
            "ln_2.bias": "norm2.bias",
        }

        attn_mapping = {
            "self_attn.q_proj.weight": "attn.q_proj.weight",
            "self_attn.q_proj.bias": "attn.q_proj.bias",
            "self_attn.k_proj.weight": "attn.k_proj.weight",
            "self_attn.k_proj.bias": "attn.k_proj.bias",
            "self_attn.v_proj.weight": "attn.v_proj.weight",
            "self_attn.v_proj.bias": "attn.v_proj.bias",
            "self_attn.out_proj.weight": "attn.out_proj.weight",
            "self_attn.out_proj.bias": "attn.out_proj.bias",
        }

        mlp_mapping = {
            "mlp.fc1.weight": "mlp.0.weight",
            "mlp.fc1.bias": "mlp.0.bias",
            "mlp.fc2.weight": "mlp.3.weight",
            "mlp.fc2.bias": "mlp.3.bias",
            "mlp.c_fc.weight": "mlp.0.weight",
            "mlp.c_fc.bias": "mlp.0.bias",
            "mlp.c_proj.weight": "mlp.3.weight",
            "mlp.c_proj.bias": "mlp.3.bias",
        }

        full_mapping = {}
        full_mapping.update(norm_mapping)
        full_mapping.update(attn_mapping)
        full_mapping.update(mlp_mapping)

        num_model_layers = len(self.transformer_layers)
        num_pretrained_layers = len(pretrained_layers) if pretrained_layers else 0

        if num_pretrained_layers == 0:
            return compatible

        for model_layer_idx in range(num_model_layers):
            src_idx = model_layer_idx * num_pretrained_layers // num_model_layers
            if src_idx not in pretrained_layers:
                continue

            layer_params = pretrained_layers[src_idx]

            for src_sub_key, value in layer_params.items():
                target_sub_key = full_mapping.get(src_sub_key, None)
                if target_sub_key is None:
                    continue

                full_target_key = f"transformer_layers.{model_layer_idx}.{target_sub_key}"
                if full_target_key in model_state:
                    if model_state[full_target_key].shape == value.shape:
                        compatible[full_target_key] = value

        for key in ["final_norm.weight", "final_norm.bias"]:
            if key in model_state:
                for src_key in [
                    "vision.final_layer_norm.weight", "vision.final_layer_norm.bias",
                    "text.final_layer_norm.weight", "text.final_layer_norm.bias",
                    "ln_final.weight", "ln_final.bias",
                    "final_norm.weight", "final_norm.bias",
                ]:
                    if src_key in pretrained_state and src_key.endswith(key.split(".")[-1]):
                        if pretrained_state[src_key].shape == model_state[key].shape:
                            compatible[key] = pretrained_state[src_key]
                            break

        logger.info(f"直接匹配: 从 {num_pretrained_layers} 层预训练模型映射了 {len(compatible)} 个参数")
        return compatible

    def _find_pretrained_weights(self) -> Optional[str]:
        search_paths = [
            "./pretrained/clip-vit-base-patch16.pt",
            "./pretrained/clip_vit_b16.pt",
            "./pretrained/vit_base_patch16.pt",
            os.path.expanduser("~/.cache/neural_cinema/clip-vit-base.pt"),
            os.path.expanduser("~/.cache/clip/ViT-B-16.pt"),
            os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16"),
        ]
        for path in search_paths:
            if os.path.exists(path):
                logger.info(f"找到本地预训练权重: {path}")
                return path
        return None

    def _map_pretrained_key(self, key: str) -> Optional[str]:
        clip_text_mappings = {
            "text_model.encoder.layers.": "transformer_layers.",
            "text_model.final_layer_norm.": "final_norm.",
            "transformer.resblocks.": "transformer_layers.",
            "visual.transformer.resblocks.": "transformer_layers.",
            "resblocks.": "transformer_layers.",
        }

        layer_internal_mappings = {
            ".self_attn.q_proj.": ".attn.q_proj.",
            ".self_attn.k_proj.": ".attn.k_proj.",
            ".self_attn.v_proj.": ".attn.v_proj.",
            ".self_attn.out_proj.": ".attn.out_proj.",
            ".self_attn.in_proj_weight": ".attn.in_proj_weight",
            ".self_attn.in_proj_bias": ".attn.in_proj_bias",
            ".attn.in_proj_weight": ".attn.in_proj_weight",
            ".attn.in_proj_bias": ".attn.in_proj_bias",
            ".attn.out_proj.": ".attn.out_proj.",
            ".ln_1.": ".norm1.",
            ".ln_2.": ".norm2.",
            ".layer_norm1.": ".norm1.",
            ".layer_norm2.": ".norm2.",
            ".mlp.c_fc.": ".mlp.0.",
            ".mlp.c_proj.": ".mlp.3.",
            ".mlp.fc1.": ".mlp.0.",
            ".mlp.fc2.": ".mlp.3.",
            "ln_final.": "final_norm.",
            "final_layer_norm.": "final_norm.",
        }

        mapped = key
        matched_prefix = False
        for old_prefix, new_prefix in clip_text_mappings.items():
            if old_prefix in mapped:
                mapped = mapped.replace(old_prefix, new_prefix)
                matched_prefix = True
                break

        if not matched_prefix:
            if not any(mapped.startswith(p) for p in ["transformer_layers.", "final_norm."]):
                return None

        for old_part, new_part in layer_internal_mappings.items():
            if old_part in mapped:
                mapped = mapped.replace(old_part, new_part)

        if "in_proj_weight" in mapped:
            return None

        if mapped in self.state_dict():
            return mapped
        return None

    def _freeze_pretrained_layers(self, loaded_keys):
        for name, param in self.named_parameters():
            if name in loaded_keys:
                param.requires_grad = False

        for name, param in self.named_parameters():
            if any(k in name for k in [
                "fusion_gate", "semantic_projection", "semantic_fusion",
                "rhythm_head", "emotion_head", "intent_head",
                "global_projection", "context_projection",
                "cross_attention_fusion", "hierarchical_extractor",
                "contrastive_module", "multi_scale_aggregator",
                "layer_scale",
            ]):
                param.requires_grad = True

        frozen = sum(1 for p in self.parameters() if not p.requires_grad)
        total = sum(1 for p in self.parameters())
        logger.info(f"冻结预训练参数: {frozen}/{total} (保留融合/投射层可训练)")

    def forward(
        self,
        eeg: torch.Tensor,
        original_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer(eeg)

        layer_outputs = []
        for i, layer in enumerate(self.transformer_layers):
            tokens = layer(tokens)
            if i in self.tap_indices:
                layer_outputs.append(tokens)

        tokens = self.final_norm(tokens)

        cls_token = tokens[:, 0]
        rhythm_token = tokens[:, 1]
        emotion_token = tokens[:, 2]
        intent_token = tokens[:, 3]
        sequence_tokens = tokens[:, 4:]

        rhythm_feat = self.rhythm_head(rhythm_token)
        emotion_feat = self.emotion_head(emotion_token)
        intent_feat = self.intent_head(intent_token)
        global_feat = self.global_projection(cls_token)

        emotion_modulated = self.emotion_state_modulator(emotion_feat)
        arousal = self.arousal_estimator(emotion_feat)
        emotion_feat = emotion_feat + arousal * emotion_modulated

        emotion_feat = self.emotion_rhythm_interaction(
            emotion_feat.unsqueeze(1), rhythm_feat.unsqueeze(1)
        ).squeeze(1)

        dream_context = torch.cat([intent_feat, rhythm_feat], dim=-1)
        intent_feat = intent_feat + self.dream_intent_decoder(dream_context)

        intent_feat = self.intent_emotion_interaction(
            intent_feat.unsqueeze(1), emotion_feat.unsqueeze(1)
        ).squeeze(1)

        hierarchical_feat = self.hierarchical_extractor(layer_outputs)

        fused_semantic = self.semantic_fusion(
            torch.cat([global_feat, rhythm_feat, emotion_feat, intent_feat, hierarchical_feat], dim=-1)
        )

        multi_scale_feat = self.multi_scale_aggregator(sequence_tokens)
        fused_semantic = fused_semantic + multi_scale_feat

        B, N, D = sequence_tokens.shape
        context_tokens = self.context_projection(sequence_tokens)

        if N > self.context_length:
            indices = torch.linspace(0, N - 1, self.context_length, dtype=torch.long, device=tokens.device)
            context_tokens = context_tokens[:, indices]
        elif N < self.context_length:
            pad_len = self.context_length - N
            padding = torch.zeros(B, pad_len, self.output_dim, device=tokens.device)
            context_tokens = torch.cat([context_tokens, padding], dim=1)

        if original_features is not None:
            fused_q = fused_semantic.unsqueeze(1)
            fused_q = self.cross_attention_fusion(fused_q, context_tokens)
            fused_semantic = fused_q.squeeze(1)

            fused_semantic = self.semantic_projection(fused_semantic)

            gate_input = torch.cat([fused_semantic, original_features], dim=-1)
            gate = self.fusion_gate(gate_input)
            conditioning = gate * fused_semantic + (1 - gate) * original_features
        else:
            conditioning = self.semantic_projection(fused_semantic)

        return conditioning, context_tokens

    def get_contrastive_loss(
        self,
        eeg: torch.Tensor,
        target_features: torch.Tensor
    ) -> torch.Tensor:
        conditioning, _ = self.forward(eeg)
        return self.contrastive_module(conditioning, target_features)

    def get_alignment_scores(
        self,
        eeg: torch.Tensor,
        target_features: torch.Tensor
    ) -> torch.Tensor:
        conditioning, _ = self.forward(eeg)
        return self.contrastive_module.get_alignment_score(conditioning, target_features)

    def get_semantic_decomposition(
        self, eeg: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        tokens = self.tokenizer(eeg)
        for layer in self.transformer_layers:
            tokens = layer(tokens)
        tokens = self.final_norm(tokens)

        return {
            "global": self.global_projection(tokens[:, 0]),
            "rhythm": self.rhythm_head(tokens[:, 1]),
            "emotion": self.emotion_head(tokens[:, 2]),
            "intent": self.intent_head(tokens[:, 3]),
        }

    def finetune_mode(self):
        for param in self.parameters():
            param.requires_grad = False

        trainable_modules = [
            self.fusion_gate, self.semantic_projection,
            self.semantic_fusion, self.cross_attention_fusion,
            self.rhythm_head, self.emotion_head, self.intent_head,
            self.global_projection, self.context_projection,
            self.hierarchical_extractor, self.contrastive_module,
            self.multi_scale_aggregator,
            self.emotion_state_modulator, self.dream_intent_decoder,
            self.arousal_estimator,
            self.emotion_rhythm_interaction, self.intent_emotion_interaction,
        ]
        for module in trainable_modules:
            for param in module.parameters():
                param.requires_grad = True

        for i in range(self.num_layers - 3, self.num_layers):
            for param in self.transformer_layers[i].parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"微调模式: 可训练参数 {trainable:,}/{total:,} ({100*trainable/total:.1f}%)")
