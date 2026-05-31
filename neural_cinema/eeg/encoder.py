import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
from einops import rearrange, repeat
import logging

logger = logging.getLogger("NeuralCinema")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer("pe", pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CNNEncoder(nn.Module):
    def __init__(
        self,
        n_channels: int = 32,
        hidden_dim: int = 256,
        kernel_sizes: Tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.conv_layers = nn.ModuleList()
        
        for kernel_size in kernel_sizes:
            padding = (kernel_size - 1) // 2
            self.conv_layers.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=n_channels,
                        out_channels=hidden_dim // len(kernel_sizes),
                        kernel_size=kernel_size,
                        padding=padding
                    ),
                    nn.BatchNorm1d(hidden_dim // len(kernel_sizes)),
                    nn.GELU(),
                    nn.Dropout(dropout)
                )
            )
        
        self.projection = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv_outputs = []
        for conv in self.conv_layers:
            conv_outputs.append(conv(x))
        
        x = torch.cat(conv_outputs, dim=1)
        x = self.projection(x)
        
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            query=self.norm1(x),
            key=self.norm1(x),
            value=self.norm1(x),
            key_padding_mask=mask
        )
        x = x + attn_out
        
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out
        
        return x


class CNNTransformerEncoder(nn.Module):
    def __init__(
        self,
        n_channels: int = 32,
        n_timepoints: int = 7500,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.1,
        latent_dim: int = 512
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        self.cnn_encoder = CNNEncoder(
            n_channels=n_channels,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        self.temporal_reduction = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU()
        )
        
        reduced_time = n_timepoints // 4
        
        self.pos_encoding = PositionalEncoding(
            d_model=hidden_dim,
            max_len=reduced_time,
            dropout=dropout
        )
        
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        self.latent_projection = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        return_sequences: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.cnn_encoder(x)
        x = self.temporal_reduction(x)
        x = rearrange(x, "b d t -> b t d")
        
        x = self.pos_encoding(x)
        
        for layer in self.transformer_layers:
            x = layer(x)
        
        sequence_features = x
        
        x = rearrange(x, "b t d -> b d t")
        latent = self.latent_projection(x)
        
        if return_sequences:
            return latent, sequence_features
        return latent


class EEGEncoder(nn.Module):
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__()

        if config is None:
            config = {}

        self.config = config

        eeg_config = config.get("eeg", {})
        model_config = config.get("model", {}).get("eeg_encoder", {})

        self.encoder = CNNTransformerEncoder(
            n_channels=eeg_config.get("n_channels", 32),
            n_timepoints=int(
                eeg_config.get("sampling_rate", 250) *
                eeg_config.get("epoch_length", 30)
            ),
            hidden_dim=model_config.get("hidden_dim", 256),
            num_layers=model_config.get("num_layers", 4),
            num_heads=model_config.get("num_heads", 8),
            dropout=model_config.get("dropout", 0.1),
            latent_dim=512
        )

        self.conditioning_projection = nn.Sequential(
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 512)
        )

        bridge_config = config.get("model", {}).get("pretrained_bridge", {})
        self.use_semantic_bridge = bridge_config.get("enabled", False)
        self.semantic_bridge = None

        if self.use_semantic_bridge:
            from .pretrained_bridge import EEGSemanticBridge
            self.semantic_bridge = EEGSemanticBridge(config)
            weights_path = bridge_config.get("weights_path", None)
            loaded = self.semantic_bridge.load_pretrained_weights(weights_path)
            if bridge_config.get("freeze_backbone", True):
                self.semantic_bridge.finetune_mode()
            logger.info(
                f"EEG编码器: 已启用预训练语义桥接模块 "
                f"(加载{loaded}个预训练参数)"
            )

    def forward(
        self,
        eeg: torch.Tensor,
        return_sequences: bool = False,
        return_context: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if return_sequences:
            latent, sequences = self.encoder(eeg, return_sequences=True)
            conditioning = self.conditioning_projection(latent)
        else:
            latent = self.encoder(eeg, return_sequences=False)
            conditioning = self.conditioning_projection(latent)
            sequences = None

        context_tokens = None
        if self.use_semantic_bridge and self.semantic_bridge is not None:
            conditioning, context_tokens = self.semantic_bridge(
                eeg, original_features=conditioning
            )

        if return_context:
            return conditioning, sequences, context_tokens
        return conditioning, sequences

    def encode_for_generation(
        self,
        eeg: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        conditioning, _, context_tokens = self.forward(
            eeg, return_sequences=False, return_context=True
        )
        return conditioning, context_tokens

    def encode_batch(
        self,
        eegs: torch.Tensor
    ) -> torch.Tensor:
        conditionings = []
        for i in range(eegs.shape[0]):
            eeg = eegs[i:i+1]
            conditioning, _ = self.forward(eeg)
            conditionings.append(conditioning)
        return torch.cat(conditionings, dim=0)
