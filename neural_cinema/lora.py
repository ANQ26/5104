import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Set, Tuple
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import math
import logging

logger = logging.getLogger("NeuralCinema")


class LoRALinear(nn.Module):
    def __init__(
        self,
        original: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        in_features = original.in_features
        out_features = original.out_features

        self.lora_A = nn.Parameter(torch.zeros(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        for param in self.original.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_out = self.original(x)
        lora_out = self.lora_dropout(x) @ self.lora_A @ self.lora_B
        return original_out + self.scale * lora_out

    def merge_weights(self):
        with torch.no_grad():
            self.original.weight.add_(
                (self.lora_B.T @ self.lora_A.T) * self.scale
            )

    def unmerge_weights(self):
        with torch.no_grad():
            self.original.weight.sub_(
                (self.lora_B.T @ self.lora_A.T) * self.scale
            )


class LoRAConv2d(nn.Module):
    def __init__(
        self,
        original: nn.Conv2d,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.original = original
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        in_channels = original.in_channels
        out_channels = original.out_channels
        kernel_size = original.kernel_size

        self.lora_A = nn.Parameter(
            torch.zeros(rank, in_channels, *kernel_size)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_channels, rank, 1, 1)
        )
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        for param in self.original.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_out = self.original(x)
        lora_mid = F.conv2d(
            x, self.lora_A,
            stride=self.original.stride,
            padding=self.original.padding,
            dilation=self.original.dilation,
            groups=self.original.groups
        )
        lora_out = F.conv2d(lora_mid, self.lora_B)
        return original_out + self.scale * lora_out


def apply_lora(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0
) -> nn.Module:
    if target_modules is None:
        target_modules = ["qkv", "proj", "q_proj", "v_proj", "k_proj"]

    target_set = set(target_modules)
    replaced = 0

    for name, module in list(model.named_modules()):
        for attr_name in list(vars(module).keys()):
            pass

    for parent_name, parent_module in list(model.named_modules()):
        for child_name, child_module in list(parent_module.named_children()):
            if not _matches_target(child_name, target_set):
                continue

            if isinstance(child_module, nn.Linear):
                lora_layer = LoRALinear(
                    child_module, rank=rank, alpha=alpha, dropout=dropout
                )
                setattr(parent_module, child_name, lora_layer)
                replaced += 1

            elif isinstance(child_module, nn.Conv2d):
                if child_module.kernel_size[0] <= 3:
                    lora_layer = LoRAConv2d(
                        child_module, rank=rank, alpha=alpha, dropout=dropout
                    )
                    setattr(parent_module, child_name, lora_layer)
                    replaced += 1

    logger.info(f"LoRA: 已对 {replaced} 个层注入低秩适配器 (rank={rank}, alpha={alpha})")
    return model


def _matches_target(name: str, targets: Set[str]) -> bool:
    for target in targets:
        if target in name:
            return True
    return False


def freeze_backbone(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_lora(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    params = []
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            params.append(param)
    return params


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    state = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            state[name] = param.data.clone()
    return state


def load_lora_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    model_state = model.state_dict()
    for name, tensor in state_dict.items():
        if name in model_state:
            model_state[name].copy_(tensor)


def print_trainable_parameters(model: nn.Module, model_name: str = "Model") -> Tuple[int, int, float]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = trainable_params / total_params * 100 if total_params > 0 else 0

    logger.info(
        f"{model_name}: 可训练参数 {trainable_params:,} / 总参数 {total_params:,} "
        f"({ratio:.2f}%)"
    )
    return trainable_params, total_params, ratio


class GradientCheckpointWrapper(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled():
            return grad_checkpoint(self.module, *args, use_reentrant=False, **kwargs)
        return self.module(*args, **kwargs)


def apply_gradient_checkpointing(model: nn.Module, target_classes: Optional[List[str]] = None) -> int:
    if target_classes is None:
        target_classes = ["TransformerEncoderBlock", "EnhancedTransformerBlock", "ResidualBlock"]

    wrapped = 0
    for parent_name, parent_module in list(model.named_modules()):
        for child_name, child_module in list(parent_module.named_children()):
            if child_module.__class__.__name__ in target_classes:
                wrapper = GradientCheckpointWrapper(child_module)
                setattr(parent_module, child_name, wrapper)
                wrapped += 1

    logger.info(f"梯度检查点: 已对 {wrapped} 个模块启用 (显存节约约40-60%)")
    return wrapped


class QuantizedLinear(nn.Module):
    def __init__(self, original: nn.Linear, bits: int = 8):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.bits = bits

        weight = original.weight.data.float()
        self.register_buffer("weight_scale", weight.abs().max(dim=1, keepdim=True).values / (2 ** (bits - 1) - 1))
        quantized = torch.round(weight / self.weight_scale).clamp(
            -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        ).to(torch.int8)
        self.register_buffer("weight_quantized", quantized)

        if original.bias is not None:
            self.register_buffer("bias", original.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_quantized.float() * self.weight_scale
        return F.linear(x, weight, self.bias)


class QLoRALinear(nn.Module):
    def __init__(
        self,
        original: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        quantize_bits: int = 8
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        self.quantized_base = QuantizedLinear(original, bits=quantize_bits)

        in_features = original.in_features
        out_features = original.out_features

        self.lora_A = nn.Parameter(torch.zeros(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.quantized_base(x)
        lora_out = self.lora_dropout(x) @ self.lora_A @ self.lora_B
        return base_out + self.scale * lora_out


def apply_qlora(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    quantize_bits: int = 8
) -> nn.Module:
    if target_modules is None:
        target_modules = ["qkv", "proj", "q_proj", "v_proj", "k_proj"]

    target_set = set(target_modules)
    replaced = 0

    for parent_name, parent_module in list(model.named_modules()):
        for child_name, child_module in list(parent_module.named_children()):
            if not _matches_target(child_name, target_set):
                continue

            if isinstance(child_module, nn.Linear):
                qlora_layer = QLoRALinear(
                    child_module, rank=rank, alpha=alpha,
                    dropout=dropout, quantize_bits=quantize_bits
                )
                setattr(parent_module, child_name, qlora_layer)
                replaced += 1

    logger.info(
        f"QLoRA: 已对 {replaced} 个层注入量化低秩适配器 "
        f"(rank={rank}, alpha={alpha}, {quantize_bits}bit量化)"
    )
    return model


def estimate_memory_usage(model: nn.Module) -> Dict[str, float]:
    total_bytes = 0
    trainable_bytes = 0
    quantized_bytes = 0

    for name, param in model.named_parameters():
        param_bytes = param.numel() * param.element_size()
        total_bytes += param_bytes
        if param.requires_grad:
            trainable_bytes += param_bytes

    for name, buf in model.named_buffers():
        buf_bytes = buf.numel() * buf.element_size()
        if "quantized" in name:
            quantized_bytes += buf_bytes
        total_bytes += buf_bytes

    mb = 1024 * 1024
    return {
        "total_mb": total_bytes / mb,
        "trainable_mb": trainable_bytes / mb,
        "quantized_mb": quantized_bytes / mb,
        "optimizer_state_mb": trainable_bytes * 2 / mb,
        "estimated_training_mb": (total_bytes + trainable_bytes * 3) / mb,
    }
