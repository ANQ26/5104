from .config import load_config, get_config
from .eeg import EEGProcessor, REMDetector, FeatureExtractor, EEGSemanticBridge
from .generative import DreamDiffuser, VideoGenerator
from .data import EEGDataset, DataModule
from .trainer import Trainer
from .inference import InferenceEngine
from .lora import apply_lora, LoRALinear, LoRAConv2d, apply_qlora, QLoRALinear, apply_gradient_checkpointing, estimate_memory_usage

__version__ = "0.3.0"
__all__ = [
    "load_config",
    "get_config",
    "EEGProcessor",
    "REMDetector",
    "FeatureExtractor",
    "EEGSemanticBridge",
    "DreamDiffuser",
    "VideoGenerator",
    "EEGDataset",
    "DataModule",
    "Trainer",
    "InferenceEngine",
    "apply_lora",
    "LoRALinear",
    "LoRAConv2d",
    "apply_qlora",
    "QLoRALinear",
    "apply_gradient_checkpointing",
    "estimate_memory_usage",
]
