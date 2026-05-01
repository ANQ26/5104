from .config import load_config, get_config
from .eeg import EEGProcessor, REMDetector, FeatureExtractor
from .generative import DreamDiffuser, VideoGenerator
from .data import EEGDataset, DataModule
from .trainer import Trainer
from .inference import InferenceEngine

__version__ = "0.1.0"
__all__ = [
    "load_config",
    "get_config",
    "EEGProcessor",
    "REMDetector",
    "FeatureExtractor",
    "DreamDiffuser",
    "VideoGenerator",
    "EEGDataset",
    "DataModule",
    "Trainer",
    "InferenceEngine",
]
