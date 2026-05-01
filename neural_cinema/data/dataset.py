import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Dict, Any, List
from pathlib import Path
import json
from abc import ABC, abstractmethod


class EEGDataset(Dataset, ABC):
    @abstractmethod
    def __len__(self) -> int:
        pass
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pass


class SyntheticEEGDataset(EEGDataset):
    def __init__(
        self,
        n_samples: int = 1000,
        n_channels: int = 32,
        n_timepoints: int = 7500,
        sampling_rate: int = 250,
        include_rem_labels: bool = True,
        image_size: int = 256,
        include_dummy_images: bool = True
    ):
        self.n_samples = n_samples
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.sampling_rate = sampling_rate
        self.include_rem_labels = include_rem_labels
        self.image_size = image_size
        self.include_dummy_images = include_dummy_images
        
        self._generate_synthetic_data()
    
    def _generate_synthetic_data(self):
        self.eeg_data = []
        self.rem_labels = []
        self.dummy_images = []
        
        for i in range(self.n_samples):
            eeg = self._generate_eeg_epoch(i)
            self.eeg_data.append(eeg)
            
            if self.include_rem_labels:
                is_rem = np.random.choice([0, 1], p=[0.7, 0.3])
                self.rem_labels.append(is_rem)
            
            if self.include_dummy_images:
                image = self._generate_dummy_image(i)
                self.dummy_images.append(image)
        
        self.eeg_data = np.array(self.eeg_data)
        if self.include_rem_labels:
            self.rem_labels = np.array(self.rem_labels)
        if self.include_dummy_images:
            self.dummy_images = np.array(self.dummy_images)
    
    def _generate_eeg_epoch(self, idx: int) -> np.ndarray:
        t = np.linspace(0, self.n_timepoints / self.sampling_rate, self.n_timepoints)
        
        eeg = np.zeros((self.n_channels, self.n_timepoints))
        
        delta_freq = np.random.uniform(0.5, 4.0, self.n_channels)
        theta_freq = np.random.uniform(4.0, 8.0, self.n_channels)
        alpha_freq = np.random.uniform(8.0, 13.0, self.n_channels)
        beta_freq = np.random.uniform(13.0, 30.0, self.n_channels)
        
        for ch in range(self.n_channels):
            delta = np.sin(2 * np.pi * delta_freq[ch] * t) * np.random.uniform(0.1, 0.5)
            theta = np.sin(2 * np.pi * theta_freq[ch] * t) * np.random.uniform(0.05, 0.3)
            alpha = np.sin(2 * np.pi * alpha_freq[ch] * t) * np.random.uniform(0.05, 0.4)
            beta = np.sin(2 * np.pi * beta_freq[ch] * t) * np.random.uniform(0.02, 0.2)
            
            noise = np.random.normal(0, 0.05, self.n_timepoints)
            
            eeg[ch] = delta + theta + alpha + beta + noise
        
        eeg = (eeg - np.mean(eeg, axis=-1, keepdims=True)) / (np.std(eeg, axis=-1, keepdims=True) + 1e-8)
        
        return eeg.astype(np.float32)
    
    def _generate_dummy_image(self, idx: int) -> np.ndarray:
        x = np.linspace(-1, 1, self.image_size)
        y = np.linspace(-1, 1, self.image_size)
        xx, yy = np.meshgrid(x, y)
        
        freq = 2 + (idx % 10) * 0.3
        phase = idx * 0.1
        
        image = np.zeros((3, self.image_size, self.image_size), dtype=np.float32)
        image[0] = np.sin(freq * np.pi * xx + phase) * np.cos(freq * np.pi * yy + phase)
        image[1] = np.sin(freq * np.pi * yy + phase + np.pi/3)
        image[2] = np.cos(freq * np.pi * xx + phase + np.pi/6)
        
        image = (image + 1) / 2
        image = image * 2 - 1
        
        return image
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = {
            "eeg": torch.tensor(self.eeg_data[idx], dtype=torch.float32),
            "idx": torch.tensor(idx, dtype=torch.long)
        }
        
        if self.include_rem_labels:
            sample["is_rem"] = torch.tensor(self.rem_labels[idx], dtype=torch.float32)
        
        if self.include_dummy_images:
            sample["image"] = torch.tensor(self.dummy_images[idx], dtype=torch.float32)
        
        return sample


class FileEEGDataset(EEGDataset):
    def __init__(
        self,
        data_path: str,
        file_pattern: str = "*.npz",
        n_channels: int = 32,
        n_timepoints: int = 7500,
        preprocess: bool = True,
        include_images: bool = False
    ):
        self.data_path = Path(data_path)
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.preprocess = preprocess
        self.include_images = include_images
        
        self.data_files = sorted(self.data_path.glob(file_pattern))
        
        if len(self.data_files) == 0:
            raise ValueError(f"No files found in {data_path} with pattern {file_pattern}")
        
        self._load_metadata()
    
    def _load_metadata(self):
        self.sample_indices = []
        
        for file_idx, data_file in enumerate(self.data_files):
            data = np.load(data_file)
            n_samples = data["eeg"].shape[0]
            
            for sample_idx in range(n_samples):
                self.sample_indices.append((file_idx, sample_idx))
        
        self._cached_data = {}
    
    def _load_file(self, file_idx: int) -> Dict[str, np.ndarray]:
        if file_idx in self._cached_data:
            return self._cached_data[file_idx]
        
        data_file = self.data_files[file_idx]
        data = np.load(data_file)
        
        result = {
            "eeg": data["eeg"].astype(np.float32)
        }
        
        if "rem_labels" in data:
            result["rem_labels"] = data["rem_labels"].astype(np.float32)
        
        if "images" in data and self.include_images:
            result["images"] = data["images"].astype(np.float32)
        
        self._cached_data[file_idx] = result
        
        if len(self._cached_data) > 10:
            oldest_key = next(iter(self._cached_data.keys()))
            del self._cached_data[oldest_key]
        
        return result
    
    def _preprocess_eeg(self, eeg: np.ndarray) -> np.ndarray:
        if not self.preprocess:
            return eeg
        
        eeg = eeg - np.mean(eeg, axis=-1, keepdims=True)
        eeg = eeg / (np.std(eeg, axis=-1, keepdims=True) + 1e-8)
        
        return eeg
    
    def __len__(self) -> int:
        return len(self.sample_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        file_idx, sample_idx = self.sample_indices[idx]
        
        data = self._load_file(file_idx)
        
        eeg = data["eeg"][sample_idx]
        eeg = self._preprocess_eeg(eeg)
        
        sample = {
            "eeg": torch.tensor(eeg, dtype=torch.float32),
            "idx": torch.tensor(idx, dtype=torch.long),
            "file_idx": torch.tensor(file_idx, dtype=torch.long),
            "sample_idx": torch.tensor(sample_idx, dtype=torch.long)
        }
        
        if "rem_labels" in data:
            sample["is_rem"] = torch.tensor(data["rem_labels"][sample_idx], dtype=torch.float32)
        
        if "images" in data:
            sample["image"] = torch.tensor(data["images"][sample_idx], dtype=torch.float32)
        
        return sample


class DreamDataset(EEGDataset):
    def __init__(
        self,
        eeg_dataset: EEGDataset,
        return_pairs: bool = True
    ):
        self.eeg_dataset = eeg_dataset
        self.return_pairs = return_pairs
    
    def __len__(self) -> int:
        return len(self.eeg_dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.eeg_dataset[idx]
        
        if self.return_pairs and "image" in sample:
            return {
                "eeg": sample["eeg"],
                "image": sample["image"],
                "idx": sample["idx"]
            }
        
        return sample
