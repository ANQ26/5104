import torch
from torch.utils.data import DataLoader, random_split
from typing import Optional, Tuple, Dict, Any
from .dataset import EEGDataset, SyntheticEEGDataset, FileEEGDataset, DreamDataset


class DataModule:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1
    ):
        self.config = config or {}
        
        data_config = self.config.get("data", {})
        training_config = self.config.get("training", {})
        
        self.batch_size = training_config.get("batch_size", batch_size)
        self.num_workers = data_config.get("num_workers", num_workers)
        self.pin_memory = data_config.get("pin_memory", pin_memory)
        self.train_split = data_config.get("train_split", train_split)
        self.val_split = data_config.get("val_split", val_split)
        self.test_split = data_config.get("test_split", test_split)
        
        self.train_dataset: Optional[EEGDataset] = None
        self.val_dataset: Optional[EEGDataset] = None
        self.test_dataset: Optional[EEGDataset] = None
        
        self._datasets_initialized = False
    
    def setup(
        self,
        stage: Optional[str] = None,
        use_synthetic: bool = True,
        synthetic_samples: int = 1000,
        data_path: Optional[str] = None
    ):
        if self._datasets_initialized:
            return
        
        if use_synthetic:
            full_dataset = self._create_synthetic_dataset(synthetic_samples)
        elif data_path is not None:
            full_dataset = self._create_file_dataset(data_path)
        else:
            raise ValueError("Either use_synthetic must be True or data_path must be provided")
        
        self._split_dataset(full_dataset)
        self._datasets_initialized = True
    
    def _create_synthetic_dataset(self, n_samples: int) -> EEGDataset:
        eeg_config = self.config.get("eeg", {})
        model_config = self.config.get("model", {}).get("diffusion", {})
        
        n_channels = eeg_config.get("n_channels", 32)
        sampling_rate = eeg_config.get("sampling_rate", 250)
        epoch_length = eeg_config.get("epoch_length", 30)
        n_timepoints = int(sampling_rate * epoch_length)
        image_size = model_config.get("image_size", 256)
        
        return SyntheticEEGDataset(
            n_samples=n_samples,
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            sampling_rate=sampling_rate,
            include_rem_labels=True,
            image_size=image_size,
            include_dummy_images=True
        )
    
    def _create_file_dataset(self, data_path: str) -> EEGDataset:
        eeg_config = self.config.get("eeg", {})
        model_config = self.config.get("model", {}).get("diffusion", {})
        
        n_channels = eeg_config.get("n_channels", 32)
        sampling_rate = eeg_config.get("sampling_rate", 250)
        epoch_length = eeg_config.get("epoch_length", 30)
        n_timepoints = int(sampling_rate * epoch_length)
        
        return FileEEGDataset(
            data_path=data_path,
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            preprocess=True,
            include_images=True
        )
    
    def _split_dataset(self, full_dataset: EEGDataset):
        total_size = len(full_dataset)
        
        train_size = int(total_size * self.train_split)
        val_size = int(total_size * self.val_split)
        test_size = total_size - train_size - val_size
        
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
    
    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before accessing dataloaders")
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True
        )
    
    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before accessing dataloaders")
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False
        )
    
    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("Call setup() before accessing dataloaders")
        
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False
        )
    
    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        return self.train_dataloader(), self.val_dataloader(), self.test_dataloader()
