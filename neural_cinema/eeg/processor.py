import numpy as np
from typing import Optional, Tuple, Dict, Any
from scipy import signal
from scipy.signal import butter, lfilter, filtfilt


class EEGProcessor:
    def __init__(
        self,
        sampling_rate: int = 250,
        n_channels: int = 32,
        low_freq: float = 0.5,
        high_freq: float = 40.0,
        notch_freq: float = 50.0,
    ):
        self.sampling_rate = sampling_rate
        self.n_channels = n_channels
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.notch_freq = notch_freq
        
        self._filters_initialized = False
        self._init_filters()
    
    def _init_filters(self):
        nyquist = 0.5 * self.sampling_rate
        
        self.low = self.low_freq / nyquist
        self.high = self.high_freq / nyquist
        
        self.notch_b, self.notch_a = signal.iirnotch(
            w0=self.notch_freq / nyquist,
            Q=30,
            fs=self.sampling_rate
        )
        
        self._filters_initialized = True
    
    @staticmethod
    def _butter_bandpass(lowcut: float, highcut: float, fs: int, order: int = 5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype="band")
        return b, a
    
    def bandpass_filter(
        self,
        data: np.ndarray,
        lowcut: Optional[float] = None,
        highcut: Optional[float] = None,
        order: int = 5
    ) -> np.ndarray:
        lowcut = lowcut or self.low_freq
        highcut = highcut or self.high_freq
        
        b, a = self._butter_bandpass(lowcut, highcut, self.sampling_rate, order)
        
        if data.ndim == 2:
            filtered = np.zeros_like(data)
            for i in range(data.shape[0]):
                filtered[i] = filtfilt(b, a, data[i])
            return filtered
        else:
            return filtfilt(b, a, data)
    
    def notch_filter(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 2:
            filtered = np.zeros_like(data)
            for i in range(data.shape[0]):
                filtered[i] = filtfilt(self.notch_b, self.notch_a, data[i])
            return filtered
        else:
            return filtfilt(self.notch_b, self.notch_a, data)
    
    def remove_dc_offset(self, data: np.ndarray) -> np.ndarray:
        return data - np.mean(data, axis=-1, keepdims=True)
    
    def normalize(self, data: np.ndarray, method: str = "zscore") -> np.ndarray:
        if method == "zscore":
            mean = np.mean(data, axis=-1, keepdims=True)
            std = np.std(data, axis=-1, keepdims=True) + 1e-8
            return (data - mean) / std
        elif method == "minmax":
            min_val = np.min(data, axis=-1, keepdims=True)
            max_val = np.max(data, axis=-1, keepdims=True) + 1e-8
            return (data - min_val) / (max_val - min_val)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def epochs_to_samples(
        self,
        data: np.ndarray,
        epoch_length: float = 30.0,
        overlap: float = 0.5
    ) -> np.ndarray:
        n_samples_per_epoch = int(epoch_length * self.sampling_rate)
        step = int(n_samples_per_epoch * (1 - overlap))
        
        n_epochs = (data.shape[-1] - n_samples_per_epoch) // step + 1
        
        if data.ndim == 2:
            epochs = np.zeros((n_epochs, data.shape[0], n_samples_per_epoch))
            for i in range(n_epochs):
                start = i * step
                end = start + n_samples_per_epoch
                epochs[i] = data[:, start:end]
        else:
            epochs = np.zeros((n_epochs, n_samples_per_epoch))
            for i in range(n_epochs):
                start = i * step
                end = start + n_samples_per_epoch
                epochs[i] = data[start:end]
        
        return epochs
    
    def preprocess(
        self,
        data: np.ndarray,
        apply_notch: bool = True,
        apply_bandpass: bool = True,
        remove_dc: bool = True,
        normalize: bool = True,
        normalization_method: str = "zscore"
    ) -> np.ndarray:
        processed = data.astype(np.float32)
        
        if remove_dc:
            processed = self.remove_dc_offset(processed)
        
        if apply_notch:
            processed = self.notch_filter(processed)
        
        if apply_bandpass:
            processed = self.bandpass_filter(processed)
        
        if normalize:
            processed = self.normalize(processed, method=normalization_method)
        
        return processed
    
    def extract_bands(
        self,
        data: np.ndarray,
        bands: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> Dict[str, np.ndarray]:
        if bands is None:
            bands = {
                "delta": (0.5, 4.0),
                "theta": (4.0, 8.0),
                "alpha": (8.0, 13.0),
                "beta": (13.0, 30.0),
                "gamma": (30.0, 40.0)
            }
        
        band_data = {}
        for name, (low, high) in bands.items():
            band_data[name] = self.bandpass_filter(data, low, high)
        
        return band_data
