import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from scipy import signal
from dataclasses import dataclass


@dataclass
class REMDetectionResult:
    is_rem: bool
    confidence: float
    epoch_index: int
    timestamp: float
    features: Dict[str, float]
    stage_label: str


class REMDetector:
    def __init__(
        self,
        sampling_rate: int = 250,
        eog_threshold: float = 1.5,
        emg_threshold: float = 0.3,
        theta_band: Tuple[float, float] = (4.0, 8.0),
        alpha_band: Tuple[float, float] = (8.0, 13.0),
        beta_band: Tuple[float, float] = (13.0, 30.0),
    ):
        self.sampling_rate = sampling_rate
        self.eog_threshold = eog_threshold
        self.emg_threshold = emg_threshold
        self.theta_band = theta_band
        self.alpha_band = alpha_band
        self.beta_band = beta_band
        
        self.sleep_stages = {
            "W": "Wake",
            "N1": "NREM Stage 1",
            "N2": "NREM Stage 2",
            "N3": "NREM Stage 3 (Deep Sleep)",
            "R": "REM Sleep",
            "?": "Unknown"
        }
    
    def compute_band_power(
        self,
        data: np.ndarray,
        freq_range: Tuple[float, float]
    ) -> float:
        f, Pxx = signal.welch(
            data,
            fs=self.sampling_rate,
            nperseg=min(1024, len(data)),
            scaling="density"
        )
        
        freq_mask = (f >= freq_range[0]) & (f <= freq_range[1])
        band_power = np.trapz(Pxx[freq_mask], f[freq_mask])
        
        return float(band_power)
    
    def compute_relative_band_power(
        self,
        data: np.ndarray,
        freq_range: Tuple[float, float],
        total_range: Tuple[float, float] = (0.5, 40.0)
    ) -> float:
        band_power = self.compute_band_power(data, freq_range)
        total_power = self.compute_band_power(data, total_range)
        
        if total_power > 0:
            return band_power / total_power
        return 0.0
    
    def compute_eog_activity(self, eog_data: np.ndarray) -> float:
        if eog_data.ndim == 2:
            eog_data = eog_data[0]
        
        diff = np.abs(np.diff(eog_data))
        mean_diff = np.mean(diff)
        std_diff = np.std(diff)
        
        rapid_movements = np.sum(diff > mean_diff + 2 * std_diff)
        
        return float(rapid_movements / len(diff))
    
    def compute_emg_activity(self, emg_data: np.ndarray) -> float:
        if emg_data.ndim == 2:
            emg_data = emg_data[0]
        
        rms = np.sqrt(np.mean(emg_data ** 2))
        return float(rms)
    
    def compute_spectral_features(
        self,
        eeg_data: np.ndarray
    ) -> Dict[str, float]:
        if eeg_data.ndim == 2:
            features = {}
            for i in range(eeg_data.shape[0]):
                ch_features = self.compute_spectral_features(eeg_data[i])
                for key, value in ch_features.items():
                    if key not in features:
                        features[key] = []
                    features[key].append(value)
            
            return {k: float(np.mean(v)) for k, v in features.items()}
        
        theta_power = self.compute_relative_band_power(eeg_data, self.theta_band)
        alpha_power = self.compute_relative_band_power(eeg_data, self.alpha_band)
        beta_power = self.compute_relative_band_power(eeg_data, self.beta_band)
        delta_power = self.compute_relative_band_power(eeg_data, (0.5, 4.0))
        
        theta_alpha_ratio = theta_power / (alpha_power + 1e-8)
        delta_theta_ratio = delta_power / (theta_power + 1e-8)
        
        f, Pxx = signal.welch(
            eeg_data,
            fs=self.sampling_rate,
            nperseg=min(1024, len(eeg_data))
        )
        spectral_entropy = self._compute_spectral_entropy(Pxx)
        
        return {
            "theta_power": theta_power,
            "alpha_power": alpha_power,
            "beta_power": beta_power,
            "delta_power": delta_power,
            "theta_alpha_ratio": theta_alpha_ratio,
            "delta_theta_ratio": delta_theta_ratio,
            "spectral_entropy": spectral_entropy
        }
    
    def _compute_spectral_entropy(self, power_spectrum: np.ndarray) -> float:
        power_spectrum = power_spectrum / (np.sum(power_spectrum) + 1e-8)
        entropy = -np.sum(power_spectrum * np.log2(power_spectrum + 1e-10))
        return float(entropy)
    
    def detect_rem(
        self,
        eeg_data: np.ndarray,
        eog_data: Optional[np.ndarray] = None,
        emg_data: Optional[np.ndarray] = None,
        epoch_index: int = 0,
        timestamp: float = 0.0
    ) -> REMDetectionResult:
        features = self.compute_spectral_features(eeg_data)
        
        eog_activity = 0.0
        if eog_data is not None:
            eog_activity = self.compute_eog_activity(eog_data)
        features["eog_activity"] = eog_activity
        
        emg_activity = 1.0
        if emg_data is not None:
            emg_activity = self.compute_emg_activity(emg_data)
        features["emg_activity"] = emg_activity
        
        rem_score = 0.0
        rem_score += features["theta_alpha_ratio"] * 0.3
        rem_score += features["beta_power"] * 0.2
        rem_score += (1.0 - features["delta_theta_ratio"]) * 0.2
        rem_score += eog_activity * 0.2
        rem_score += (1.0 - emg_activity) * 0.1
        
        confidence = min(1.0, max(0.0, rem_score / 2.0))
        is_rem = confidence > 0.5
        
        stage_label = self._determine_sleep_stage(features, is_rem)
        
        return REMDetectionResult(
            is_rem=is_rem,
            confidence=confidence,
            epoch_index=epoch_index,
            timestamp=timestamp,
            features=features,
            stage_label=stage_label
        )
    
    def _determine_sleep_stage(
        self,
        features: Dict[str, float],
        is_rem: bool
    ) -> str:
        if features.get("alpha_power", 0) > 0.3:
            return "W"
        
        if is_rem:
            return "R"
        
        if features.get("delta_power", 0) > 0.5:
            return "N3"
        
        if features.get("theta_alpha_ratio", 0) > 1.0:
            return "N1"
        
        return "N2"
    
    def detect_batch(
        self,
        epochs: np.ndarray,
        eog_epochs: Optional[np.ndarray] = None,
        emg_epochs: Optional[np.ndarray] = None,
        epoch_duration: float = 30.0
    ) -> List[REMDetectionResult]:
        results = []
        
        for i in range(epochs.shape[0]):
            eeg_data = epochs[i]
            eog_data = eog_epochs[i] if eog_epochs is not None else None
            emg_data = emg_epochs[i] if emg_epochs is not None else None
            timestamp = i * epoch_duration
            
            result = self.detect_rem(
                eeg_data=eog_data,
                eog_data=eog_data,
                emg_data=emg_data,
                epoch_index=i,
                timestamp=timestamp
            )
            results.append(result)
        
        return results
    
    def find_rem_periods(
        self,
        detection_results: List[REMDetectionResult],
        min_consecutive: int = 3
    ) -> List[Tuple[int, int]]:
        rem_periods = []
        current_start = None
        
        for i, result in enumerate(detection_results):
            if result.is_rem:
                if current_start is None:
                    current_start = i
            else:
                if current_start is not None:
                    if i - current_start >= min_consecutive:
                        rem_periods.append((current_start, i - 1))
                    current_start = None
        
        if current_start is not None:
            if len(detection_results) - current_start >= min_consecutive:
                rem_periods.append((current_start, len(detection_results) - 1))
        
        return rem_periods
