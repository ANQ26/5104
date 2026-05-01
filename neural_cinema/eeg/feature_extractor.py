import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from scipy import signal
from scipy.stats import kurtosis, skew


class FeatureExtractor:
    def __init__(
        self,
        sampling_rate: int = 250,
        n_channels: int = 32,
        feature_dim: int = 512
    ):
        self.sampling_rate = sampling_rate
        self.n_channels = n_channels
        self.feature_dim = feature_dim
        
        self.frequency_bands = {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 40.0)
        }
    
    def extract_time_domain_features(
        self,
        data: np.ndarray
    ) -> Dict[str, np.ndarray]:
        features = {}
        
        features["mean"] = np.mean(data, axis=-1)
        features["std"] = np.std(data, axis=-1)
        features["var"] = np.var(data, axis=-1)
        features["min"] = np.min(data, axis=-1)
        features["max"] = np.max(data, axis=-1)
        features["ptp"] = np.ptp(data, axis=-1)
        features["rms"] = np.sqrt(np.mean(data ** 2, axis=-1))
        features["energy"] = np.sum(data ** 2, axis=-1)
        
        features["kurtosis"] = kurtosis(data, axis=-1)
        features["skewness"] = skew(data, axis=-1)
        
        features["zero_crossings"] = np.sum(
            np.diff(np.signbit(data), axis=-1),
            axis=-1
        )
        
        return features
    
    def extract_frequency_domain_features(
        self,
        data: np.ndarray
    ) -> Dict[str, np.ndarray]:
        features = {}
        
        f, Pxx = signal.welch(
            data,
            fs=self.sampling_rate,
            nperseg=min(1024, data.shape[-1]),
            axis=-1
        )
        
        total_power = np.trapz(Pxx, f, axis=-1)
        features["total_power"] = total_power
        
        for band_name, (low_freq, high_freq) in self.frequency_bands.items():
            freq_mask = (f >= low_freq) & (f <= high_freq)
            
            if Pxx.ndim == 2:
                band_power = np.trapz(Pxx[:, freq_mask], f[freq_mask], axis=-1)
            else:
                band_power = np.trapz(Pxx[freq_mask], f[freq_mask])
            
            features[f"{band_name}_power"] = band_power
            features[f"{band_name}_relative"] = band_power / (total_power + 1e-8)
        
        freq_reshaped = f.reshape(1, -1) if Pxx.ndim == 2 else f
        spectral_centroid = np.sum(freq_reshaped * Pxx, axis=-1) / (np.sum(Pxx, axis=-1) + 1e-8)
        features["spectral_centroid"] = spectral_centroid
        
        cumulative = np.cumsum(Pxx, axis=-1)
        total = np.sum(Pxx, axis=-1, keepdims=True) + 1e-8
        spectral_entropy = -np.sum((Pxx / total) * np.log2(Pxx / total + 1e-10), axis=-1)
        features["spectral_entropy"] = spectral_entropy
        
        return features
    
    def extract_connectivity_features(
        self,
        data: np.ndarray
    ) -> Dict[str, np.ndarray]:
        features = {}
        
        if data.ndim == 2 and data.shape[0] > 1:
            n_channels = data.shape[0]
            
            coherence_matrix = np.zeros((n_channels, n_channels))
            
            for i in range(n_channels):
                for j in range(i + 1, n_channels):
                    f, Cxy = signal.coherence(
                        data[i], data[j],
                        fs=self.sampling_rate,
                        nperseg=min(256, data.shape[-1])
                    )
                    coherence_matrix[i, j] = np.mean(Cxy)
                    coherence_matrix[j, i] = coherence_matrix[i, j]
            
            mean_coherence = np.mean(coherence_matrix[np.triu_indices(n_channels, k=1)])
            features["mean_coherence"] = np.array([mean_coherence])
            
            correlation_matrix = np.corrcoef(data)
            mean_correlation = np.mean(
                correlation_matrix[np.triu_indices(n_channels, k=1)]
            )
            features["mean_correlation"] = np.array([mean_correlation])
        
        return features
    
    def extract_wavelet_features(
        self,
        data: np.ndarray,
        scales: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        features = {}
        
        if scales is None:
            scales = np.arange(1, 64)
        
        if data.ndim == 2:
            wavelet_features = []
            for i in range(data.shape[0]):
                coef, _ = signal.cwt(data[i], signal.ricker, scales)
                wavelet_features.append(np.mean(coef, axis=-1))
            features["wavelet_energy"] = np.array(wavelet_features)
        else:
            coef, _ = signal.cwt(data, signal.ricker, scales)
            features["wavelet_energy"] = np.mean(coef, axis=-1)
        
        return features
    
    def extract_all_features(
        self,
        data: np.ndarray,
        include_connectivity: bool = True,
        include_wavelet: bool = True
    ) -> np.ndarray:
        time_features = self.extract_time_domain_features(data)
        freq_features = self.extract_frequency_domain_features(data)
        
        all_features = []
        
        for feat_dict in [time_features, freq_features]:
            for key, value in feat_dict.items():
                if value.ndim == 1:
                    all_features.append(value.reshape(-1, 1) if data.ndim == 2 else value)
                else:
                    all_features.append(value)
        
        if include_connectivity and data.ndim == 2 and data.shape[0] > 1:
            conn_features = self.extract_connectivity_features(data)
            for key, value in conn_features.items():
                all_features.append(value)
        
        if include_wavelet:
            wavelet_features = self.extract_wavelet_features(data)
            all_features.append(wavelet_features["wavelet_energy"])
        
        if data.ndim == 2:
            flattened = []
            for feat in all_features:
                if feat.ndim == 2:
                    flattened.append(feat.flatten())
                else:
                    flattened.append(feat)
            feature_vector = np.concatenate(flattened)
        else:
            feature_vector = np.concatenate(all_features)
        
        return feature_vector
    
    def extract_batch_features(
        self,
        epochs: np.ndarray,
        **kwargs
    ) -> np.ndarray:
        n_epochs = epochs.shape[0]
        features_list = []
        
        for i in range(n_epochs):
            epoch_data = epochs[i]
            features = self.extract_all_features(epoch_data, **kwargs)
            features_list.append(features)
        
        return np.array(features_list)
    
    def reduce_features(
        self,
        features: np.ndarray,
        target_dim: Optional[int] = None
    ) -> np.ndarray:
        if target_dim is None:
            target_dim = self.feature_dim
        
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)
        
        n_components = min(target_dim, scaled_features.shape[1])
        pca = PCA(n_components=n_components)
        reduced_features = pca.fit_transform(scaled_features)
        
        if reduced_features.shape[1] < target_dim:
            padding = np.zeros((reduced_features.shape[0], target_dim - reduced_features.shape[1]))
            reduced_features = np.concatenate([reduced_features, padding], axis=-1)
        
        return reduced_features
