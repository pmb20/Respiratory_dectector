"""
Preprocess respiratory audio data for ML training
"""

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
from scipy import signal
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class AudioPreprocessor:
    """Preprocess respiratory audio data"""
    
    def __init__(self, sampling_rate=22050, duration=5):
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
    def extract_features(self, audio_path):
        """Extract features from audio file"""
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=self.sampling_rate, duration=self.duration)
            
            # If audio is shorter than duration, pad it
            if len(y) < self.sampling_rate * self.duration:
                padding = self.sampling_rate * self.duration - len(y)
                y = np.pad(y, (0, padding), mode='constant')
            
            features = {}
            
            # 1. Time-domain features
            features.update(self._extract_time_features(y))
            
            # 2. Frequency-domain features
            features.update(self._extract_frequency_features(y, sr))
            
            # 3. Spectral features
            features.update(self._extract_spectral_features(y, sr))
            
            # 4. MFCC features (Mel-frequency cepstral coefficients)
            features.update(self._extract_mfcc_features(y, sr))
            
            # 5. Disease-specific features
            features.update(self._extract_disease_features(y, sr))
            
            return features
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    def _extract_time_features(self, y):
        """Extract time-domain features"""
        return {
            'amplitude_mean': np.mean(np.abs(y)),
            'amplitude_std': np.std(y),
            'amplitude_max': np.max(np.abs(y)),
            'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)),
            'energy': np.sum(y**2) / len(y),
            'entropy': self._signal_entropy(y),
        }
    
    def _extract_frequency_features(self, y, sr):
        """Extract frequency-domain features"""
        # Compute FFT
        n = len(y)
        freqs = np.fft.rfftfreq(n, 1/sr)
        fft_values = np.abs(np.fft.rfft(y))
        
        # Find peaks in frequency spectrum
        peaks, properties = signal.find_peaks(fft_values, prominence=0.1)
        
        if len(peaks) > 0:
            dominant_freq = freqs[peaks[np.argmax(properties['prominences'])]]
            peak_prominence = np.max(properties['prominences'])
        else:
            dominant_freq = 0
            peak_prominence = 0
        
        return {
            'dominant_frequency': dominant_freq,
            'spectral_centroid': np.sum(freqs * fft_values) / np.sum(fft_values) if np.sum(fft_values) > 0 else 0,
            'spectral_bandwidth': np.sqrt(np.sum((freqs - dominant_freq)**2 * fft_values) / np.sum(fft_values)) if np.sum(fft_values) > 0 else 0,
            'peak_prominence': peak_prominence,
            'spectral_rolloff': librosa.feature.spectral_rolloff(y=y, sr=sr)[0, 0],
        }
    
    def _extract_spectral_features(self, y, sr):
        """Extract spectral features"""
        # Compute spectrogram
        D = np.abs(librosa.stft(y))
        
        return {
            'spectral_contrast_mean': np.mean(librosa.feature.spectral_contrast(y=y, sr=sr)),
            'spectral_flatness': np.mean(librosa.feature.spectral_flatness(y=y)),
            'chroma_mean': np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
        }
    
    def _extract_mfcc_features(self, y, sr, n_mfcc=13):
        """Extract MFCC features"""
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        
        features = {}
        for i in range(n_mfcc):
            features[f'mfcc_{i}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i}_std'] = np.std(mfccs[i])
        
        # Add delta features
        mfcc_delta = librosa.feature.delta(mfccs)
        for i in range(min(5, n_mfcc)):
            features[f'mfcc_delta_{i}_mean'] = np.mean(mfcc_delta[i])
        
        return features
    
    def _extract_disease_features(self, y, sr):
        """Extract disease-specific features"""
        # Wheezing detection (400-1000 Hz)
        D = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        
        wheezing_mask = (freqs >= 400) & (freqs <= 1000)
        wheezing_energy = np.mean(D[wheezing_mask, :]) if np.any(wheezing_mask) else 0
        
        # Crackles detection (short, explosive sounds)
        y_filtered = librosa.effects.preemphasis(y)
        energy = librosa.feature.rms(y=y_filtered)[0]
        energy_diff = np.diff(energy)
        crackle_score = np.sum(np.abs(energy_diff) > 2 * np.std(energy_diff))
        
        # Rhonchi detection (low frequency, 150-300 Hz)
        rhonchi_mask = (freqs >= 150) & (freqs <= 300)
        rhonchi_energy = np.mean(D[rhonchi_mask, :]) if np.any(rhonchi_mask) else 0
        
        # Breathing rate estimation
        envelope = np.abs(signal.hilbert(y))
        peaks, _ = signal.find_peaks(envelope, distance=sr//3, prominence=0.05)
        breathing_rate = (len(peaks) / (len(y) / sr)) * 60 if len(y) > 0 else 0
        
        return {
            'wheezing_energy': wheezing_energy,
            'crackle_score': crackle_score,
            'rhonchi_energy': rhonchi_energy,
            'breathing_rate': breathing_rate,
            'inhale_exhale_ratio': self._estimate_inhale_exhale_ratio(y, sr),
        }
    
    def _estimate_inhale_exhale_ratio(self, y, sr):
        """Estimate inhale to exhale ratio"""
        # Simplified estimation
        envelope = np.abs(signal.hilbert(y))
        peaks, properties = signal.find_peaks(envelope, prominence=0.1)
        
        if len(peaks) < 2:
            return 0.5
        
        # Estimate based on peak properties
        return np.clip(np.mean(properties['prominences']) / np.max(properties['prominences']), 0.2, 0.8)
    
    def _signal_entropy(self, y):
        """Calculate signal entropy"""
        hist, _ = np.histogram(y, bins=50, density=True)
        hist = hist[hist > 0]
        return -np.sum(hist * np.log2(hist))
    
    def load_and_preprocess_dataset(self, data_dir, metadata_file):
        """Load and preprocess entire dataset"""
        print("📊 Loading and preprocessing dataset...")
        
        # Load metadata
        metadata = pd.read_csv(f"{data_dir}/{metadata_file}")
        
        features_list = []
        labels = []
        
        for idx, row in metadata.iterrows():
            audio_path = f"{data_dir}/audio/{row['file_name']}"
            
            if os.path.exists(audio_path):
                # Extract features
                features = self.extract_features(audio_path)
                
                if features is not None:
                    features_list.append(features)
                    labels.append(row['disease'])
            
            # Progress indicator
            if (idx + 1) % 100 == 0:
                print(f"Processed {idx + 1}/{len(metadata)} files")
        
        # Convert to DataFrame
        features_df = pd.DataFrame(features_list)
        features_df['label'] = labels
        
        print(f"✅ Preprocessed {len(features_df)} samples")
        print(f"Classes distribution: {features_df['label'].value_counts().to_dict()}")
        
        return features_df
    
    def prepare_training_data(self, features_df, test_size=0.2):
        """Prepare data for training"""
        # Separate features and labels
        X = features_df.drop('label', axis=1)
        y = features_df['label']
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Handle missing values
        X = X.fillna(0)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Testing samples: {X_test.shape[0]}")
        print(f"Features: {X_train.shape[1]}")
        print(f"Classes: {len(self.label_encoder.classes_)}")
        
        return X_train, X_test, y_train, y_test, self.label_encoder.classes_

if __name__ == "__main__":
    # Test preprocessor
    preprocessor = AudioPreprocessor()
    
    # Test with sample audio (simulated)
    print("Testing audio feature extraction...")
    y = librosa.tone(440, duration=1, sr=22050)
    features = preprocessor.extract_features_from_array(y, 22050)
    print(f"Extracted {len(features)} features")