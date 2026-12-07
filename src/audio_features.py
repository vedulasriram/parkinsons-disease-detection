"""
audio_features.py
-----------------
Extracts acoustic features from voice recordings
for Parkinson’s Disease detection.
"""

import librosa
import numpy as np

def extract_voice_features(audio_path):
    """
    Extracts approximate voice features from an audio file.
    Returns a numpy array of features.
    """

    # Load audio
    y, sr = librosa.load(audio_path, sr=None)

    features = []

    # -------------------------------
    # Fundamental frequency (Pitch)
    # -------------------------------
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_values = pitches[pitches > 0]

    mean_pitch = np.mean(pitch_values) if len(pitch_values) > 0 else 0
    std_pitch = np.std(pitch_values) if len(pitch_values) > 0 else 0

    features.append(mean_pitch)   # Fo
    features.append(std_pitch)    # Jitter approximation

    # -------------------------------
    # Amplitude variation (Shimmer)
    # -------------------------------
    features.append(np.std(y))

    # -------------------------------
    # Harmonic-to-Noise Ratio (Approx)
    # -------------------------------
    harmonic = librosa.effects.harmonic(y)
    noise = y - harmonic
    hnr = np.mean(harmonic) / (np.mean(noise) + 1e-6)
    features.append(hnr)

    # -------------------------------
    # MFCC Features
    # -------------------------------
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfccs, axis=1)

    features.extend(mfcc_means.tolist())

    return np.array(features)
