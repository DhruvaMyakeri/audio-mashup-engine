import librosa
import numpy as np


def extract_features(file_path):
    print(f"\nLoading {file_path}...")

    y, sr = librosa.load(file_path, sr=22050, mono=True)

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beats, sr=sr)

    rms = librosa.feature.rms(y=y)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    return {
        "tempo": float(tempo),
        "beat_times": beat_times,
        "rms": rms,
        "chroma": chroma,
        "mfcc": mfcc,
        "y": y,
        "sr": sr
    }
