import librosa
import numpy as np


def extract_features(file_path):
    print(f"\nLoading {file_path}...")

    y, sr = librosa.load(file_path, sr=22050, mono=True)
    y = y / np.max(np.abs(y))

    # HPSS
    y_harm, y_perc = librosa.effects.hpss(y)

    # Tempo + beats
    tempo, beats = librosa.beat.beat_track(y=y_perc, sr=sr)
    beat_times = librosa.frames_to_time(beats, sr=sr)

    # Beat-sync features
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    chroma_sync = librosa.util.sync(chroma, beats)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_sync = librosa.util.sync(mfcc, beats)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_sync = librosa.util.sync(contrast, beats)

    rms = librosa.feature.rms(y=y)[0]
    rms_sync = librosa.util.sync(rms.reshape(1, -1), beats)[0]

    # Beat-level vocal detection (harmonic dominance)
    harm_energy = librosa.util.sync(np.abs(y_harm), beats)
    perc_energy = librosa.util.sync(np.abs(y_perc), beats)

    vocal_mask = harm_energy > (perc_energy * 1.15)

    return {
        "tempo": float(tempo),
        "beat_times": beat_times,
        "chroma": chroma_sync,
        "mfcc": mfcc_sync,
        "contrast": contrast_sync,
        "rms": rms_sync,
        "vocal_mask": vocal_mask,
        "y": y,
        "sr": sr
    }
