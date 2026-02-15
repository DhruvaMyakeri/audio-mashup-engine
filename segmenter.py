import numpy as np


def segment_song(features, beats_per_bar=4, bars_per_segment=4):

    beats_per_segment = beats_per_bar * bars_per_segment
    total_beats = features["chroma"].shape[1]

    segments = []

    for i in range(0, total_beats - beats_per_segment, beats_per_segment):

        end = i + beats_per_segment

        energy_avg = np.mean(features["rms"][i:end])
        chroma_avg = np.mean(features["chroma"][:, i:end], axis=1)
        mfcc_avg = np.mean(features["mfcc"][:, i:end], axis=1)
        contrast_avg = np.mean(features["contrast"][:, i:end], axis=1)

        vocal_density = np.mean(features["vocal_mask"][i:end])
        is_vocal_heavy = vocal_density > 0.5

        segments.append({
            "beat_start": i,
            "beat_end": end,
            "energy": energy_avg,
            "chroma": chroma_avg,
            "mfcc": mfcc_avg,
            "contrast": contrast_avg,
            "is_vocal_heavy": is_vocal_heavy
        })

    return segments
