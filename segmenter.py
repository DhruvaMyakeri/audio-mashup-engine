import numpy as np
import librosa


def segment_song(features, beats_per_bar=4, bars_per_segment=4):
    beat_times = features["beat_times"]
    rms = features["rms"]
    chroma = features["chroma"]
    mfcc = features["mfcc"]
    sr = features["sr"]

    beats_per_segment = beats_per_bar * bars_per_segment
    segments = []

    for i in range(0, len(beat_times) - beats_per_segment, beats_per_segment):
        start_time = beat_times[i]
        end_time = beat_times[i + beats_per_segment]

        start_frame = librosa.time_to_frames(start_time, sr=sr)
        end_frame = librosa.time_to_frames(end_time, sr=sr)

        if end_frame <= start_frame:
            continue

        energy_avg = np.mean(rms[start_frame:end_frame])
        chroma_avg = np.mean(chroma[:, start_frame:end_frame], axis=1)
        mfcc_avg = np.mean(mfcc[:, start_frame:end_frame], axis=1)

        segments.append({
            "start": start_time,
            "end": end_time,
            "energy": energy_avg,
            "chroma": chroma_avg,
            "mfcc": mfcc_avg
        })

    return segments
