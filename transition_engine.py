import numpy as np
import soundfile as sf
import librosa


def build_transition(featuresA, featuresB, segA, segB, output_file="mashup.wav"):

    yA = featuresA["y"]
    yB = featuresB["y"]
    sr = featuresA["sr"]

    tempoA = featuresA["tempo"]
    tempoB = featuresB["tempo"]

    beatsA = featuresA["beat_times"]
    beatsB = featuresB["beat_times"]

    # === Convert Beat Indices to Time ===
    startA_time = beatsA[segA["beat_start"]]
    endA_time = beatsA[min(segA["beat_end"], len(beatsA) - 1)]

    startB_time = beatsB[segB["beat_start"]]
    endB_time = beatsB[min(segB["beat_end"], len(beatsB) - 1)]

    startA = int(startA_time * sr)
    endA = int(endA_time * sr)

    startB = int(startB_time * sr)
    endB = int(endB_time * sr)

    # === Split Audio ===
    partA = yA[:startA]

    segmentA = yA[startA:endA]
    segmentB = yB[startB:endB]

    # === Stretch ONLY transition segment of B ===
    stretch_factor = tempoA / tempoB
    stretch_factor = max(0.9, min(1.1, stretch_factor))

    segmentB = librosa.effects.time_stretch(segmentB, rate=stretch_factor)

    # Match segment lengths
    min_len = min(len(segmentA), len(segmentB))
    segmentA = segmentA[:min_len]
    segmentB = segmentB[:min_len]

    # === Loudness Match Transition Segment ===
    rmsA = np.sqrt(np.mean(segmentA**2))
    rmsB = np.sqrt(np.mean(segmentB**2))

    if rmsB > 0:
        segmentB *= (rmsA / rmsB)

    # === Smooth Crossfade ===
    crossfade_seconds = 3.5
    crossfade_samples = min(int(crossfade_seconds * sr), min_len)

    A_main = segmentA[:-crossfade_samples]
    A_fade = segmentA[-crossfade_samples:]

    B_fade = segmentB[:crossfade_samples]
    B_main = segmentB[crossfade_samples:]

    t = np.linspace(0, 1, crossfade_samples)

    fade_out = (1 - t)**1.4
    fade_in = t**1.4

    blended_fade = A_fade * fade_out + B_fade * fade_in
    blended_segment = np.concatenate([A_main, blended_fade, B_main])

    # === Continue With Rest of B ===
    partB = yB[endB:]

    final_audio = np.concatenate([partA, blended_segment, partB])

    sf.write(output_file, final_audio, sr)

    print(f"\nMashup saved as {output_file}")
