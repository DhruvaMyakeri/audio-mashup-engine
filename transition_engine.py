import numpy as np
import soundfile as sf
import librosa


def equal_power_fade(length):
    t = np.linspace(0, 1, length)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)
    return fade_out, fade_in


def find_first_beat_in_segment(beat_times, segment_start):
    for beat in beat_times:
        if beat >= segment_start:
            return beat
    return segment_start


def build_transition(featuresA, featuresB, segA, segB, output_file="mashup.wav"):

    yA = featuresA["y"]
    yB = featuresB["y"]
    sr = featuresA["sr"]

    tempoA = featuresA["tempo"]
    tempoB = featuresB["tempo"]

    beatsA = featuresA["beat_times"]
    beatsB = featuresB["beat_times"]

    # === ALIGN BEATS FIRST ===
    beatA_time = find_first_beat_in_segment(beatsA, segA["start"])
    beatB_time = find_first_beat_in_segment(beatsB, segB["start"])

    startA = int(beatA_time * sr)
    startB = int(beatB_time * sr)

    endA = int(segA["end"] * sr)
    endB = int(segB["end"] * sr)

    partA = yA[:startA]

    segmentA = yA[startA:endA]
    segmentB = yB[startB:endB]

    # === STRETCH ONLY TRANSITION SEGMENT ===
    stretch_factor = tempoA / tempoB
    stretch_factor = max(0.9, min(1.1, stretch_factor))

    segmentB = librosa.effects.time_stretch(segmentB, rate=stretch_factor)

    # Match segment lengths
    min_len = min(len(segmentA), len(segmentB))
    segmentA = segmentA[:min_len]
    segmentB = segmentB[:min_len]

    # Loudness match segment only
    rmsA = np.sqrt(np.mean(segmentA**2))
    rmsB = np.sqrt(np.mean(segmentB**2))
    if rmsB > 0:
        segmentB *= (rmsA / rmsB)

    fade_out, fade_in = equal_power_fade(min_len)
    blended = segmentA * fade_out + segmentB * fade_in

    # After blend → continue original B (NOT stretched)
    partB = yB[endB:]

    final_audio = np.concatenate([partA, blended, partB])

    sf.write(output_file, final_audio, sr)

    print(f"\nMashup saved as {output_file}")
