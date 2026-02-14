import sys
from feature_extractor import extract_features
from segmenter import segment_song
from scorer import score_segments
from selector import select_best_transition
from transition_engine import build_transition


def main():
    if len(sys.argv) < 3:
        print("Usage: python main.py songA.mp3 songB.mp3")
        return

    songA_path = sys.argv[1]
    songB_path = sys.argv[2]

    featuresA = extract_features(songA_path)
    featuresB = extract_features(songB_path)

    segmentsA = segment_song(featuresA)
    segmentsB = segment_song(featuresB)

    scores = score_segments(
        segmentsA,
        segmentsB,
        featuresA["tempo"],
        featuresB["tempo"]
    )

    chosen_i, chosen_j, chosen_score = select_best_transition(scores)

    print("\n--- CHOSEN TRANSITION ---")
    print(f"Segment A index: {chosen_i}")
    print(f"Segment B index: {chosen_j}")
    print(f"Score: {chosen_score:.4f}")

    segA = segmentsA[chosen_i]
    segB = segmentsB[chosen_j]

    build_transition(featuresA, featuresB, segA, segB)


if __name__ == "__main__":
    main()
