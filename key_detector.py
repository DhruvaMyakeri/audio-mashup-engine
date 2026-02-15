import numpy as np

# Krumhansl key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                          2.52, 5.19, 2.39, 3.66, 2.29, 2.88])

MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                          2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def rotate_profile(profile, steps):
    return np.roll(profile, steps)


def detect_key(chroma):

    chroma_mean = np.mean(chroma, axis=1)
    chroma_mean = chroma_mean / np.sum(chroma_mean)

    best_score = -1
    best_key = None
    best_mode = None

    for i in range(12):
        major_score = np.corrcoef(chroma_mean, rotate_profile(MAJOR_PROFILE, i))[0, 1]
        minor_score = np.corrcoef(chroma_mean, rotate_profile(MINOR_PROFILE, i))[0, 1]

        if major_score > best_score:
            best_score = major_score
            best_key = i
            best_mode = "major"

        if minor_score > best_score:
            best_score = minor_score
            best_key = i
            best_mode = "minor"

    return best_key, best_mode

def key_distance(keyA, keyB):
    diff = abs(keyA - keyB)
    return min(diff, 12 - diff)

