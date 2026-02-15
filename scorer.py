import numpy as np


def cosine_similarity(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return np.dot(a, b) / (na * nb)


def tempo_similarity(tA, tB):
    diff = abs(tA - tB)
    return np.exp(-diff / 10)


def energy_similarity(eA, eB):
    return np.exp(-abs(eA - eB) * 5)


def score_segments(segmentsA, segmentsB, tempoA, tempoB):

    scores = []
    t_sim = tempo_similarity(tempoA, tempoB)

    for i, segA in enumerate(segmentsA):

        # RULE: Never transition while A is vocal-heavy
        if segA["is_vocal_heavy"]:
            continue

        for j, segB in enumerate(segmentsB):

            h_sim = cosine_similarity(segA["chroma"], segB["chroma"])
            m_sim = cosine_similarity(segA["mfcc"], segB["mfcc"])
            c_sim = cosine_similarity(segA["contrast"], segB["contrast"])
            e_sim = energy_similarity(segA["energy"], segB["energy"])

            total = (
                0.30 * h_sim +
                0.20 * m_sim +
                0.15 * c_sim +
                0.20 * e_sim +
                0.15 * t_sim
            )

            scores.append((i, j, total))

    return scores

