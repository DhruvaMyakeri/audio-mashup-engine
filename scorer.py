import numpy as np


def cosine_similarity(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0
    return np.dot(a, b) / (na * nb)


def tempo_similarity(tempoA, tempoB):
    diff = abs(tempoA - tempoB)
    return np.exp(-diff / 15)  # slightly stricter


def energy_similarity(eA, eB):
    return np.exp(-abs(eA - eB) * 8)


def score_segments(segmentsA, segmentsB, tempoA, tempoB):

    scores = []
    t_sim = tempo_similarity(tempoA, tempoB)

    safeA = segmentsA[:-2]
    safeB = segmentsB[:-2]

    for i, segA in enumerate(safeA):
        for j, segB in enumerate(safeB):

            e_sim = energy_similarity(segA["energy"], segB["energy"])
            h_sim = cosine_similarity(segA["chroma"], segB["chroma"])
            m_sim = cosine_similarity(segA["mfcc"], segB["mfcc"])

            total = (
                0.30 * h_sim +
                0.25 * e_sim +
                0.25 * t_sim +
                0.20 * m_sim
            )

            scores.append((i, j, total))

    return scores
