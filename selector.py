import numpy as np


def select_best_transition(scores, threshold=0.80, top_k=10):

    if not scores:
        raise ValueError("No valid transition pairs found.")

    scores_sorted = sorted(scores, key=lambda x: x[2], reverse=True)

    best_score = scores_sorted[0][2]

    if best_score < threshold:
        print("Match below threshold. Using best available.")
        return scores_sorted[0]

    top_scores = scores_sorted[:top_k]
    probs = np.array([s[2] for s in top_scores])
    probs = probs / np.sum(probs)

    idx = np.random.choice(len(top_scores), p=probs)
    return top_scores[idx]
