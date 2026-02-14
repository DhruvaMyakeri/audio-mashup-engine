import numpy as np


def softmax_sampling(top_scores, temperature=0.5):
    scores = np.array([s[2] for s in top_scores])

    scaled = scores / temperature
    exp_scores = np.exp(scaled - np.max(scaled))
    probs = exp_scores / np.sum(exp_scores)

    idx = np.random.choice(len(top_scores), p=probs)
    return top_scores[idx]


def select_best_transition(scores, top_k=8, temperature=0.5):
    scores_sorted = sorted(scores, key=lambda x: x[2], reverse=True)
    top_scores = scores_sorted[:top_k]
    return softmax_sampling(top_scores, temperature)
