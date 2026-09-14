from typing import List, Tuple
import numpy as np

def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    X_normalized = X / norms
    sim = X_normalized @ X_normalized.T
    return np.clip(sim, -1.0, 1.0)


def most_similar_pairs(
    sim_matrix: np.ndarray, sentences: List[str], top_n: int = 5
) -> List[Tuple[str, str, float]]:

    n = sim_matrix.shape[0]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((sentences[i], sentences[j], float(sim_matrix[i, j])))
    pairs.sort(key=lambda p: p[2], reverse=True)
    return pairs[:top_n]


def average_within_label_similarity(
    sim_matrix: np.ndarray, labels: List[str]
) -> float:
  
    n = sim_matrix.shape[0]
    same_label_sims = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                same_label_sims.append(sim_matrix[i, j])
    return float(np.mean(same_label_sims)) if same_label_sims else 0.0


def average_between_label_similarity(
    sim_matrix: np.ndarray, labels: List[str]
) -> float:

    n = sim_matrix.shape[0]
    diff_label_sims = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j]:
                diff_label_sims.append(sim_matrix[i, j])
    return float(np.mean(diff_label_sims)) if diff_label_sims else 0.0


def separation_score(sim_matrix: np.ndarray, labels: List[str]) -> float:

    within = average_within_label_similarity(sim_matrix, labels)
    between = average_between_label_similarity(sim_matrix, labels)
    return within - between


if __name__ == "__main__":
    X = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 1]], dtype=float)
    sim = cosine_similarity_matrix(X)
    print(sim)