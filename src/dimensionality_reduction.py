from typing import Tuple
import numpy as np


def svd_reduce(X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, dict]:

    k = min(k, min(X.shape))

    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k, :]

    X_reduced = U_k * S_k
    X_approx = U_k @ np.diag(S_k) @ Vt_k

    total_energy = np.sum(S ** 2)
    explained_variance_ratio = (S_k ** 2) / total_energy if total_energy > 0 else np.zeros_like(S_k)
    reconstruction_error = np.linalg.norm(X - X_approx) / (np.linalg.norm(X) + 1e-12)

    info = {
        "singular_values": S,
        "singular_values_kept": S_k,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_explained_variance": float(np.sum(explained_variance_ratio)),
        "reconstruction_relative_error": float(reconstruction_error),
        "rank_kept": k,
        "original_shape": X.shape,
    }
    return X_reduced, X_approx, info


def choose_k_for_variance(X: np.ndarray, variance_threshold: float = 0.90) -> int:

    _, S, _ = np.linalg.svd(X, full_matrices=False)
    total_energy = np.sum(S ** 2)
    if total_energy == 0:
        return 1
    cumulative = np.cumsum(S ** 2) / total_energy
    k = int(np.searchsorted(cumulative, variance_threshold) + 1)
    return max(1, min(k, len(S)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A = rng.random((10, 6))
    X_reduced, X_approx, info = svd_reduce(A, k=3)
    print("Reduced shape:", X_reduced.shape)
    print("Explained variance ratio:", info["explained_variance_ratio"])
    print("Reconstruction relative error:", info["reconstruction_relative_error"])