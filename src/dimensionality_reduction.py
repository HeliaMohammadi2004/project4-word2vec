# -*- coding: utf-8 -*-
"""
dimensionality_reduction.py
-----------------------------
بخش (الف) پروژه: کاهش بعد ماتریس‌های امبدینگ به کمک تجزیه‌ی مقادیر منفرد
(Singular Value Decomposition - SVD).

به جای استفاده‌ی مستقیم از TruncatedSVD اسکایکیت‌لرن (که خودش SVD انجام
می‌دهد)، این‌جا SVD را با numpy.linalg.svd به‌صورت دستی هم پیاده‌سازی
می‌کنیم تا مبنای جبرخطیِ کار کاملاً شفاف باشد:

    A = U * Sigma * V^T

سپس با نگه‌داشتن k مقدار منفرد بزرگ‌تر، تقریب رتبه-k از A به دست می‌آید
و بازنمایی فشرده‌شده‌ی هر جمله (Projection) استخراج می‌شود.
"""

from typing import Tuple

import numpy as np


def svd_reduce(X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    کاهش بعد ماتریس X با SVD.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        ماتریس ورودی (مثلاً TF-IDF یا Word2Vec یا PPMI).
    k : int
        تعداد مؤلفه‌های اصلی (rank) برای نگه‌داشتن.

    Returns
    -------
    X_reduced : ndarray, shape (n_samples, k)
        بازنمایی فشرده‌شده‌ی هر جمله (U_k * Sigma_k).
    X_approx : ndarray, shape (n_samples, n_features)
        تقریب رتبه-k از ماتریس اصلی (برای بررسی خطای بازسازی).
    info : dict
        شامل مقادیر منفرد، درصد واریانس توضیح داده شده و خطای بازسازی.
    """
    k = min(k, min(X.shape))
    # SVD کامل (اقتصادی) با numpy - مبنای جبرخطی صریح
    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k, :]

    X_reduced = U_k * S_k  # معادل U_k @ diag(S_k)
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
    """
    کوچک‌ترین k را طوری برمی‌گرداند که مجموع واریانس توضیح داده‌شده
    (نسبت انرژی مقادیر منفرد) حداقل برابر variance_threshold باشد.
    """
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
