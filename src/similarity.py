# -*- coding: utf-8 -*-
"""
similarity.py
--------------
بخش (ب) پروژه: محاسبه‌ی شباهت معنایی بین جملات بر اساس بردارهای هر
جمله (خروجی TF-IDF، Word2Vec یا PPMI؛ چه پیش و چه پس از کاهش بعد با SVD).

معیار اصلی: شباهت کسینوسی (Cosine Similarity)

    cos(x, y) = (x . y) / (||x|| * ||y||)

که یکی از پایه‌ای‌ترین کاربردهای ضرب داخلی و نُرم بردار در جبر خطی است.
"""

from typing import List, Tuple

import numpy as np


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    """ماتریس شباهت کسینوسی n x n بین تمام سطرهای X را برمی‌گرداند."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    X_normalized = X / norms
    sim = X_normalized @ X_normalized.T
    return np.clip(sim, -1.0, 1.0)


def most_similar_pairs(
    sim_matrix: np.ndarray, sentences: List[str], top_n: int = 5
) -> List[Tuple[str, str, float]]:
    """پرشباهت‌ترین جفت‌جملات (به‌جز خودشان) را برمی‌گرداند."""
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
    """
    میانگین شباهت بین جملاتی که برچسب (موضوع) یکسان دارند را حساب می‌کند.
    این معیار برای ارزیابی کیفیت هر روش امبدینگ استفاده می‌شود: هرچه
    جملات هم‌موضوع شباهت بیشتری داشته باشند، آن روش معنا را بهتر
    نمایش داده است.
    """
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
    """میانگین شباهت بین جملاتی که برچسب متفاوت دارند (باید کمتر باشد)."""
    n = sim_matrix.shape[0]
    diff_label_sims = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j]:
                diff_label_sims.append(sim_matrix[i, j])
    return float(np.mean(diff_label_sims)) if diff_label_sims else 0.0


def separation_score(sim_matrix: np.ndarray, labels: List[str]) -> float:
    """
    معیار جامع کیفیت امبدینگ: تفاضل شباهت درون‌موضوعی و بین‌موضوعی.
    هرچه این عدد بزرگ‌تر باشد، روش امبدینگ بهتر توانسته معنای متن را
    در فضای برداری حفظ کند (جملات هم‌موضوع را به هم نزدیک‌تر و جملات
    غیرمرتبط را از هم دورتر کرده است).
    """
    within = average_within_label_similarity(sim_matrix, labels)
    between = average_between_label_similarity(sim_matrix, labels)
    return within - between


if __name__ == "__main__":
    X = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 1]], dtype=float)
    sim = cosine_similarity_matrix(X)
    print(sim)
