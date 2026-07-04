# -*- coding: utf-8 -*-
"""
visualization.py
------------------
توابع کمکی برای رسم نمودار مقادیر منفرد، heatmap شباهت کسینوسی و
پراکنش دوبعدی جملات پس از کاهش بعد با SVD.
"""

import os
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")  # اجرای بدون نیاز به نمایشگر گرافیکی
import matplotlib.pyplot as plt
import numpy as np


def plot_singular_values(singular_values: np.ndarray, title: str, save_path: str) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(singular_values) + 1), singular_values, marker="o")
    plt.xlabel("Component index")
    plt.ylabel("Singular value")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_similarity_heatmap(
    sim_matrix: np.ndarray, labels: Optional[List[str]], title: str, save_path: str
) -> None:
    plt.figure(figsize=(7, 6))
    im = plt.imshow(sim_matrix, cmap="viridis", vmin=-1, vmax=1)
    plt.colorbar(im, label="Cosine similarity")
    plt.title(title)
    plt.xlabel("Sentence index")
    plt.ylabel("Sentence index")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_2d_projection(
    X_2d: np.ndarray, labels: List[str], title: str, save_path: str
) -> None:
    plt.figure(figsize=(7, 6))
    unique_labels = sorted(set(labels))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    for lab, color in zip(unique_labels, colors):
        idx = [i for i, l in enumerate(labels) if l == lab]
        plt.scatter(X_2d[idx, 0], X_2d[idx, 1], label=lab, color=color, s=60)
    plt.xlabel("SVD component 1")
    plt.ylabel("SVD component 2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
