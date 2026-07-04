# -*- coding: utf-8 -*-
"""
embeddings.py
--------------
سه روش مختلف برای تبدیل مجموعه‌ای از جملات به ماتریس عددی (embedding):

    1) TF-IDF                  -> build_tfidf_matrix
    2) Word2Vec (میانگین بردار کلمات هر جمله) -> build_word2vec_matrix
    3) امبدینگ دلخواه: Co-occurrence + PPMI    -> build_ppmi_matrix
       (یک روش کلاسیک جبرخطی‌محور برای برداری کردن کلمات بر پایه‌ی
        هم‌رخدادی کلمات در یک پنجره‌ی متنی و وزن‌دهی PPMI، سپس میانگین‌گیری
        بر روی کلمات هر جمله برای ساخت بردار جمله)

هر سه تابع خروجی به شکل (X, feature_names/dim, model) برمی‌گردانند تا
مراحل بعدی (کاهش بعد با SVD و محاسبه‌ی شباهت) بتوانند از آن‌ها استفاده کنند.
"""

from collections import defaultdict
from typing import List, Tuple, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec


# ----------------------------------------------------------------------
# 1) TF-IDF
# ----------------------------------------------------------------------
def build_tfidf_matrix(tokenized_sentences: List[List[str]]) -> Tuple[np.ndarray, List[str], TfidfVectorizer]:
    """
    ماتریس TF-IDF جملات را می‌سازد.
    خروجی: (X [n_sentences x n_terms], نام واژه‌ها, مدل vectorizer)
    """
    joined = [" ".join(tokens) for tokens in tokenized_sentences]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\S+")
    X = vectorizer.fit_transform(joined).toarray()
    feature_names = list(vectorizer.get_feature_names_out())
    return X, feature_names, vectorizer


# ----------------------------------------------------------------------
# 2) Word2Vec  (average word-vector per sentence)
# ----------------------------------------------------------------------
def build_word2vec_matrix(
    tokenized_sentences: List[List[str]],
    vector_size: int = 50,
    window: int = 4,
    min_count: int = 1,
    epochs: int = 200,
    seed: int = 42,
) -> Tuple[np.ndarray, int, Word2Vec]:
    """
    یک مدل Word2Vec (Skip-gram) روی کل کوچک‌پیکره آموزش می‌دهد و برای هر
    جمله، میانگین بردار کلماتش را به عنوان بردار جمله برمی‌گرداند.

    خروجی: (X [n_sentences x vector_size], vector_size, مدل Word2Vec)
    """
    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,  # skip-gram
        epochs=epochs,
        seed=seed,
        workers=1,
    )

    n = len(tokenized_sentences)
    X = np.zeros((n, vector_size), dtype=np.float64)
    for i, tokens in enumerate(tokenized_sentences):
        vecs = [model.wv[t] for t in tokens if t in model.wv]
        if vecs:
            X[i] = np.mean(vecs, axis=0)
        # اگر جمله هیچ کلمه‌ی شناخته‌شده‌ای نداشت، بردار صفر باقی می‌ماند
    return X, vector_size, model


# ----------------------------------------------------------------------
# 3) امبدینگ دلخواه: Co-occurrence + PPMI  (روش مبتنی بر جبر خطی)
# ----------------------------------------------------------------------
def _build_cooccurrence_matrix(
    tokenized_sentences: List[List[str]], window: int = 3
) -> Tuple[np.ndarray, List[str]]:
    """ماتریس هم‌رخدادی کلمات را در یک پنجره‌ی متقارن می‌سازد."""
    vocab = sorted({tok for sent in tokenized_sentences for tok in sent})
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    C = np.zeros((V, V), dtype=np.float64)

    for sent in tokenized_sentences:
        L = len(sent)
        for i, w in enumerate(sent):
            wi = idx[w]
            start, end = max(0, i - window), min(L, i + window + 1)
            for j in range(start, end):
                if j == i:
                    continue
                wj = idx[sent[j]]
                C[wi, wj] += 1.0
    return C, vocab


def _ppmi(C: np.ndarray) -> np.ndarray:
    """محاسبه‌ی Positive Pointwise Mutual Information از ماتریس هم‌رخدادی."""
    total = C.sum()
    if total == 0:
        return C
    row_sums = C.sum(axis=1, keepdims=True)
    col_sums = C.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C * total) / np.where(expected == 0, 1, expected))
    pmi[np.isneginf(pmi)] = 0.0
    pmi = np.nan_to_num(pmi, nan=0.0, neginf=0.0)
    ppmi = np.maximum(pmi, 0.0)
    return ppmi


def build_ppmi_matrix(
    tokenized_sentences: List[List[str]], window: int = 3
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    امبدینگ دلخواه: بردار هر کلمه سطری از ماتریس PPMI (هم‌رخدادی وزن‌دهی‌شده)
    است؛ بردار هر جمله میانگین بردار کلمات آن جمله است.

    خروجی: (X [n_sentences x |vocab|], vocab, ماتریس PPMI کلمات)
    """
    C, vocab = _build_cooccurrence_matrix(tokenized_sentences, window=window)
    word_vectors = _ppmi(C)  # |vocab| x |vocab|
    idx = {w: i for i, w in enumerate(vocab)}

    n = len(tokenized_sentences)
    X = np.zeros((n, len(vocab)), dtype=np.float64)
    for i, sent in enumerate(tokenized_sentences):
        vecs = [word_vectors[idx[w]] for w in sent if w in idx]
        if vecs:
            X[i] = np.mean(vecs, axis=0)
    return X, vocab, word_vectors


if __name__ == "__main__":
    from preprocessing import preprocess_corpus

    sentences = [
        "ورزش کردن باعث سلامتی بدن می شود",
        "فوتبال یکی از پرطرفدارترین ورزش های جهان است",
        "هوش مصنوعی در حال تغییر دنیای فناوری است",
    ]
    tokens = preprocess_corpus(sentences)

    X_tfidf, terms, _ = build_tfidf_matrix(tokens)
    print("TF-IDF shape:", X_tfidf.shape)

    X_w2v, dim, _ = build_word2vec_matrix(tokens, vector_size=20, epochs=50)
    print("Word2Vec shape:", X_w2v.shape)

    X_ppmi, vocab, _ = build_ppmi_matrix(tokens)
    print("PPMI shape:", X_ppmi.shape)
