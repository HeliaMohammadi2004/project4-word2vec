# -*- coding: utf-8 -*-
"""
main.py
--------
اجرای کامل پروژه‌ی چهارم جبر خطی:

    دیتاست متون فارسی
        -> ساخت ماتریس با 3 روش: TF-IDF ، Word2Vec ، PPMI (امبدینگ دلخواه)
        -> (الف) کاهش بعد هر ماتریس با SVD
        -> (ب) محاسبه‌ی شباهت معنایی بین جملات و مقایسه‌ی روش‌ها

خروجی‌ها (ماتریس‌ها، نمودارها و گزارش نهایی) در پوشه‌ی output/ ذخیره می‌شوند.

اجرا:
    python main.py
"""

import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import preprocess_corpus
from embeddings import build_tfidf_matrix, build_word2vec_matrix, build_ppmi_matrix
from dimensionality_reduction import svd_reduce, choose_k_for_variance
from similarity import (
    cosine_similarity_matrix,
    most_similar_pairs,
    average_within_label_similarity,
    average_between_label_similarity,
    separation_score,
)
from visualization import (
    plot_singular_values,
    plot_similarity_heatmap,
    plot_2d_projection,
    ensure_dir,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "persian_sentences.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    required_cols = {"id", "label", "sentence"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"دیتاست باید ستون‌های {required_cols} را داشته باشد.")
    return df


def run_method(
    name: str,
    X: np.ndarray,
    sentences,
    labels,
    output_subdir: str,
    svd_k: int = 2,
) -> dict:
    """
    برای یک ماتریس امبدینگ (TF-IDF / Word2Vec / PPMI):
      - شباهت کسینوسی قبل از کاهش بعد را حساب می‌کند
      - SVD را برای کاهش بعد اعمال می‌کند (بخش الف)
      - شباهت کسینوسی بعد از کاهش بعد را دوباره حساب می‌کند (بخش ب)
      - نمودارها و فایل‌های csv را ذخیره می‌کند
    """
    ensure_dir(output_subdir)

    # --- شباهت پیش از کاهش بعد ---
    sim_full = cosine_similarity_matrix(X)
    within_full = average_within_label_similarity(sim_full, labels)
    between_full = average_between_label_similarity(sim_full, labels)
    sep_full = separation_score(sim_full, labels)

    plot_similarity_heatmap(
        sim_full, labels, f"{name} - Cosine similarity (full dim, dim={X.shape[1]})",
        os.path.join(output_subdir, f"{name}_similarity_full.png"),
    )
    pd.DataFrame(sim_full).to_csv(os.path.join(output_subdir, f"{name}_similarity_full.csv"), index=False)

    # --- بخش الف: کاهش بعد با SVD ---
    best_k = choose_k_for_variance(X, variance_threshold=0.90)
    X_reduced, X_approx, svd_info = svd_reduce(X, k=max(svd_k, 2))
    _, _, svd_info_90 = svd_reduce(X, k=best_k)

    plot_singular_values(
        svd_info["singular_values"], f"{name} - Singular values",
        os.path.join(output_subdir, f"{name}_singular_values.png"),
    )
    pd.DataFrame(X_reduced, columns=[f"dim_{i+1}" for i in range(X_reduced.shape[1])]).to_csv(
        os.path.join(output_subdir, f"{name}_svd_reduced_2d.csv"), index=False
    )

    if X_reduced.shape[1] >= 2:
        plot_2d_projection(
            X_reduced[:, :2], labels, f"{name} - Sentences in 2D (after SVD)",
            os.path.join(output_subdir, f"{name}_svd_2d_projection.png"),
        )

    # --- بخش ب: شباهت پس از کاهش بعد (با k بهینه برای 90% واریانس) ---
    sim_reduced = cosine_similarity_matrix(X_reduced)
    within_reduced = average_within_label_similarity(sim_reduced, labels)
    between_reduced = average_between_label_similarity(sim_reduced, labels)
    sep_reduced = separation_score(sim_reduced, labels)

    plot_similarity_heatmap(
        sim_reduced, labels, f"{name} - Cosine similarity (after SVD, k={X_reduced.shape[1]})",
        os.path.join(output_subdir, f"{name}_similarity_reduced.png"),
    )

    top_pairs = most_similar_pairs(sim_full, sentences, top_n=5)

    return {
        "method": name,
        "original_dim": int(X.shape[1]),
        "k_for_90pct_variance": int(best_k),
        "reconstruction_error_at_k90": svd_info_90["reconstruction_relative_error"],
        "cumulative_explained_variance_at_k90": svd_info_90["cumulative_explained_variance"],
        "within_label_similarity_full": within_full,
        "between_label_similarity_full": between_full,
        "separation_score_full": sep_full,
        "within_label_similarity_reduced": within_reduced,
        "between_label_similarity_reduced": between_reduced,
        "separation_score_reduced": sep_reduced,
        "top_similar_pairs": top_pairs,
    }


def write_report(results: list, output_path: str) -> None:
    """گزارش نهایی مقایسه‌ی روش‌ها را به شکل Markdown می‌نویسد."""
    best_method = max(results, key=lambda r: r["separation_score_full"])

    lines = []
    lines.append("# گزارش پروژه ۴ - جبر خطی")
    lines.append("")
    lines.append("## ۱) خلاصه روش")
    lines.append(
        "برای هر جمله در دیتاست فارسی، سه بردار عددی با استفاده از روش‌های "
        "**TF-IDF**، **Word2Vec** و یک امبدینگ دلخواه مبتنی بر ماتریس "
        "هم‌رخدادی و وزن‌دهی **PPMI** ساخته شد. سپس برای هر ماتریس، کاهش بعد "
        "با **SVD** انجام و شباهت معنایی جملات با **شباهت کسینوسی** محاسبه شد."
    )
    lines.append("")
    lines.append("## ۲) بخش الف: کاهش بعد با SVD")
    lines.append("")
    lines.append("| روش | بعد اولیه | k برای ۹۰٪ واریانس | خطای بازسازی نسبی |")
    lines.append("|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['method']} | {r['original_dim']} | {r['k_for_90pct_variance']} | "
            f"{r['reconstruction_error_at_k90']:.4f} |"
        )
    lines.append("")
    lines.append(
        "هرچه خطای بازسازی نسبی کوچک‌تر باشد، یعنی با تعداد بعد کمتری "
        "(k) می‌توان بخش زیادی از اطلاعات ماتریس اصلی را حفظ کرد."
    )
    lines.append("")
    lines.append("## ۳) بخش ب: شباهت معنایی بین جملات")
    lines.append("")
    lines.append(
        "برای ارزیابی کیفیت هر روش، میانگین شباهت کسینوسی بین جملات "
        "**هم‌موضوع** (within-label) و جملات **غیرهم‌موضوع** (between-label) "
        "محاسبه شده است. معیار `separation score` = تفاضل این دو مقدار است؛ "
        "هرچه بزرگ‌تر باشد، آن روش بهتر توانسته معنای متن را در فضای "
        "برداری منعکس کند."
    )
    lines.append("")
    lines.append("| روش | شباهت درون‌موضوعی | شباهت بین‌موضوعی | Separation score |")
    lines.append("|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['method']} | {r['within_label_similarity_full']:.4f} | "
            f"{r['between_label_similarity_full']:.4f} | {r['separation_score_full']:.4f} |"
        )
    lines.append("")
    lines.append(f"### مهم‌ترین جفت‌جملات مشابه به تفکیک روش")
    for r in results:
        lines.append(f"\n**{r['method']}:**")
        for s1, s2, score in r["top_similar_pairs"][:3]:
            lines.append(f"- ({score:.3f}) «{s1}»  &nbsp;↔&nbsp;  «{s2}»")
    lines.append("")
    lines.append("## ۴) نتیجه‌گیری: کدام روش بهتر است؟")
    lines.append("")
    lines.append(
        f"بر اساس معیار separation score، روش **{best_method['method']}** "
        f"(با امتیاز {best_method['separation_score_full']:.4f}) در این دیتاست "
        "بهترین عملکرد را در تفکیک جملات هم‌موضوع از جملات غیرمرتبط داشته است."
    )
    lines.append("")
    lines.append(
        "**تحلیل کلی:**\n"
        "- **TF-IDF** بازنمایی *پراکنده (sparse)* و مبتنی بر تکرار دقیق کلمات است. "
        "در مجموعه‌داده‌های کوچک یا وقتی کلمات مشترک دقیقی بین جملات هم‌موضوع "
        "وجود دارد عملکرد خوبی دارد، اما هیچ رابطه‌ی معنایی بین کلمات مترادف "
        "یا نزدیک به‌هم را درک نمی‌کند (مثلاً «خودرو» و «ماشین» را کاملاً متفاوت می‌بیند).\n"
        "- **Word2Vec** بردارهای *چگال (dense)* و معنابنیاد می‌سازد و نظریاً "
        "باید روابط معنایی را بهتر مدل کند، اما روی پیکره‌های خیلی کوچک "
        "(مانند دیتاست نمونه‌ی این پروژه) داده‌ی کافی برای یادگیری روابط "
        "معنایی واقعی وجود ندارد و کیفیت آن به‌شدت به حجم داده وابسته است؛ "
        "روی دیتاست‌های بزرگ معمولاً بهترین عملکرد را دارد.\n"
        "- **PPMI (امبدینگ دلخواه)** یک روش میانه است: هم‌رخدادی کلمات را با "
        "پایه‌ای جبرخطی مدل می‌کند و کمتر از TF-IDF به تطابق دقیق کلمه وابسته "
        "است، اما همچنان به اندازه‌ی کوچک پیکره حساس است.\n\n"
        "**جمع‌بندی:** برای دیتاست‌های کوچک مثل این پروژه، TF-IDF و PPMI معمولاً "
        "پایدارتر عمل می‌کنند چون به تعداد کافی داده برای یادگیری embedding معنایی "
        "نیاز ندارند؛ اما در مقیاس واقعی (پیکره‌های بزرگ)، Word2Vec به دلیل "
        "توانایی درک شباهت معنایی فراتر از تطابق کلمه‌به‌کلمه، انتخاب بهتری "
        "برای تبدیل متن به عدد است."
    )
    lines.append("")
    lines.append("## ۵) فایل‌های تولید شده")
    lines.append(
        "برای هر روش (`tfidf`, `word2vec`, `ppmi`) در پوشه‌ی `output/<method>/`:\n"
        "- `*_similarity_full.png` و `*_similarity_full.csv`: ماتریس شباهت کسینوسی پیش از کاهش بعد\n"
        "- `*_singular_values.png`: نمودار مقادیر منفرد (SVD)\n"
        "- `*_svd_reduced_2d.csv`: بازنمایی فشرده‌شده‌ی جملات\n"
        "- `*_svd_2d_projection.png`: پراکنش دوبعدی جملات پس از SVD\n"
        "- `*_similarity_reduced.png`: ماتریس شباهت کسینوسی پس از کاهش بعد"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("=" * 60)
    print("پروژه ۴ - جبر خطی: TF-IDF / Word2Vec / PPMI + SVD + Similarity")
    print("=" * 60)

    ensure_dir(OUTPUT_DIR)

    # 1) بارگذاری دیتاست
    df = load_dataset(DATA_PATH)
    sentences = df["sentence"].tolist()
    labels = df["label"].tolist()
    print(f"[1/5] دیتاست بارگذاری شد: {len(sentences)} جمله، {df['label'].nunique()} موضوع")

    # 2) پیش‌پردازش
    tokenized = preprocess_corpus(sentences)
    print("[2/5] پیش‌پردازش و توکنایز کردن انجام شد")

    # 3) ساخت ماتریس‌ها با سه روش
    X_tfidf, terms, _ = build_tfidf_matrix(tokenized)
    X_w2v, w2v_dim, _ = build_word2vec_matrix(tokenized, vector_size=50, epochs=300)
    X_ppmi, vocab, _ = build_ppmi_matrix(tokenized, window=3)
    print(
        f"[3/5] ماتریس‌ها ساخته شدند -> "
        f"TF-IDF: {X_tfidf.shape}, Word2Vec: {X_w2v.shape}, PPMI: {X_ppmi.shape}"
    )

    pd.DataFrame(X_tfidf, columns=terms).to_csv(os.path.join(OUTPUT_DIR, "matrix_tfidf.csv"), index=False)
    pd.DataFrame(X_w2v).to_csv(os.path.join(OUTPUT_DIR, "matrix_word2vec.csv"), index=False)
    pd.DataFrame(X_ppmi, columns=vocab).to_csv(os.path.join(OUTPUT_DIR, "matrix_ppmi.csv"), index=False)

    # 4) اجرای SVD + شباهت برای هر روش (بخش الف و ب)
    results = []
    results.append(
        run_method("tfidf", X_tfidf, sentences, labels, os.path.join(OUTPUT_DIR, "tfidf"))
    )
    results.append(
        run_method("word2vec", X_w2v, sentences, labels, os.path.join(OUTPUT_DIR, "word2vec"))
    )
    results.append(
        run_method("ppmi", X_ppmi, sentences, labels, os.path.join(OUTPUT_DIR, "ppmi"))
    )
    print("[4/5] SVD (بخش الف) و محاسبه‌ی شباهت (بخش ب) برای هر سه روش انجام شد")

    # 5) گزارش نهایی
    with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    write_report(results, os.path.join(OUTPUT_DIR, "REPORT.md"))
    print("[5/5] گزارش نهایی در output/REPORT.md ذخیره شد")

    print("\nخلاصه نتایج (separation score - هرچه بیشتر بهتر):")
    for r in results:
        print(f"  - {r['method']:10s}: {r['separation_score_full']:.4f}")

    print("\nهمه‌ی خروجی‌ها در پوشه‌ی output/ ذخیره شدند.")


if __name__ == "__main__":
    main()
