# main.py
import os
import re
import sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, confusion_matrix
)

import gensim.downloader as api


# -----------------------------
# 1) Завантаження даних + швидкий EDA
# -----------------------------
def load_dataset(path: str) -> pd.DataFrame:
    # Цей датасет часто має кодування latin-1
    df = pd.read_csv(path, encoding="latin-1")
    # Залишаємо тільки потрібні колонки
    # У вашому файлі: v1=label, v2=text
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    else:
        # запасний варіант на випадок іншого формату
        possible_label = [c for c in df.columns if c.lower() in ("label", "category", "target", "class")]
        possible_text = [c for c in df.columns if c.lower() in ("text", "message", "body", "email")]
        if not possible_label or not possible_text:
            raise ValueError(f"Не знайшов колонки label/text. Колонки: {df.columns.tolist()}")
        df = df[[possible_label[0], possible_text[0]]].rename(columns={possible_label[0]: "label", possible_text[0]: "text"})

    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["text"] = df["text"].astype(str)
    df = df.dropna(subset=["label", "text"]).reset_index(drop=True)

    return df


def print_eda(df: pd.DataFrame) -> None:
    print("Shape:", df.shape)
    print("\nРозподіл класів (кількість):")
    print(df["label"].value_counts())
    print("\nРозподіл класів (%):")
    print((df["label"].value_counts(normalize=True) * 100).round(2))

    df["len_chars"] = df["text"].str.len()
    df["len_words"] = df["text"].apply(lambda s: len(str(s).split()))
    print("\nОпис довжини тексту (символи):")
    print(df["len_chars"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).round(2))
    print("\nОпис довжини тексту (слова):")
    print(df["len_words"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).round(2))


# -----------------------------
# 2) Попередня обробка тексту
# -----------------------------
_url_re = re.compile(r"https?://\S+|www\.\S+")
_email_re = re.compile(r"\S+@\S+")
_non_letters_re = re.compile(r"[^a-z\s']")  # залишаємо апостроф для can't, i'm

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = _url_re.sub(" ", s)
    s = _email_re.sub(" ", s)
    s = _non_letters_re.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

_token_re = re.compile(r"[a-z']+")

def tokenize(s: str):
    # токени після clean_text; додатково фільтруємо стоп-слова
    tokens = _token_re.findall(s.lower())
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 1]


# -----------------------------
# 3) Хелпер для оцінювання
# -----------------------------
def evaluate_binary(y_true, proba, threshold=0.5, title="model"):
    pred = (proba >= threshold).astype(int)
    acc = accuracy_score(y_true, pred)
    auc = roc_auc_score(y_true, proba)
    print(f"\n=== {title} ===")
    print("Accuracy:", round(acc, 4))
    print("ROC-AUC :", round(auc, 4))
    print("Матриця помилок:\n", confusion_matrix(y_true, pred))
    print("\nЗвіт:\n", classification_report(y_true, pred, target_names=["ham", "spam"]))
    return acc, auc


# -----------------------------
# 4) Ембедінги: mean pooling + TF-IDF-зважений pooling
# -----------------------------
def try_load_pretrained_vectors():
    """
    Пробуємо завантажити невеликі pretrained-вектори через gensim.downloader.
    Якщо у середовищі немає доступу до мережі — буде помилка, ми її обробимо.
    """
    name = "glove-wiki-gigaword-100"  # компроміс: якість/вага
    print(f"\nЗавантаження pretrained embeddings: {name}")
    wv = api.load(name)  # потребує інтернет на перший запуск
    print("Завантажено. vector_size =", wv.vector_size)
    return wv


def doc_vector_mean(text: str, wv) -> np.ndarray:
    tokens = tokenize(clean_text(text))
    vecs = [wv[t] for t in tokens if t in wv]
    if not vecs:
        return np.zeros(wv.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def build_tfidf_weights(train_texts):
    # окремий tf-idf для ваг при pooling
    tfidf = TfidfVectorizer(
        preprocessor=clean_text,
        tokenizer=tokenize,
        lowercase=False,
        min_df=2
    )
    tfidf.fit(train_texts)
    return tfidf


def doc_vector_tfidf_weighted(text: str, wv, tfidf_vectorizer) -> np.ndarray:
    text_c = clean_text(text)
    tokens = tokenize(text_c)
    if not tokens:
        return np.zeros(wv.vector_size, dtype=np.float32)

    # Отримуємо ваги tf-idf тільки для слів, які є в словнику tf-idf та у wv
    vocab = tfidf_vectorizer.vocabulary_
    idf = tfidf_vectorizer.idf_

    weighted_sum = np.zeros(wv.vector_size, dtype=np.float32)
    weight_total = 0.0

    for t in tokens:
        if t in vocab and t in wv:
            w = float(idf[vocab[t]])  # можна й tf*idf, але idf часто вже дає адекватні ваги
            weighted_sum += w * wv[t]
            weight_total += w

    if weight_total == 0.0:
        return np.zeros(wv.vector_size, dtype=np.float32)

    return (weighted_sum / weight_total).astype(np.float32)


# -----------------------------
# 5) Головна функція
# -----------------------------
def main():
    # Шлях: або передайте як аргумент: python main.py path/to/spam.csv
    # або покладіть spam.csv поруч із main.py
    data_path = "spam.csv"
    
    df = load_dataset(data_path)
    print_eda(df)

    # Ціль: spam=1, ham=0
    y = (df["label"] == "spam").astype(int).values
    X = df["text"].values

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # -----------------------------
    # BoW + LogisticRegression
    # -----------------------------
    bow = Pipeline([
        ("vect", CountVectorizer(
            preprocessor=clean_text,
            tokenizer=tokenize,
            lowercase=False,
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight=None  # можна поставити "balanced"
        ))
    ])
    bow.fit(X_train, y_train)
    bow_proba = bow.predict_proba(X_valid)[:, 1]
    bow_acc, bow_auc = evaluate_binary(y_valid, bow_proba, title="BoW + LogisticRegression")

    # -----------------------------
    # TF-IDF + LogisticRegression
    # -----------------------------
    tfidf = Pipeline([
        ("vect", TfidfVectorizer(
            preprocessor=clean_text,
            tokenizer=tokenize,
            lowercase=False,
            max_features=30000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight=None
        ))
    ])
    tfidf.fit(X_train, y_train)
    tfidf_proba = tfidf.predict_proba(X_valid)[:, 1]
    tfidf_acc, tfidf_auc = evaluate_binary(y_valid, tfidf_proba, title="TF-IDF + LogisticRegression")

    # -----------------------------
    # Pretrained embeddings + LogisticRegression
    # -----------------------------
    emb_results = []
    try:
        wv = try_load_pretrained_vectors()

        # Mean pooling
        X_train_emb_mean = np.vstack([doc_vector_mean(t, wv) for t in X_train])
        X_valid_emb_mean = np.vstack([doc_vector_mean(t, wv) for t in X_valid])

        emb_mean_clf = LogisticRegression(max_iter=2000, class_weight=None)
        emb_mean_clf.fit(X_train_emb_mean, y_train)
        emb_mean_proba = emb_mean_clf.predict_proba(X_valid_emb_mean)[:, 1]
        emb_mean_acc, emb_mean_auc = evaluate_binary(y_valid, emb_mean_proba, title="GloVe(mean) + LogisticRegression")
        emb_results.append(("Embeddings(mean) + LR", emb_mean_acc, emb_mean_auc))

        # TF-IDF-зважений mean pooling (часто трохи кращий)
        tfidf_weights = build_tfidf_weights(X_train)
        X_train_emb_w = np.vstack([doc_vector_tfidf_weighted(t, wv, tfidf_weights) for t in X_train])
        X_valid_emb_w = np.vstack([doc_vector_tfidf_weighted(t, wv, tfidf_weights) for t in X_valid])

        emb_w_clf = LogisticRegression(max_iter=2000, class_weight=None)
        emb_w_clf.fit(X_train_emb_w, y_train)
        emb_w_proba = emb_w_clf.predict_proba(X_valid_emb_w)[:, 1]
        emb_w_acc, emb_w_auc = evaluate_binary(y_valid, emb_w_proba, title="GloVe(TFIDF-weighted) + LogisticRegression")
        emb_results.append(("Embeddings(tfidf-weighted) + LR", emb_w_acc, emb_w_auc))

    except Exception as e:
        print("\nУВАГА: Не вдалося завантажити pretrained embeddings через gensim.downloader.")
        print("Причина:", repr(e))
        print(
            "\nЩо робити:\n"
            "1) Якщо є інтернет: переконайтесь, що середовище/venv має доступ, і повторіть запуск.\n"
            "2) Якщо інтернету немає: скачайте embeddings вручну (GloVe/FastText/Word2Vec) і завантажте через\n"
            "   gensim.models.KeyedVectors.load_word2vec_format(path, binary=...)."
        )

    # -----------------------------
    # Підсумкова таблиця
    # -----------------------------
    rows = [
        ("BoW + LR", bow_acc, bow_auc),
        ("TF-IDF + LR", tfidf_acc, tfidf_auc),
    ]
    rows.extend(emb_results)

    summary = pd.DataFrame(rows, columns=["model", "accuracy", "roc_auc"]).sort_values("roc_auc", ascending=False)
    print("\n=== ПІДСУМОК ===")
    print(summary.to_string(index=False))

    # Коротка інтерпретація (для звіту)
    print("\n=== ІНТЕРПРЕТАЦІЯ (коротко) ===")
    best = summary.iloc[0]
    print(f"Найкраща за ROC-AUC: {best['model']} (AUC={best['roc_auc']:.4f}, Acc={best['accuracy']:.4f})")
    print(
        "\nТипові висновки:\n"
        "- BoW/TF-IDF часто сильніші на spam/ham через характерні слова/фрази (тригери).\n"
        "- Просте усереднення ембедінгів може програвати, бо «розмиває» сигнал.\n"
        "- TF-IDF-зважений pooling зазвичай кращий за plain mean, бо підсилює інформативні токени.\n"
    )


if __name__ == "__main__":
    main()
