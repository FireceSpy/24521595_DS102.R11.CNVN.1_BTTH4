from pathlib import Path
import json
import numpy as np
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
SOURCE_FILE = PROJECT_DIR / "Data" / "Processed" / "ProcessedData.json"
DATA_DIR = BASE_DIR / "Data"

RANDOM_STATE = 42
MAX_FEATURES = 5000


def load_articles(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Accept either a list of articles or a dictionary containing the list.
    if isinstance(data, dict):
        for key in ("data", "articles", "records"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError("ProcessedData.json must contain a list of articles.")

    return data


def article_text(article):
    parts = [
        article.get("title", ""),
        article.get("description", ""),
        article.get("content", ""),
    ]
    return " ".join(str(part) for part in parts if part)


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay du lieu: {SOURCE_FILE}\n"
            "Hay dat thu muc Data/Processed/ProcessedData.json o thu muc goc du an."
        )

    articles = load_articles(SOURCE_FILE)
    texts, labels = [], []

    for article in articles:
        try:
            original_label = int(article.get("label"))
        except (TypeError, ValueError):
            continue

        # Original VnExpress labels: 6 = The thao, 7 = Giai tri.
        if original_label == 6:
            labels.append(-1)
            texts.append(article_text(article))
        elif original_label == 7:
            labels.append(1)
            texts.append(article_text(article))

    labels = np.asarray(labels, dtype=np.int64)
    texts = np.asarray(texts, dtype=object)

    if len(labels) == 0:
        raise ValueError("Khong tim thay bai viet co label 6 hoac 7.")
    if np.sum(labels == -1) < 2 or np.sum(labels == 1) < 2:
        raise ValueError("Moi lop can it nhat 2 bai viet de chia tap du lieu.")

    # 70% train, 15% validation, 15% test; stratified at both stages.
    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, random_state=RANDOM_STATE,
        stratify=labels
    )
    X_val_text, X_test_text, y_val, y_test = train_test_split(
        X_temp_text, y_temp, test_size=0.50, random_state=RANDOM_STATE,
        stratify=y_temp
    )

    # Fit TF-IDF only on training data to avoid data leakage.
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_npz(DATA_DIR / "X_train.npz", X_train)
    save_npz(DATA_DIR / "X_val.npz", X_val)
    save_npz(DATA_DIR / "X_test.npz", X_test)
    np.save(DATA_DIR / "y_train.npy", y_train)
    np.save(DATA_DIR / "y_val.npy", y_val)
    np.save(DATA_DIR / "y_test.npy", y_test)
    joblib.dump(vectorizer, DATA_DIR / "tfidf_vectorizer.joblib")

    print("DA CHUAN BI DU LIEU SVM")
    print(f"So bai The thao (-1): {np.sum(labels == -1)}")
    print(f"So bai Giai tri (+1): {np.sum(labels == 1)}")
    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test: {X_test.shape}")
    print(f"Da luu du lieu tai: {DATA_DIR}")


if __name__ == "__main__":
    main()
