from pathlib import Path
import json
import numpy as np
from scipy.sparse import load_npz

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RESULT_DIR = BASE_DIR / "Results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    required = [
        DATA_DIR / "X_train.npz", DATA_DIR / "X_val.npz",
        DATA_DIR / "X_test.npz", DATA_DIR / "y_train.npy",
        DATA_DIR / "y_val.npy", DATA_DIR / "y_test.npy",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Thieu file du lieu SVM:\n" + "\n".join(missing) +
            "\nHay chay: python SVM/prepare_data.py"
        )

    X_train = load_npz(DATA_DIR / "X_train.npz").toarray()
    X_val = load_npz(DATA_DIR / "X_val.npz").toarray()
    X_test = load_npz(DATA_DIR / "X_test.npz").toarray()
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    return X_train, X_val, X_test, y_train, y_val, y_test


def predict(X, weights, bias):
    scores = np.asarray(X @ weights).reshape(-1) + float(bias)
    return np.where(scores >= 0, 1, -1)


def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true != 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred != 1)))
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


def print_metrics(title, metrics):
    print(f"\n{title}:")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")


def save_json(filename, result):
    path = RESULT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    return path


def save_metrics_result(assignment, model_info, val_metrics, test_metrics):
    result = {
        "assignment": assignment,
        "model": model_info,
        "validation": val_metrics,
        "test": test_metrics,
    }
    save_json(f"assignment{assignment}.json", result)
    return result
