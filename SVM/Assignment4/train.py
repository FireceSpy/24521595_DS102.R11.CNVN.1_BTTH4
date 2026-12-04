from pathlib import Path
import sys
import json
import joblib
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svm_utils import load_data, evaluate, print_metrics, RESULT_DIR, save_metrics_result


def load_previous_results():
    results = {}
    for assignment in (1, 2, 3):
        path = RESULT_DIR / f"assignment{assignment}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                results[assignment] = json.load(f)
    return results


def compare_models(previous, current):
    print("\nSO SANH CAC MO HINH")
    print(f"{'Mo hinh':<20}{'Val F1':>10}{'Test F1':>12}{'Val Acc':>12}{'Test Acc':>12}")
    for assignment in (1, 2, 3):
        if assignment not in previous:
            continue
        result = previous[assignment]
        print(
            f"{('Assignment ' + str(assignment)):<20}"
            f"{result['validation']['f1']:>10.4f}"
            f"{result['test']['f1']:>12.4f}"
            f"{result['validation']['accuracy']:>12.4f}"
            f"{result['test']['accuracy']:>12.4f}"
        )
    print(
        f"{'Assignment 4 (SVC)':<20}"
        f"{current['validation']['f1']:>10.4f}"
        f"{current['test']['f1']:>12.4f}"
        f"{current['validation']['accuracy']:>12.4f}"
        f"{current['test']['accuracy']:>12.4f}"
    )


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    print(f"Train: {X_train.shape}\nValidation: {X_val.shape}\nTest: {X_test.shape}")

    model = SVC(C=1.0, kernel="linear", random_state=42)
    model.fit(X_train, y_train)

    val_metrics = evaluate(y_val, model.predict(X_val))
    test_metrics = evaluate(y_test, model.predict(X_test))

    print("\nHUAN LUYEN SVM SCIKIT-LEARN")
    print(f"Kernel: {model.kernel}")
    print(f"C: {model.C}")
    print(f"So Support Vectors: {int(model.n_support_.sum())}")
    print_metrics("VALIDATION", val_metrics)
    print_metrics("TEST", test_metrics)

    joblib.dump(model, RESULT_DIR / "assignment4_model.pkl")
    result = save_metrics_result(
        4, {"method": "Scikit-learn SVC", "kernel": model.kernel, "C": model.C},
        val_metrics, test_metrics
    )
    compare_models(load_previous_results(), result)
    print("\nDa luu mo hinh va ket qua!")


if __name__ == "__main__":
    main()
