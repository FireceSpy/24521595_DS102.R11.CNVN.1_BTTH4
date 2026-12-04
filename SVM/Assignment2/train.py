from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svm_utils import load_data, predict, evaluate, print_metrics, RESULT_DIR, save_metrics_result

C = 1.0
TOL = 3e-3
EPSILON = 1e-8
MAX_SWEEPS = 5000
RANDOM_STATE = 42


def train_soft_margin_smo(X, y):
    n = len(y)
    K = X @ X.T
    alpha = np.zeros(n)
    b = 0.0
    rng = np.random.default_rng(RANDOM_STATE)
    total_updates = 0
    max_violation = float("inf")

    def decision(i):
        return float(np.dot(alpha * y, K[:, i]) + b)

    for sweep in range(1, MAX_SWEEPS + 1):
        changed = 0
        for i in rng.permutation(n):
            Ei = decision(i) - y[i]
            ri = y[i] * Ei

            if alpha[i] <= EPSILON:
                if ri >= -TOL:
                    continue
            elif alpha[i] >= C - EPSILON:
                if ri <= TOL:
                    continue
            elif abs(ri) <= TOL:
                continue

            candidates = np.arange(n)
            candidates = candidates[candidates != i]
            j = int(rng.choice(candidates))
            Ej = decision(j) - y[j]
            ai_old, aj_old = alpha[i], alpha[j]

            if y[i] != y[j]:
                L = max(0.0, aj_old - ai_old)
                H = min(C, C + aj_old - ai_old)
            else:
                L = max(0.0, ai_old + aj_old - C)
                H = min(C, ai_old + aj_old)
            if H - L <= EPSILON:
                continue

            eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
            if eta >= -EPSILON:
                continue

            alpha[j] = aj_old - y[j] * (Ei - Ej) / eta
            alpha[j] = np.clip(alpha[j], L, H)
            if abs(alpha[j] - aj_old) < EPSILON:
                alpha[j] = aj_old
                continue

            alpha[i] = ai_old + y[i] * y[j] * (aj_old - alpha[j])
            b1 = b - Ei - y[i] * (alpha[i] - ai_old) * K[i, i] - y[j] * (alpha[j] - aj_old) * K[i, j]
            b2 = b - Ej - y[i] * (alpha[i] - ai_old) * K[i, j] - y[j] * (alpha[j] - aj_old) * K[j, j]
            if EPSILON < alpha[i] < C - EPSILON:
                b = b1
            elif EPSILON < alpha[j] < C - EPSILON:
                b = b2
            else:
                b = (b1 + b2) / 2.0

            changed += 1
            total_updates += 1

        margins = y * (K @ (alpha * y) + b)
        violations = np.zeros(n)
        for k in range(n):
            if alpha[k] <= EPSILON:
                violations[k] = max(0.0, 1.0 - margins[k])
            elif alpha[k] >= C - EPSILON:
                violations[k] = max(0.0, margins[k] - 1.0)
            else:
                violations[k] = abs(margins[k] - 1.0)
        max_violation = float(np.max(violations))
        if changed == 0 and max_violation <= TOL:
            break

    weights = X.T @ (alpha * y)
    return weights, b, alpha, {
        "sweeps": sweep,
        "updates": total_updates,
        "max_kkt_violation": max_violation,
        "converged": bool(max_violation <= TOL),
    }


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    print(f"Train: {X_train.shape}\nValidation: {X_val.shape}\nTest: {X_test.shape}")

    weights, bias, alpha, info = train_soft_margin_smo(X_train, y_train)
    val_metrics = evaluate(y_val, predict(X_val, weights, bias))
    test_metrics = evaluate(y_test, predict(X_test, weights, bias))

    print("\nSOFT-MARGIN SVM - SMO (NUMPY)")
    print(f"C: {C}")
    print(f"So lan quet: {info['sweeps']}")
    print(f"Tong so lan cap nhat: {info['updates']}")
    print(f"So Support Vectors: {int(np.sum(alpha > EPSILON))}")
    print(f"Support Vectors tai C: {int(np.sum(alpha >= C - EPSILON))}")
    print(f"Maximum KKT violation: {info['max_kkt_violation']:.6f}")
    print(f"Converged: {info['converged']}")
    print_metrics("VALIDATION", val_metrics)
    print_metrics("TEST", test_metrics)

    np.savez(RESULT_DIR / "assignment2_model.npz", weights=weights, bias=bias, alpha=alpha, C=C)
    save_metrics_result(2, {"method": "Soft-margin SVM, Linear kernel, SMO (NumPy)", "C": C}, val_metrics, test_metrics)
    print("\nDa luu mo hinh va ket qua!")


if __name__ == "__main__":
    main()
