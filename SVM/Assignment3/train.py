from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svm_utils import load_data, predict, evaluate, print_metrics, RESULT_DIR, save_metrics_result

C = 1.0
LEARNING_RATE = 0.001
EPOCHS = 100
TOL = 1e-5
PATIENCE = 10
RANDOM_STATE = 42


def objective(X, y, weights, bias):
    margins = y * (X @ weights + bias)
    hinge = np.maximum(0.0, 1.0 - margins)
    return float(0.5 * np.dot(weights, weights) + C * np.mean(hinge))


def train_sgd(X, y):
    rng = np.random.default_rng(RANDOM_STATE)
    weights = np.zeros(X.shape[1])
    bias = 0.0
    best_weights = weights.copy()
    best_bias = bias
    best_loss = float("inf")
    stale_epochs = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        for i in rng.permutation(len(y)):
            margin = y[i] * (np.dot(weights, X[i]) + bias)
            if margin >= 1:
                grad_w = weights
                grad_b = 0.0
            else:
                grad_w = weights - C * y[i] * X[i]
                grad_b = -C * y[i]

            weights -= LEARNING_RATE * grad_w
            bias -= LEARNING_RATE * grad_b

        current_loss = objective(X, y, weights, bias)
        history.append(current_loss)

        if current_loss < best_loss - TOL:
            best_loss = current_loss
            best_weights = weights.copy()
            best_bias = bias
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Objective = {current_loss:.6f}, Best = {best_loss:.6f}")

        if stale_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    return best_weights, best_bias, history, epoch, best_loss


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    print(f"Train: {X_train.shape}\nValidation: {X_val.shape}\nTest: {X_test.shape}")

    weights, bias, history, epochs_run, best_loss = train_sgd(X_train, y_train)
    val_metrics = evaluate(y_val, predict(X_val, weights, bias))
    test_metrics = evaluate(y_test, predict(X_test, weights, bias))

    print("\nSOFT-MARGIN SVM - STOCHASTIC GRADIENT DESCENT (NUMPY)")
    print(f"C: {C}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {epochs_run}")
    print(f"Best objective: {best_loss:.10f}")
    print_metrics("VALIDATION", val_metrics)
    print_metrics("TEST", test_metrics)

    np.savez(RESULT_DIR / "assignment3_model.npz", weights=weights, bias=bias)
    np.save(RESULT_DIR / "assignment3_loss.npy", np.asarray(history))
    save_metrics_result(3, {
        "method": "Soft-margin SVM, primal objective, SGD (NumPy)",
        "C": C, "learning_rate": LEARNING_RATE, "epochs": epochs_run,
    }, val_metrics, test_metrics)
    print("\nDa luu mo hinh va ket qua!")


if __name__ == "__main__":
    main()
