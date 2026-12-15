"""Online logistic regression: one gradient step per batch of newly graded calls."""
import numpy as np


class OnlineLogit:
    def __init__(self, n_features: int, lr0: float = 0.05, l2: float = 0.001):
        self.n = n_features
        self.lr0 = lr0
        self.l2 = l2
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.t = 0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.asarray(X, dtype=float) @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[ok], y[ok]
        if len(y) == 0:
            return
        lr = self.lr0 / np.sqrt(1 + self.t / 50)
        err = self.predict_proba(X) - y
        grad_w = X.T @ err / len(y) + self.l2 * self.weights
        grad_b = err.mean()
        self.weights = self.weights - lr * grad_w
        self.bias = self.bias - lr * grad_b
        self.t += 1

    def to_dict(self) -> dict:
        return {"n": self.n, "lr0": self.lr0, "l2": self.l2, "t": self.t,
                "weights": self.weights.tolist(), "bias": self.bias}

    @classmethod
    def from_dict(cls, d: dict) -> "OnlineLogit":
        m = cls(d["n"], d["lr0"], d["l2"])
        m.weights = np.array(d["weights"], dtype=float)
        m.bias = float(d["bias"])
        m.t = int(d["t"])
        return m
