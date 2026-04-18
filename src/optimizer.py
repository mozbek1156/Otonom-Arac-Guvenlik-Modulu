"""
optimizer.py — SVM dual problemi için Quadratic Programming çözücüsü.

Dual form:  min  (1/2) α^T Q α - 1^T α
            s.t. y^T α = 0,  α ≥ 0
Q[i,j] = yi * yj * (xi · xj)

Zaman karmaşıklığı: O(n³) — interior-point QP dominant
"""

import numpy as np
import cvxopt
import cvxopt.solvers
from typing import Tuple

cvxopt.solvers.options["show_progress"] = False
cvxopt.solvers.options["abstol"]  = 1e-7
cvxopt.solvers.options["reltol"]  = 1e-6
cvxopt.solvers.options["feastol"] = 1e-7
cvxopt.solvers.options["maxiters"] = 300


class SVMOptimizer:
    """Hard-margin SVM dual optimizasyon çözücüsü (CVXOPT)."""

    _ALPHA_THRESHOLD: float = 1e-5  # Lagrange sıfır eşiği

    def __init__(self) -> None:
        pass

    def solve(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        QP çözerek Lagrange çarpanlarını (α) döndürür.  O(n³)
        Döndürür: alphas, support_mask (bool), support_indices
        """
        n = X.shape[0]

        # Kernel (Gram) matrisi: Q[i,j] = yi*yj*(xi·xj)
        yy = y.reshape(-1, 1) @ y.reshape(1, -1)
        Q  = yy * (X @ X.T)
        Q += 1e-6 * np.eye(n)  # nümerik kararlılık (Tikhonov regularizasyonu)

        # CVXOPT formatı
        P = cvxopt.matrix(Q, tc="d")
        q = cvxopt.matrix(-np.ones(n), tc="d")
        G = cvxopt.matrix(-np.eye(n), tc="d")
        h = cvxopt.matrix(np.zeros(n), tc="d")
        A = cvxopt.matrix(y.reshape(1, -1), tc="d")
        b = cvxopt.matrix(np.zeros(1), tc="d")

        sol = cvxopt.solvers.qp(P, q, G, h, A, b)

        if sol["status"] != "optimal":
            raise ValueError(f"QP başarısız: {sol['status']}. Veri lineer ayrılabilir olmayabilir.")

        alphas          = np.array(sol["x"]).flatten()
        support_mask    = alphas > self._ALPHA_THRESHOLD
        support_indices = np.where(support_mask)[0]

        return alphas, support_mask, support_indices

    def compute_weights(
        self, X: np.ndarray, y: np.ndarray,
        alphas: np.ndarray, support_indices: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        w = Σ αi yi xi  (destek vektörler üzerinden)
        b = mean(yi - w^T xi)  (sayısal kararlılık için ortalama)
        """
        # Ağırlık vektörü
        w = np.sum(
            (alphas[support_indices] * y[support_indices])[:, np.newaxis]
            * X[support_indices],
            axis=0,
        )
        # Bias
        b = float(np.mean(y[support_indices] - X[support_indices] @ w))
        return w, b
