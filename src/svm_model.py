"""
svm_model.py — Hard-Margin SVM modeli (fit / predict / analiz).

Hyperplane : w^T x + b = 0
Margin     : 2 / ||w||   (güvenlik koridoru)
Optimum    : Konveks QP → garantili global minimum → en büyük marjin
"""

import numpy as np
from typing import Optional
from .optimizer import SVMOptimizer


class SVMModel:
    """
    Hard-Margin SVM ile maksimum marjinli güvenlik sınırı bulucu.
    Scikit-learn uyumlu arayüz: fit() → predict()
    """

    def __init__(self) -> None:
        self._optimizer      = SVMOptimizer()
        self._w: Optional[np.ndarray] = None
        self._b: float                = 0.0
        self._alphas         = None
        self._support_vectors= None
        self._support_labels = None
        self._support_indices= None
        self._is_fitted      = False
        self._margin         = 0.0

    # ── Eğitim ──────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMModel":
        """QP çözer, w ve b hesaplar, modeli eğitir.  O(n³)"""
        self._validate_input(X, y)

        alphas, support_mask, support_indices = self._optimizer.solve(X, y)
        w, b = self._optimizer.compute_weights(X, y, alphas, support_indices)

        self._alphas          = alphas
        self._w               = w
        self._b               = b
        self._support_indices = support_indices
        self._support_vectors = X[support_indices].copy()
        self._support_labels  = y[support_indices].copy()
        self._is_fitted       = True

        w_norm = float(np.linalg.norm(w))
        self._margin = 2.0 / w_norm if w_norm > 1e-12 else 0.0

        return self

    # ── Tahmin ──────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """ŷ = sign(w^T x + b)   O(n·d)"""
        self._check_fitted()
        return np.sign(X @ self._w + self._b)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Ham karar skoru (sınıra imzalı uzaklık).  O(n·d)"""
        self._check_fitted()
        return X @ self._w + self._b

    # ── Analiz ──────────────────────────────────────────────────
    def get_margin(self) -> float:
        """Güvenlik koridoru genişliği = 2 / ||w||"""
        self._check_fitted()
        return self._margin

    def get_support_vectors(self) -> np.ndarray:
        """Sınıra en yakın noktaları (destek vektörler) döndürür."""
        self._check_fitted()
        return self._support_vectors.copy()

    def get_weights(self):
        """(w, b) çiftini döndürür."""
        self._check_fitted()
        return self._w.copy(), self._b

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Doğruluk oranı [0, 1]."""
        return float(np.mean(self.predict(X) == y))

    def get_summary(self) -> dict:
        """Model parametrelerini sözlük olarak döndürür."""
        self._check_fitted()
        return {
            "w"                    : self._w.tolist(),
            "b"                    : round(self._b, 6),
            "margin"               : round(self._margin, 6),
            "n_support_vectors"    : len(self._support_indices),
            "support_vector_indices": self._support_indices.tolist(),
            "w_norm"               : round(float(np.linalg.norm(self._w)), 6),
        }

    # ── Doğrulama (private) ──────────────────────────────────────
    @staticmethod
    def _validate_input(X: np.ndarray, y: np.ndarray) -> None:
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X ve y numpy.ndarray olmalıdır.")
        if X.ndim != 2:
            raise ValueError(f"X 2D olmalıdır, alınan: {X.ndim}D.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X ve y örnek sayısı eşleşmiyor.")
        if not set(y.tolist()).issubset({1.0, -1.0}):
            raise ValueError("Etiketler yalnızca +1 ve -1 olabilir.")
        if len(set(y.tolist())) < 2:
            raise ValueError("En az iki farklı sınıf gereklidir.")

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model henüz eğitilmedi. Önce fit(X, y) çağırın.")
