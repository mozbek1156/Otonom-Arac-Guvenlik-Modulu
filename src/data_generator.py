"""
data_generator.py — İki sınıf engel koordinatı üreticisi.
"""

import numpy as np
from typing import Tuple


class DataGenerator:
    """Lineer ayrılabilir iki sınıf engel koordinatı üretir."""

    def __init__(self, n_samples: int = 50, random_state: int = 42) -> None:
        if n_samples <= 0:
            raise ValueError("n_samples pozitif olmalıdır.")
        self.n_samples = n_samples
        self.random_state = random_state
        self._rng = np.random.default_rng(seed=random_state)

    def generate(self, separation: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        İki Gaussian küme üretir.
        Döndürür: X (n,2) koordinatlar, y etiketler (+1/-1)
        """
        offset = separation / 2.0
        X_pos = self._rng.standard_normal((self.n_samples, 2)) + np.array([offset, 0.0])
        X_neg = self._rng.standard_normal((self.n_samples, 2)) + np.array([-offset, 0.0])
        X = np.vstack([X_pos, X_neg])
        y = np.hstack([
            np.ones(self.n_samples, dtype=np.float64),
            -np.ones(self.n_samples, dtype=np.float64)
        ])
        return X, y

    def generate_scenario(self, scenario: str = "standard") -> Tuple[np.ndarray, np.ndarray]:
        """Senaryo adına göre veri üretir: 'standard', 'close', 'diagonal', 'asymmetric'"""
        scenarios = {
            "standard"  : self._scenario_standard,
            "close"     : self._scenario_close,
            "diagonal"  : self._scenario_diagonal,
            "asymmetric": self._scenario_asymmetric,
        }
        if scenario not in scenarios:
            raise ValueError(f"Geçersiz senaryo: '{scenario}'. Seçenekler: {list(scenarios.keys())}")
        return scenarios[scenario]()

    def _scenario_standard(self) -> Tuple[np.ndarray, np.ndarray]:
        self._rng = np.random.default_rng(seed=self.random_state)
        return self.generate(separation=4.0)

    def _scenario_close(self) -> Tuple[np.ndarray, np.ndarray]:
        self._rng = np.random.default_rng(seed=self.random_state + 1)
        return self.generate(separation=2.5)

    def _scenario_diagonal(self) -> Tuple[np.ndarray, np.ndarray]:
        self._rng = np.random.default_rng(seed=self.random_state + 2)
        n = self.n_samples
        X = np.vstack([
            self._rng.standard_normal((n, 2)) + np.array([2.0,  2.0]),
            self._rng.standard_normal((n, 2)) + np.array([-2.0, -2.0]),
        ])
        y = np.hstack([np.ones(n), -np.ones(n)])
        return X, y

    def _scenario_asymmetric(self) -> Tuple[np.ndarray, np.ndarray]:
        self._rng = np.random.default_rng(seed=self.random_state + 3)
        n_pos = self.n_samples * 2
        n_neg = max(self.n_samples // 5, 5)
        X = np.vstack([
            self._rng.standard_normal((n_pos, 2)) + np.array([3.0, 0.0]),
            self._rng.standard_normal((n_neg, 2)) + np.array([-3.0, 0.0]),
        ])
        y = np.hstack([np.ones(n_pos), -np.ones(n_neg)])
        return X, y
