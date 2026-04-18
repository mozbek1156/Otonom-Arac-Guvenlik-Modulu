"""
test_svm.py — SVM güvenlik modülü birim testleri.
Çalıştırma: python tests/test_svm.py
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generator import DataGenerator
from src.svm_model       import SVMModel
from src.optimizer       import SVMOptimizer


class TestDataGenerator(unittest.TestCase):

    def setUp(self):
        self.gen = DataGenerator(n_samples=30, random_state=0)

    def test_output_shapes(self):
        X, y = self.gen.generate()
        self.assertEqual(X.shape, (60, 2))
        self.assertEqual(y.shape, (60,))

    def test_labels_are_binary(self):
        _, y = self.gen.generate()
        self.assertEqual(set(y.tolist()), {1.0, -1.0})

    def test_balanced_classes(self):
        _, y = self.gen.generate()
        self.assertEqual(np.sum(y == 1),  30)
        self.assertEqual(np.sum(y == -1), 30)

    def test_valid_scenarios(self):
        for s in ["standard", "close", "diagonal", "asymmetric"]:
            X, y = self.gen.generate_scenario(s)
            self.assertIsInstance(X, np.ndarray)

    def test_invalid_scenario_raises(self):
        with self.assertRaises(ValueError):
            self.gen.generate_scenario("bilinmeyen")

    def test_invalid_n_samples(self):
        with self.assertRaises(ValueError):
            DataGenerator(n_samples=-1)

    def test_reproducibility(self):
        g1 = DataGenerator(n_samples=20, random_state=99)
        g2 = DataGenerator(n_samples=20, random_state=99)
        X1, _ = g1.generate()
        X2, _ = g2.generate()
        np.testing.assert_array_equal(X1, X2)


class TestSVMModel(unittest.TestCase):

    def setUp(self):
        gen = DataGenerator(n_samples=40, random_state=42)
        self.X, self.y = gen.generate(separation=4.0)
        self.model = SVMModel()

    def test_fit_returns_self(self):
        self.assertIs(self.model.fit(self.X, self.y), self.model)

    def test_predict_shape(self):
        self.model.fit(self.X, self.y)
        self.assertEqual(self.model.predict(self.X).shape, self.y.shape)

    def test_predict_binary_output(self):
        self.model.fit(self.X, self.y)
        self.assertTrue(set(self.model.predict(self.X).tolist()).issubset({1.0, -1.0}))

    def test_high_accuracy(self):
        self.model.fit(self.X, self.y)
        self.assertGreaterEqual(self.model.score(self.X, self.y), 0.95)

    def test_margin_positive(self):
        self.model.fit(self.X, self.y)
        self.assertGreater(self.model.get_margin(), 0.0)

    def test_support_vectors_exist(self):
        self.model.fit(self.X, self.y)
        self.assertGreaterEqual(len(self.model.get_support_vectors()), 2)

    def test_weights_shape(self):
        self.model.fit(self.X, self.y)
        w, b = self.model.get_weights()
        self.assertEqual(w.shape, (2,))
        self.assertIsInstance(b, float)

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            SVMModel().predict(self.X)

    def test_invalid_labels_raises(self):
        y_wrong = np.where(self.y == -1, 0, 1).astype(float)
        with self.assertRaises(ValueError):
            self.model.fit(self.X, y_wrong)

    def test_summary_keys(self):
        self.model.fit(self.X, self.y)
        keys = {"w", "b", "margin", "n_support_vectors", "support_vector_indices", "w_norm"}
        self.assertTrue(keys.issubset(self.model.get_summary().keys()))

    def test_support_vectors_immutable(self):
        """get_support_vectors() kopya döndürmeli — dışarıdan değiştirilememeli."""
        self.model.fit(self.X, self.y)
        sv = self.model.get_support_vectors()
        sv[:] = 9999.0
        self.assertFalse(np.all(self.model.get_support_vectors() == 9999.0))


class TestSVMOptimizerIntegration(unittest.TestCase):

    def test_alphas_non_negative(self):
        """KKT koşulu: tüm Lagrange çarpanları ≥ 0."""
        gen = DataGenerator(n_samples=30, random_state=42)
        X, y = gen.generate(separation=4.0)
        alphas, _, _ = SVMOptimizer().solve(X, y)
        self.assertTrue(np.all(alphas >= -1e-6))

    def test_complementary_slackness(self):
        """KKT tamamlayıcı gevşeklik: destek vektörlerin fonksiyonel marjini ≈ 1."""
        gen = DataGenerator(n_samples=30, random_state=7)
        X, y = gen.generate(separation=4.0)
        model = SVMModel().fit(X, y)
        w, b  = model.get_weights()
        sv    = model.get_support_vectors()
        sv_y  = y[model._support_indices]
        np.testing.assert_allclose(sv_y * (sv @ w + b), np.ones(len(sv)), atol=1e-2)


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestDataGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestSVMModel))
    suite.addTests(loader.loadTestsFromTestCase(TestSVMOptimizerIntegration))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
