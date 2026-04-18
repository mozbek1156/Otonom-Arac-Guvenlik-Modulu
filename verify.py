import sys, io
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8','utf8'):
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass
from src.data_generator import DataGenerator
from src.svm_model import SVMModel

gen = DataGenerator(n_samples=60, random_state=42)
X, y = gen.generate(separation=4.0)
model = SVMModel().fit(X, y)
s = model.get_summary()
print("=== SONUCLAR ===")
print("w =", s["w"])
print("b =", s["b"])
print("Marjin (Guvenlik Koridoru) =", s["margin"])
print("Destek Vektor Sayisi =", s["n_support_vectors"])
acc = model.score(X, y)
print(f"Dogruluk = %{acc*100:.1f}")
print("OK - Model calisiyor!")
