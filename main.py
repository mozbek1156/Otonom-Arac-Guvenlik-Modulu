"""
main.py — Otonom Araç Navigasyon Güvenlik Modülü — Ana çalıştırıcı.
"""

import sys
import io
import time
import numpy as np
from src.data_generator import DataGenerator
from src.svm_model       import SVMModel
from src.visualizer      import SVMVisualizer

# Windows terminali UTF-8 moduna al
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass


def print_banner() -> None:
    print("""
+--------------------------------------------------------------+
|  OTONOM ARAC NAVIGASYON --- GUVENLIK MODULU                  |
|  Support Vector Machine (Hard-Margin SVM)                    |
|  Maksimum Marjin Siniflandirici                              |
+--------------------------------------------------------------+
    """)


def run_scenario(generator: DataGenerator, visualizer: SVMVisualizer,
                 scenario: str, name: str) -> dict:
    """Veri üret → modeli eğit → sonuçları yazdır."""
    print(f"\n{'='*55}\n  {name}\n{'='*55}")

    X, y = generator.generate_scenario(scenario)
    print(f"  Sinif +1: {int(np.sum(y==1))} nokta | Sinif -1: {int(np.sum(y==-1))} nokta")

    model = SVMModel()
    t0 = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - t0

    s = model.get_summary()
    print(f"  Egitim suresi : {elapsed*1000:.2f} ms")
    print(f"  w             : {[round(v,4) for v in s['w']]}")
    print(f"  b             : {s['b']}")
    print(f"  Marjin        : {s['margin']}")
    print(f"  SV sayisi     : {s['n_support_vectors']}")
    print(f"  Dogruluk      : %{model.score(X, y)*100:.1f}")

    return {"name": name, "X": X, "y": y, "model": model}


def print_complexity_table() -> None:
    print(f"\n{'='*55}")
    print("  ZAMAN KARMASIKLIGI ANALIZI")
    print(f"{'='*55}")
    rows = [
        ("Veri Uretimi",      "O(n)",    "O(n)"),
        ("Kernel Matrisi",    "O(n^2*d)","O(n^2)"),
        ("QP Optimizasyonu",  "O(n^3)",  "O(n^2)"),
        ("w,b Hesaplama",     "O(nsv*d)","O(d)"),
        ("Tahmin (predict)",  "O(n*d)",  "O(d)"),
        ("TOPLAM",            "O(n^3)",  "O(n^2)"),
    ]
    print(f"  {'Adim':<22} {'Zaman':<12} {'Alan'}")
    print(f"  {'-'*22} {'-'*12} {'-'*8}")
    for r in rows:
        print(f"  {r[0]:<22} {r[1]:<12} {r[2]}")
    print(f"\n  Neden optimal? Konveks QP => garantili global minimum.")
    print(f"{'='*55}\n")


def main() -> None:
    print_banner()

    generator  = DataGenerator(n_samples=60, random_state=42)
    visualizer = SVMVisualizer(fig_size=(10, 8), dpi=120)

    configs = [
        ("standard",   "Standart — Genis Guvenlik Koridoru"),
        ("close",      "Dar Koridor — Siniflar Birbirine Yakin"),
        ("diagonal",   "Capraz Ayrim"),
        ("asymmetric", "Asimetrik — Dengesiz Engel Dagilimi"),
    ]

    results = [run_scenario(generator, visualizer, code, name) for code, name in configs]

    print_complexity_table()

    print("Grafikler aciliyor...")
    visualizer.plot_scenarios(results, save_path="svm_scenarios.png")
    visualizer.plot_complexity(save_path="svm_complexity.png")

    print("Tamam!\n  -> svm_scenarios.png\n  -> svm_complexity.png")


if __name__ == "__main__":
    main()
