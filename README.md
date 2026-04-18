# Otonom Araç Navigasyon Sistemi — Güvenlik Modülü (SVM)

## Proje Özeti

Bu proje, otonom araç navigasyon sistemleri için **Hard-Margin Support Vector Machine (SVM)** tabanlı bir güvenlik modülü implementasyonudur. İki boyutlu düzlemdeki engel koordinatlarını en geniş "güvenlik koridoru" ile ayıran optimal karar sınırını bulur.

### Temel Kavramlar

| Kavram | Açıklama |
|--------|----------|
| **Hyperplane** | `w^T x + b = 0` — Karar sınırı |
| **Margin** | `2 / ‖w‖` — Güvenlik koridoru genişliği |
| **Support Vectors** | Her sınıftan sınıra en yakın noktalar |
| **Optimizasyon** | QP (Quadratic Programming) — O(n³) |

---

## Proje Yapısı

```
svm_navigation/
├── src/
│   ├── __init__.py          # Paket tanımlayıcı
│   ├── data_generator.py    # Engel koordinatı üretici
│   ├── optimizer.py         # QP tabanlı dual optimizasyon çözücüsü
│   ├── svm_model.py         # Ana SVM model sınıfı (fit/predict/analiz)
│   └── visualizer.py        # Görselleştirme motoru
├── tests/
│   └── test_svm.py          # Birim & entegrasyon testleri
├── main.py                  # Ana çalıştırma noktası
├── requirements.txt         # Python bağımlılıkları
└── README.md
```

---

## Kurulum

```bash
# Sanal ortam oluştur (önerilir)
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac

# Bağımlılıkları yükle
pip install -r requirements.txt
```

---

## Çalıştırma

```bash
# Ana program (4 senaryo + grafik)
python main.py

# Testler
python tests/test_svm.py
# veya
python -m pytest tests/ -v
```

---

## Algoritma Nasıl Çalışır?

### 1. Hard-Margin SVM — Matematiksel Model

**Primal formülasyon:**
```
minimize:   (1/2) ‖w‖²
subject to: yᵢ (wᵀxᵢ + b) ≥ 1  ∀i
```

**Dual formülasyon (Lagrangian):**
```
maximize:   Σ αᵢ - (1/2) Σᵢ Σⱼ αᵢ αⱼ yᵢ yⱼ (xᵢ · xⱼ)
subject to: αᵢ ≥ 0,  Σ αᵢ yᵢ = 0
```

### 2. Neden Bu Sınır "En Güvenli"?

- **Konveks optimizasyon** → garantili **global minimum** → en büyük marjin
- Marjin ne kadar büyük → araç rotasının her iki engel grubuna uzaklığı o kadar büyük
- SVM, tüm lineer ayrılabilir veriler için **tek ve benzersiz** optimal çözüm üretir
- Destek vektörleri dışındaki noktalar çözümü etkilemez → **robust**

### 3. Zaman Karmaşıklığı

| Adım | Zaman | Alan |
|------|-------|------|
| Veri Üretimi | O(n) | O(n) |
| Kernel Matrisi | O(n²·d) | O(n²) |
| QP Optimizasyonu | **O(n³)** | O(n²) |
| w, b Hesaplama | O(n_sv·d) | O(d) |
| Tahmin (predict) | O(n·d) | O(d) |
| **Toplam** | **O(n³)** | **O(n²)** |

---

## Senaryolar

| Senaryo | Açıklama |
|---------|----------|
| `standard` | Geniş güvenlik koridoru — ideal durum |
| `close` | Dar koridor — sınıflar birbirine yakın |
| `diagonal` | Çapraz ayrım — köşegen doğrultusunda |
| `asymmetric` | Asimetrik yoğunluk — gerçekçi trafik simülasyonu |

---

## OOP Mimarisi

```
┌─────────────────┐     uses     ┌──────────────────┐
│  DataGenerator  │ ──────────▶  │   SVMModel       │
└─────────────────┘              │  + fit()         │
                                 │  + predict()     │
┌─────────────────┐     uses     │  + get_margin()  │
│  SVMVisualizer  │ ──────────▶  │  + get_summary() │
└─────────────────┘              └──────┬───────────┘
                                        │ uses
                                 ┌──────▼───────────┐
                                 │  SVMOptimizer    │
                                 │  + solve()       │
                                 │  + compute_w_b() │
                                 └──────────────────┘
```

---

## Bağımlılıklar

- **numpy** — matris işlemleri
- **cvxopt** — Quadratic Programming çözücüsü (interior-point)
- **matplotlib** — görselleştirme
- **scikit-learn** — doğrulama ve karşılaştırma (isteğe bağlı)
- **scipy** — yardımcı sayısal hesaplamalar
