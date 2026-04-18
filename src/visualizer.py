"""
visualizer.py — SVM karar sınırı ve güvenlik koridoru görselleştiricisi.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional
from .svm_model import SVMModel


class SVMVisualizer:
    """SVM sonuçlarını 2D düzlemde çizer."""

    _COLOR_POS      = "#E74C3C"   # Engel Grubu A
    _COLOR_NEG      = "#3498DB"   # Engel Grubu B
    _COLOR_BOUNDARY = "#2ECC71"   # Karar sınırı
    _COLOR_MARGIN   = "#F39C12"   # Marjin bantları
    _COLOR_SV       = "#9B59B6"   # Destek vektörleri
    _COLOR_BG       = "#1A1A2E"   # Arka plan

    def __init__(self, fig_size: tuple = (10, 8), dpi: int = 120) -> None:
        self._fig_size = fig_size
        self._dpi      = dpi
        plt.rcParams.update({
            "font.family"      : "DejaVu Sans",
            "axes.facecolor"   : "#0D1117",
            "figure.facecolor" : self._COLOR_BG,
            "axes.edgecolor"   : "#30363D",
            "axes.labelcolor"  : "white",
            "xtick.color"      : "white",
            "ytick.color"      : "white",
            "text.color"       : "white",
            "grid.color"       : "#21262D",
            "grid.alpha"       : 0.5,
        })

    def plot(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model: SVMModel,
        title: str = "SVM Guvenlik Siniri",
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """SVM sonuçlarını tek grafik olarak çizer."""
        if ax is None:
            fig, ax = plt.subplots(figsize=self._fig_size, dpi=self._dpi)
        else:
            fig = ax.get_figure()

        w, b         = model.get_weights()
        support_vecs = model.get_support_vectors()
        margin       = model.get_margin()

        x_min, x_max = X[:, 0].min() - 1.5, X[:, 0].max() + 1.5
        y_min, y_max = X[:, 1].min() - 1.5, X[:, 1].max() + 1.5

        # Karar bölgesi arka planı
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                              np.linspace(y_min, y_max, 300))
        Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=[-np.inf, 0, np.inf],
                    colors=[self._COLOR_NEG, self._COLOR_POS], alpha=0.08)

        # Marjin bandı
        ax.contourf(xx, yy, Z, levels=[-1, 1], colors=[self._COLOR_MARGIN], alpha=0.12)

        # Karar sınırı ve marjin çizgileri
        ax.contour(xx, yy, Z, levels=[0],     colors=[self._COLOR_BOUNDARY], linewidths=2.5)
        ax.contour(xx, yy, Z, levels=[-1, 1], colors=[self._COLOR_MARGIN],   linewidths=1.5, linestyles="dashed")

        # Veri noktaları
        ax.scatter(X[y == 1,  0], X[y == 1,  1], c=self._COLOR_POS, s=60,
                   edgecolors="white", linewidths=0.5, label="Engel Grubu A (+1)", zorder=3)
        ax.scatter(X[y == -1, 0], X[y == -1, 1], c=self._COLOR_NEG, s=60,
                   edgecolors="white", linewidths=0.5, label="Engel Grubu B (-1)", zorder=3)

        # Destek vektörleri
        ax.scatter(support_vecs[:, 0], support_vecs[:, 1],
                   s=200, facecolors="none", edgecolors=self._COLOR_SV,
                   linewidths=2.5, label=f"Destek Vektorleri ({len(support_vecs)})", zorder=4)

        # Bilgi kutusu
        info = (
            f"w=({w[0]:.3f}, {w[1]:.3f}), b={b:.3f}\n"
            f"Marjin: {margin:.4f}\n"
            f"||w|| : {np.linalg.norm(w):.4f}\n"
            f"SV Sayisi: {len(support_vecs)}"
        )
        ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=8.5,
                verticalalignment="top", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#161B22",
                          edgecolor="#30363D", alpha=0.9))

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("X Koordinati (m)", fontsize=11)
        ax.set_ylabel("Y Koordinati (m)", fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.legend(loc="lower right", fontsize=9, framealpha=0.8,
                  facecolor="#161B22", edgecolor="#30363D")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=self._dpi, bbox_inches="tight",
                        facecolor=self._COLOR_BG)
        if show:
            plt.show()

        return fig

    def plot_scenarios(self, scenario_results: list, save_path: Optional[str] = None) -> plt.Figure:
        """Birden fazla senaryoyu 2×2 grid olarak çizer."""
        n    = len(scenario_results)
        cols = 2
        rows = (n + 1) // cols
        fig, axes = plt.subplots(rows, cols,
                                 figsize=(self._fig_size[0] * cols, self._fig_size[1] * rows),
                                 dpi=self._dpi)
        axes = axes.flatten() if n > 1 else [axes]

        for i, result in enumerate(scenario_results):
            self.plot(result["X"], result["y"], result["model"],
                      title=result.get("name", f"Senaryo {i+1}"),
                      ax=axes[i], show=False)

        for j in range(n, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle("Otonom Arac Guvenlik Modulu — SVM Senaryo Karsilastirmasi",
                     fontsize=15, fontweight="bold", y=1.01)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=self._dpi, bbox_inches="tight",
                        facecolor=self._COLOR_BG)
        plt.show()
        return fig

    def plot_complexity(self, save_path: Optional[str] = None) -> plt.Figure:
        """O(n²) kernel ve O(n³) QP karmaşıklığını karşılaştırmalı çizer."""
        n = np.linspace(10, 500, 200)
        fig, ax = plt.subplots(figsize=(9, 6), dpi=self._dpi)

        ax.plot(n, n**2,             color="#3498DB", lw=2, label="O(n^2) — Kernel Matrisi")
        ax.plot(n, n**3 / 100,       color="#E74C3C", lw=2, label="O(n^3) — QP Cozumu (x1/100)")
        ax.plot(n, n * np.log(n),    color="#2ECC71", lw=2, label="O(n log n) — Referans")

        ax.set_xlabel("Ornek Sayisi (n)", fontsize=12)
        ax.set_ylabel("Islem Adimi (olceklendirilmis)", fontsize=12)
        ax.set_title("SVM Zaman Karmasikligi Analizi", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10, facecolor="#161B22", edgecolor="#30363D")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=self._dpi, bbox_inches="tight",
                        facecolor=self._COLOR_BG)
        plt.show()
        return fig
