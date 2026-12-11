"""K4 – SHAP açıklamaları. Kurulum: pip install -e ".[ml]"

RF  : shap.TreeExplainer (kesin, hızlı). Pipeline'dan 'clf' adımını al; girdi ölçeklenmiş X.
LSTM: shap.GradientExplainer ya da DeepExplainer; arka plan = eğitim fold'undan
      config.shap.background_size pencere. Çıktı (N, L, C) → kanal önemi için L ekseninde
      |SHAP| ortalaması.

Doktor için yorum: SHAP değeri, o özelliğin tahmini "ortalama hastadan" o sınıfa doğru ne
kadar ittiğidir (olasılık değil, model çıktısı ölçeğinde). Arka plan ve test kümesi
aynı fold'dan karıştırılmamalı.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def shap_values_tree(pipe, X: pd.DataFrame, background: pd.DataFrame | None = None) -> np.ndarray:
    """(N, F, K) SHAP değerleri (K = sınıf)."""
    import shap
    Xs = pipe.named_steps["scaler"].transform(np.asarray(X, dtype=float))
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])     # interventional değil: arka plan gerekmez
    sv = explainer.shap_values(Xs, check_additivity=False)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 2:                                            # ikili sınıf eski API
        sv = sv[..., None]
    return sv


def top_features(shap_row: np.ndarray, feature_names: list[str], class_idx: int, k: int) -> pd.DataFrame:
    """Tek bir örnek için seçilen sınıfa en çok katkı veren k özellik → [feature, shap]."""
    vals = np.asarray(shap_row)
    vals = vals[:, class_idx] if vals.ndim == 2 else vals
    order = np.argsort(-np.abs(vals), kind="stable")[:k]
    return pd.DataFrame({"feature": [feature_names[i] for i in order], "shap": vals[order].astype(float)})


def plot_summary(shap_values: np.ndarray, X: pd.DataFrame, class_names: list[str], path: Any,
                 max_display: int) -> None:
    """Sınıf başına beeswarm grafikleri + genel bar grafiği, yüksek çözünürlük.

    ``path`` bir klasördür; shap_summary_<sınıf>.png ve shap_bar_all.png yazılır.
    """
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    for ci, cname in enumerate(class_names):
        plt.figure()
        shap.summary_plot(shap_values[:, :, ci], X, max_display=max_display, show=False)
        plt.title(f"SHAP – {cname}")
        plt.tight_layout()
        plt.savefig(out / f"shap_summary_{cname}.png", dpi=300, bbox_inches="tight")
        plt.close("all")
    mean_abs = np.abs(shap_values).mean(axis=0)                 # (F, K)
    order = np.argsort(-mean_abs.sum(1))[:max_display][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(order) + 1.5))
    left = np.zeros(len(order))
    for ci, cname in enumerate(class_names):
        ax.barh(np.array(X.columns)[order], mean_abs[order, ci], left=left, label=cname)
        left += mean_abs[order, ci]
    ax.set_xlabel("ortalama |SHAP|")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "shap_bar_all.png", dpi=300)
    plt.close(fig)
