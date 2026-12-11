"""Doğrusal olmayan dinamik öznitelikler: DFA-α ve Sample Entropy.

Hausdorff vd. (1996, 1997): sağlıklı yürüyüşte stride serisi uzun erimli fraktal korelasyon
taşır (DFA-α ≈ 0.9–1.0); Huntington'da ve yaşlanmada α düşer (rastgeleliğe, 0.5'e yaklaşır).
Bu öznitelikler 32 adımlık pencerede güvenilir hesaplanamaz, bu yüzden DENEK BAŞINA tüm
temiz stride serisinden hesaplanır. Yalnızca o deneğin kendi verisi kullanıldığından
denek bazlı CV'de sızıntı yaratmaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def dfa_alpha(x: np.ndarray, min_scale: int = 4, max_frac: float = 0.25, n_scales: int = 12) -> float:
    """Detrended Fluctuation Analysis ölçekleme üssü α (1. derece detrend, örtüşmesiz kutular).

    y(k) = Σ (x_i − x̄);  F(n) = sqrt(mean_kutular(RMS(y − doğrusal_uyum)²));  α = eğim(log F, log n)
    Beyaz gürültü → α≈0.5, 1/f → α≈1.0, Brown gürültüsü → α≈1.5.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    N = len(x)
    max_scale = int(N * max_frac)
    if N < 4 * min_scale or max_scale <= min_scale:
        return float("nan")
    y = np.cumsum(x - x.mean())
    scales = np.unique(np.floor(np.logspace(np.log10(min_scale), np.log10(max_scale), n_scales)).astype(int))
    F = []
    for n in scales:
        k = N // n
        seg = y[: k * n].reshape(k, n)
        t = np.arange(n)
        A = np.vstack([t, np.ones(n)]).T
        coef, *_ = np.linalg.lstsq(A, seg.T, rcond=None)
        resid = seg - (A @ coef).T
        F.append(np.sqrt(np.mean(resid ** 2)))
    F = np.asarray(F)
    ok = F > 0
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(scales[ok]), np.log(F[ok]), 1)[0])


def sample_entropy(x: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """Sample Entropy (Richman & Moorman 2000). r, serinin std'sinin katı olarak verilir.

    SampEn = −ln(A/B); B: m uzunluklu eşleşme sayısı, A: m+1 uzunluklu (öz-eşleşme hariç).
    Düşük = düzenli/öngörülebilir, yüksek = karmaşık/düzensiz.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    N = len(x)
    if N < m + 10:
        return float("nan")
    tol = r * np.std(x)
    if tol == 0:
        return 0.0

    def count(mm: int) -> int:
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)[: N - m]   # aynı sayıda şablon
        d = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        return int((d <= tol).sum() - len(emb))                         # öz-eşleşmeleri çıkar

    B, A = count(m), count(m + 1)
    if A == 0 or B == 0:
        return float("nan")
    return float(-np.log(A / B))


NONLINEAR_CHANNELS = ("stride_l", "stride_r")


def subject_nonlinear_features(steps_clean: pd.DataFrame, channels=NONLINEAR_CHANNELS) -> pd.DataFrame:
    """Denek başına DFA-α ve SampEn → index=subject_id."""
    rows = []
    for sid, g in steps_clean.groupby("subject_id", sort=False):
        row = {"subject_id": sid}
        for ch in channels:
            s = g[ch].to_numpy(dtype=float)
            row[f"{ch}__dfa_alpha"] = dfa_alpha(s)
            row[f"{ch}__sampen"] = sample_entropy(s)
        rows.append(row)
    return pd.DataFrame(rows).set_index("subject_id")
