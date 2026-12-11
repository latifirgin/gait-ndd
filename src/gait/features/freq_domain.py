"""K2 – Frekans bölgesi özellikleri.

Örnekleme ekseni ADIM indeksidir: frekans birimi "döngü/adım", aralık [0, 0.5].

Ön işlem: x̃ = x − mean(x)  (config.features.detrend = constant). Aksi hâlde DC
bileşeni her pencerede baskın frekansı 0 yapar ve özellik bilgisiz olur.

Güç spektrumu (tek yanlı): P_k = |FFT(x̃)_k|² , k = 0..⌊L/2⌋ , f_k = k/L

dominant_freq : f_{k*}, k* = argmax_{k≥1} P_k        (DC hariç)
spectral_entropy : p_k = P_k / Σ_{j≥1} P_j ,
                   H = −Σ_{k≥1} p_k log2 p_k / log2(K)   ∈ [0, 1]  (K = terim sayısı)
                   Tek bir sinüs → H≈0 ; beyaz gürültü → H≈1. Σ P = 0 (sabit sinyal) → 0.
"""
from __future__ import annotations

import numpy as np


def power_spectrum(X: np.ndarray, detrend: str = "constant") -> tuple[np.ndarray, np.ndarray]:
    """(N, L, C) → (freqs (K,), P (N, K, C))"""
    X = np.asarray(X, dtype=float)
    if detrend == "constant":
        X = X - X.mean(axis=1, keepdims=True)
    elif detrend not in (None, "none"):
        raise ValueError(f"Bilinmeyen detrend: {detrend}")
    L = X.shape[1]
    P = np.abs(np.fft.rfft(X, axis=1)) ** 2
    freqs = np.fft.rfftfreq(L, d=1.0)
    return freqs, P


def dominant_frequency(X: np.ndarray, detrend: str = "constant") -> np.ndarray:
    """(N, L, C) → (N, C) [döngü/adım]"""
    freqs, P = power_spectrum(X, detrend)
    k = 1 + np.argmax(P[:, 1:, :], axis=1)      # DC hariç
    out = freqs[k]
    out[P[:, 1:, :].sum(axis=1) <= 0] = 0.0      # sabit pencere → bilgisiz, 0
    return out


def spectral_entropy(X: np.ndarray, detrend: str = "constant") -> np.ndarray:
    """(N, L, C) → (N, C), normalize [0, 1]"""
    _, P = power_spectrum(X, detrend)
    P = P[:, 1:, :]                               # DC hariç
    K = P.shape[1]
    total = P.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, P / total, 0.0)
        logp = np.where(p > 0, np.log2(p), 0.0)
    H = -(p * logp).sum(axis=1)
    return H / np.log2(K) if K > 1 else np.zeros_like(H)
