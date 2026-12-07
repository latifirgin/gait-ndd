"""K4 – LSTM (TensorFlow/Keras). Kurulum: pip install -e ".[dl]"

Girdi: windows.npz → X_filt (N, 32, 12) (config.lstm.input), y, groups.

Kurallar
--------
* Dış bölme folds.csv (iter_folds). Erken durdurma için doğrulama kümesi eğitim fold'undan
  DENEK bazında ayrılır (config.lstm.validation_subject_fraction) – pencere bazında değil!
* Kanal normalizasyonu (z-skor) yalnızca eğitim fold'u istatistikleriyle: μ_c, σ_c
  eğitim pencerelerinin (N_tr·L) örnekleri üzerinden; test aynı μ, σ ile dönüştürülür.
* Sınıf ağırlıkları: w_k = N / (K · N_k) (eğitim fold'undan).
* Çıktı katmanı softmax → predict_proba eşdeğeri; predictions_lstm.csv sözleşmesi K3 ile aynı.
* 64 denekte LSTM'in RF'yi geçmesi beklenmez; adil kıyas ve dürüst raporlama hedef.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


class ChannelScaler:
    """Eğitim fold'unda fit edilen kanal bazlı z-skor ölçekleyici (N, L, C)."""

    def fit(self, X: np.ndarray) -> ChannelScaler:
        flat = np.asarray(X, dtype=float).reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        sd = flat.std(axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=float) - self.mean_) / self.scale_).astype("float32")


def subject_validation_split(groups_train: np.ndarray, y_train: np.ndarray, fraction: float,
                             seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Eğitim fold'u içinde denek bazlı (katmanlı) train/val indeksleri."""
    g = np.asarray(groups_train).astype(str)
    y = np.asarray(y_train)
    subj = pd.DataFrame({"g": g, "y": y}).drop_duplicates("g")
    rng = np.random.default_rng(seed)
    val_subjects: list[str] = []
    for _, part in subj.groupby("y"):                # her sınıftan oransal, en az 1 denek
        names = part["g"].to_numpy()
        n_val = max(1, int(round(fraction * len(names)))) if len(names) > 1 else 0
        val_subjects.extend(rng.choice(names, size=n_val, replace=False).tolist())
    is_val = np.isin(g, val_subjects)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def class_weights(y: np.ndarray, n_classes: int) -> dict[int, float]:
    """w_k = N / (K · N_k)"""
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes)
    return {k: (len(y) / (n_classes * c) if c > 0 else 0.0) for k, c in enumerate(counts)}


def build_lstm(input_shape: tuple[int, int], n_classes: int, lcfg: Mapping[str, Any]):
    """Keras modeli: LSTM(units[0], return_sequences=True) → Dropout → LSTM(units[1]) →
    Dropout → Dense(n_classes, softmax). Kayıp: sparse_categorical_crossentropy."""
    import tensorflow as tf
    u1, u2 = lcfg["units"]
    model = tf.keras.Sequential([
        tf.keras.Input(shape=input_shape),
        tf.keras.layers.LSTM(u1, return_sequences=True),
        tf.keras.layers.Dropout(lcfg["dropout"]),
        tf.keras.layers.LSTM(u2),
        tf.keras.layers.Dropout(lcfg["dropout"]),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lcfg["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def run_cv(windows: Mapping[str, np.ndarray], folds: pd.DataFrame, cfg: Mapping[str, Any],
           history_out: list | None = None) -> pd.DataFrame:
    """predictions_lstm.csv içeriğini döndürür (make_predictions_frame şeması).

    ``history_out`` verilirse fold başına Keras eğitim geçmişi (loss/val_loss…) eklenir.
    """
    import tensorflow as tf

    from gait.evaluation.metrics import make_predictions_frame
    from gait.evaluation.splits import iter_folds

    lcfg, ev = cfg["lstm"], cfg["evaluation"]
    seed = cfg["project"]["seed"]
    n_classes = len(ev["classes"])
    X = np.asarray(windows[lcfg["input"]], dtype=float)
    y = np.asarray(windows["y"], dtype=np.int64)
    groups = np.asarray(windows["groups"]).astype(str)
    widx = np.asarray(windows["window_idx"]) if "window_idx" in windows else np.arange(len(y))
    preds = []
    for k, tr, te in iter_folds(groups, folds):
        tf.keras.utils.set_random_seed(seed + k)
        itr, iva = subject_validation_split(groups[tr], y[tr], lcfg["validation_subject_fraction"], seed + k)
        tr_fit, tr_val = tr[itr], tr[iva]
        sc = ChannelScaler().fit(X[tr_fit])                       # yalnızca eğitim (val hariç) istatistikleri
        model = build_lstm(X.shape[1:], n_classes, lcfg)
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=lcfg["early_stopping_patience"],
                                              restore_best_weights=True)
        h = model.fit(sc.transform(X[tr_fit]), y[tr_fit],
                      validation_data=(sc.transform(X[tr_val]), y[tr_val]),
                      epochs=lcfg["epochs"], batch_size=lcfg["batch_size"],
                      class_weight=class_weights(y[tr_fit], n_classes), callbacks=[es], verbose=0)
        if history_out is not None:
            history_out.append({"fold": k, **{m: list(map(float, v)) for m, v in h.history.items()}})
        proba = model.predict(sc.transform(X[te]), verbose=0).astype(float)
        proba = proba / proba.sum(axis=1, keepdims=True)
        preds.append(make_predictions_frame(groups[te], widx[te], k, y[te], proba))
        tf.keras.backend.clear_session()
    return pd.concat(preds, ignore_index=True)
