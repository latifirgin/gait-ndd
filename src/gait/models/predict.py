"""K3 (+K4) → K5 arayüzü: tek bir kaydın tahmini.

SÖZLEŞME
--------
predict(steps: pd.DataFrame) -> dict:
  {
    "label": str,                         # sınıf adı, örn. "hunt"
    "proba": dict[str, float],            # 4 sınıf, toplamı 1 (denek düzeyi = pencere ortalaması)
    "shap": pd.DataFrame,                 # sütunlar: feature, shap ; |shap| azalan, en fazla k satır
    "n_windows": int,
  }
``steps``: tek deneğin ham .ts tablosu (gait.data.loader.parse_ts çıktısı).
İç akış: clean_subject → filter → make_windows → extract_features → model.predict_proba
→ ortalama → argmax → SHAP (tahmin edilen sınıf için, pencere ortalaması).
Model dosyası: results/models/rf.joblib (fit_final_model ile üretilir).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

RESULT_KEYS = ("label", "proba", "shap", "n_windows")


def load_model(path: str | Path):
    import joblib
    return joblib.load(path)


def predict(steps: pd.DataFrame, model: Any = None, cfg: dict | None = None, top_k: int = 10) -> dict:
    import numpy as np

    from gait.explain.shap_utils import shap_values_tree, top_features
    from gait.features.build import extract_features
    from gait.preprocessing.cleaning import clean_subject
    from gait.preprocessing.filtering import filter_subjects
    from gait.preprocessing.windowing import make_windows
    from gait.utils import class_names, load_config, resolve

    cfg = cfg or load_config()
    if model is None:
        model = load_model(resolve(cfg["classical"]["model_dir"]) / "rf.joblib")
    d, pre, win, fcfg = cfg["data"], cfg["preprocessing"], cfg["windowing"], cfg["features"]
    channels = d["channels"]
    body = steps[[d["time_column"], *channels]].reset_index(drop=True)
    clean, _ = clean_subject(body, pre, d["time_column"], channels)     # SensorFailure yukarı fırlar
    clean.insert(0, "label", -1)
    clean.insert(0, "subject_id", "input")
    filt = filter_subjects(clean, channels, pre["filter"]["order"], pre["filter"]["cutoff"])
    w = make_windows(clean, filt, channels, d["time_column"], win["length"], win["overlap"])
    X = w[fcfg["input"]]
    if len(X) == 0:
        raise ValueError(f"Kayıt çok kısa: en az {win['length']} geçerli adım gerekli.")
    feats = extract_features(X, channels, fcfg)
    cols = getattr(model, "feature_names_", list(feats.columns))
    feats = feats[cols]
    proba_w = model.predict_proba(feats.to_numpy(dtype=float))
    proba = proba_w.mean(axis=0)
    names = class_names(cfg)
    k = int(np.argmax(proba))
    sv = shap_values_tree(model, feats)                                   # (N, F, K)
    shap_df = top_features(sv.mean(axis=0), cols, k, top_k)
    return {"label": names[k], "proba": {n: float(p) for n, p in zip(names, proba)},
            "shap": shap_df, "n_windows": int(len(X))}
