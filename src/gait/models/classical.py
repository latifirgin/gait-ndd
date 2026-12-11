"""K3 – Klasik modeller: Random Forest (öncelikli), SVM, KNN.

Kurallar
--------
* Bölme yalnızca folds.csv ile (gait.evaluation.splits.iter_folds).
* StandardScaler ve (varsa) özellik seçimi Pipeline İÇİNDE → yalnızca eğitim fold'una fit.
* Hiperparametre araması iç CV ile: GridSearchCV(cv=get_inner_cv(...)).fit(..., groups=...)
  ``groups`` verilmezse iç CV pencere bazlı bölünür → sızıntı.
* Sınıf dengesizliği: class_weight='balanced' (RF, SVM); KNN'de yok → yorumla.
* SVM'de olasılık için probability=True (Platt ölçekleme, iç 5-katlı CV yapar; yavaş).

Çıktılar: results/predictions/predictions_<model>.csv, results/metrics/metrics_<model>.csv,
results/figures/rf_feature_importance.png, results/models/<model>.joblib (commit edilmez)
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gait.evaluation.metrics import make_predictions_frame
from gait.evaluation.splits import get_inner_cv, iter_folds
from gait.features.build import ID_COLUMNS

MODEL_NAMES = ("rf", "svm", "knn")


def build_pipeline(name: str, ccfg: Mapping[str, Any], seed: int) -> Pipeline:
    """Pipeline([('scaler', StandardScaler()), ('clf', <model>)])

    'scaler' adımı ilk sırada olmalı (sözleşme testi denetler). RF ölçeklemeye ihtiyaç
    duymaz ama tek tip Pipeline K5'in predict() kodunu basitleştirir.
    """
    cw = ccfg.get("class_weight", "balanced")
    if name == "rf":
        clf = RandomForestClassifier(class_weight=cw, random_state=seed, n_jobs=-1)
    elif name == "svm":
        clf = SVC(class_weight=cw, probability=True, random_state=seed)
    elif name == "knn":
        clf = KNeighborsClassifier()          # class_weight desteklemez
    else:
        raise ValueError(f"Bilinmeyen model: {name} (seçenekler: {MODEL_NAMES})")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def param_grid(name: str, ccfg: Mapping[str, Any]) -> dict[str, list]:
    """config.classical.models.<name> → {'clf__<param>': [...]}"""
    grid = ccfg["models"][name]
    return {f"clf__{k}": list(v) for k, v in grid.items()}


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c not in ID_COLUMNS]


def run_cv(
    features: pd.DataFrame, folds: pd.DataFrame, name: str, cfg: Mapping[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Dış CV döngüsü.

    Döndürür:
      predictions : gait.evaluation.metrics.make_predictions_frame çıktılarının birleşimi
                    (her pencere tam bir kez, kendi test fold'unda)
      best_params : fold başına seçilen hiperparametreler (rapor için)
    """
    seed = cfg["project"]["seed"]
    ev, ccfg = cfg["evaluation"], cfg["classical"]
    cols = feature_columns(features)
    X = features[cols].to_numpy(dtype=float)
    y = features["label"].to_numpy(dtype=np.int64)
    groups = features["subject_id"].astype(str).to_numpy()
    widx = features["window_idx"].to_numpy()
    preds, best_params = [], []
    for k, tr, te in iter_folds(groups, folds):                 # sızıntı denetimi içeride
        search = GridSearchCV(build_pipeline(name, ccfg, seed), param_grid(name, ccfg),
                              cv=get_inner_cv(ev["inner_n_splits"], ev["seed"]),
                              scoring=ccfg.get("scoring", "f1_macro"), n_jobs=-1, refit=True)
        search.fit(X[tr], y[tr], groups=groups[tr])            # groups ZORUNLU: iç CV de denek bazlı
        proba = search.predict_proba(X[te])
        preds.append(make_predictions_frame(groups[te], widx[te], k, y[te], proba))
        best_params.append({"fold": k, "inner_score": float(search.best_score_),
                            **{p.replace("clf__", ""): v for p, v in search.best_params_.items()}})
    return pd.concat(preds, ignore_index=True), best_params


def fit_final_model(features: pd.DataFrame, name: str, best_params: Mapping[str, Any],
                    cfg: Mapping[str, Any]) -> Pipeline:
    """Demo için TÜM veriyle eğitilen nihai model (CV skoru bundan raporlanmaz!)."""
    pipe = build_pipeline(name, cfg["classical"], cfg["project"]["seed"])
    params = {f"clf__{k}": v for k, v in best_params.items() if k not in ("fold", "inner_score")}
    pipe.set_params(**params)
    cols = feature_columns(features)
    pipe.fit(features[cols].to_numpy(dtype=float), features["label"].to_numpy(dtype=np.int64))
    pipe.feature_names_ = cols               # predict() aynı sütun sırasını kullanır
    return pipe


def consensus_params(best_params: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold'larda en sık seçilen hiperparametre kombinasyonu (eşitlikte iç skoru yüksek olan)."""
    keyed: dict[str, list[dict[str, Any]]] = {}
    for bp in best_params:
        p = {k: v for k, v in bp.items() if k not in ("fold", "inner_score")}
        keyed.setdefault(repr(sorted(p.items(), key=str)), []).append(bp)
    best = max(keyed.values(), key=lambda g: (len(g), np.mean([b["inner_score"] for b in g])))
    return {k: v for k, v in best[0].items() if k not in ("fold", "inner_score")}


def feature_importance(pipe: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    """RF Gini önemleri → DataFrame[feature, importance] azalan sırada.

    Not: Gini önemi korelasyonlu özelliklerde yanlıdır; sklearn.inspection.permutation_importance
    ile (test fold'unda) karşılaştırmak rapora değer katar.
    """
    imp = pipe.named_steps["clf"].feature_importances_
    return (pd.DataFrame({"feature": feature_names, "importance": imp})
            .sort_values("importance", ascending=False, ignore_index=True))
