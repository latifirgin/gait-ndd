"""Adım 3 (K3): features.parquet + folds.csv → RF/SVM/KNN CV sonuçları.

Kullanım: python scripts/run_step3.py [--models rf svm knn]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", message="The least populated class")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gait.evaluation.metrics import evaluate_cv, save_metrics_csv  # noqa: E402
from gait.evaluation.splits import load_folds  # noqa: E402
from gait.features.build import validate_feature_table  # noqa: E402
from gait.models.classical import (  # noqa: E402
    MODEL_NAMES,
    consensus_params,
    feature_columns,
    feature_importance,
    fit_final_model,
    run_cv,
)
from gait.utils import load_config, resolve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    args = ap.parse_args()
    cfg = load_config()
    ev = cfg["evaluation"]
    # GAIT_FEATURES ile geçici tablo (features_dev.parquet) kullanılabilir
    feats = pd.read_parquet(resolve(os.environ.get("GAIT_FEATURES", cfg["features"]["output_file"])))
    validate_feature_table(feats)
    folds = load_folds(resolve(ev["paths"]["folds"]), ev["n_splits"])
    n_classes = len(ev["classes"])
    for name in args.models:
        preds, best = run_cv(feats, folds, name, cfg)
        pdir = resolve(ev["paths"]["predictions_dir"])
        pdir.mkdir(parents=True, exist_ok=True)
        preds.to_csv(pdir / f"predictions_{name}.csv", index=False)
        (pdir / f"best_params_{name}.json").write_text(json.dumps(best, indent=2, default=str))
        m = pd.concat([evaluate_cv(preds, name, n_classes, lv) for lv in ("window", "subject")])
        save_metrics_csv(m, resolve(ev["paths"]["metrics_dir"]), name)
        print(m.groupby("level")[["accuracy", "macro_f1", "roc_auc"]].mean().round(3).assign(model=name))
        save_figures(preds, name, cfg)
        if name == "rf":
            save_rf_outputs(feats, folds, best, cfg)


def save_figures(preds, name, cfg) -> None:
    """Denek düzeyi (birincil) karmaşıklık matrisi + ROC; tüm fold'ların test tahminleri birleşik."""
    from gait.evaluation.metrics import plot_confusion_matrix, plot_roc_curves, pooled_predictions
    ev = cfg["evaluation"]
    f = ev["figures"]
    fdir = resolve(ev["paths"]["figures_dir"])
    disp = ev["class_display_names"]
    for lv in ("subject", "window"):
        y, yp, p = pooled_predictions(preds, len(disp), lv)
        plot_confusion_matrix(y, yp, disp, normalize=f["confusion_normalize"],
                              title=f"{name.upper()} – {lv} düzeyi", path=fdir / f"confusion_{name}_{lv}.{f['format']}",
                              dpi=f["dpi"], figsize=f["figsize"])
        plot_roc_curves(y, p, disp, title=f"{name.upper()} – {lv} düzeyi ROC",
                        path=fdir / f"roc_{name}_{lv}.{f['format']}", dpi=f["dpi"], figsize=f["figsize"])


def save_rf_outputs(feats, folds, best, cfg) -> None:
    """Nihai RF (demo için) + Gini ve permütasyon önemi grafiği."""
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.inspection import permutation_importance

    from gait.evaluation.splits import iter_folds
    from gait.models.classical import build_pipeline

    ev = cfg["evaluation"]
    params = consensus_params(best)
    model = fit_final_model(feats, "rf", params, cfg)
    mdir = resolve(cfg["classical"]["model_dir"])
    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, mdir / "rf.joblib")
    print(f"Nihai RF → {mdir / 'rf.joblib'}  parametreler={params}")

    cols = feature_columns(feats)
    gini = feature_importance(model, cols)
    # Permütasyon önemi: her fold'un TEST kısmında, o fold'un eğitim verisiyle eğitilmiş modelle
    X = feats[cols].to_numpy(float)
    y = feats["label"].to_numpy()
    perm = np.zeros(len(cols))
    for k, tr, te in iter_folds(feats["subject_id"], folds):
        bp = {kk: v for kk, v in best[k].items() if kk not in ("fold", "inner_score")}
        pipe = build_pipeline("rf", cfg["classical"], cfg["project"]["seed"]).set_params(
            **{f"clf__{kk}": v for kk, v in bp.items()})
        pipe.fit(X[tr], y[tr])
        r = permutation_importance(pipe, X[te], y[te], scoring="f1_macro", n_repeats=10,
                                   random_state=cfg["project"]["seed"], n_jobs=-1)
        perm += r.importances_mean / len(best)
    imp = gini.set_index("feature").join(pd.Series(perm, index=cols, name="permutation"))
    tdir = resolve(ev["paths"]["tables_dir"])
    tdir.mkdir(parents=True, exist_ok=True)
    imp.to_csv(tdir / "rf_feature_importance.csv")

    top = 15
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, col, title in [(axes[0], "importance", "Gini önemi (nihai model)"),
                           (axes[1], "permutation", "Permütasyon önemi (test fold'ları, ΔMacro-F1)")]:
        t = imp[col].sort_values(ascending=False).head(top)[::-1]
        ax.barh(t.index, t.values, color="#4C72B0")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fdir = resolve(ev["paths"]["figures_dir"])
    fdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fdir / "rf_feature_importance.png", dpi=ev["figures"]["dpi"])
    plt.close(fig)
    print(imp.sort_values("permutation", ascending=False).head(10).round(4).to_string())


if __name__ == "__main__":
    main()
