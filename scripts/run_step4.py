"""Adım 4 (K4): windows.npz + folds.csv → LSTM CV sonuçları + SHAP grafikleri.

Kurulum: pip install -e ".[dl,ml]"   Kullanım: python scripts/run_step4.py [--skip-lstm]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gait.evaluation.metrics import (  # noqa: E402
    evaluate_cv,
    plot_confusion_matrix,
    plot_roc_curves,
    pooled_predictions,
    save_metrics_csv,
)
from gait.evaluation.splits import iter_folds, load_folds  # noqa: E402
from gait.utils import load_config, resolve  # noqa: E402


def plot_histories(histories: list[dict], path: Path, dpi: int) -> None:
    """Fold başına eğitim/doğrulama kaybı – aşırı öğrenmeyi görünür kılar."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for h in histories:
        axes[0].plot(h["loss"], color="#4C72B0", alpha=0.6)
        axes[0].plot(h["val_loss"], color="#DD8452", alpha=0.6)
        axes[1].plot(h["accuracy"], color="#4C72B0", alpha=0.6)
        axes[1].plot(h["val_accuracy"], color="#DD8452", alpha=0.6)
    for ax, t in zip(axes, ("Kayıp", "Doğruluk (pencere)")):
        ax.set_title(t)
        ax.set_xlabel("epoch")
        ax.plot([], [], color="#4C72B0", label="eğitim")
        ax.plot([], [], color="#DD8452", label="doğrulama (ayrı denekler)")
        ax.legend(fontsize=8)
    fig.suptitle("LSTM eğitim eğrileri – 5 fold")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def run_lstm(w: dict, folds: pd.DataFrame, cfg: dict) -> None:
    from gait.models.lstm import run_cv
    ev = cfg["evaluation"]
    hist: list[dict] = []
    preds = run_cv(w, folds, cfg, history_out=hist)
    pdir, fdir = resolve(ev["paths"]["predictions_dir"]), resolve(ev["paths"]["figures_dir"])
    pdir.mkdir(parents=True, exist_ok=True)
    preds.to_csv(pdir / "predictions_lstm.csv", index=False)
    (pdir / "history_lstm.json").write_text(json.dumps(hist))
    m = pd.concat([evaluate_cv(preds, "lstm", len(ev["classes"]), lv) for lv in ("window", "subject")])
    save_metrics_csv(m, resolve(ev["paths"]["metrics_dir"]), "lstm")
    print(m.groupby("level")[["accuracy", "macro_f1", "roc_auc"]].mean().round(3).assign(model="lstm"))
    print("durma epoch'ları:", [len(h["loss"]) for h in hist])
    f = ev["figures"]
    plot_histories(hist, fdir / "lstm_training_curves.png", f["dpi"])
    disp = ev["class_display_names"]
    for lv in ("subject", "window"):
        y, yp, p = pooled_predictions(preds, len(disp), lv)
        plot_confusion_matrix(y, yp, disp, normalize=f["confusion_normalize"], title=f"LSTM – {lv} düzeyi",
                              path=fdir / f"confusion_lstm_{lv}.png", dpi=f["dpi"], figsize=f["figsize"])
        plot_roc_curves(y, p, disp, title=f"LSTM – {lv} düzeyi ROC", path=fdir / f"roc_lstm_{lv}.png",
                        dpi=f["dpi"], figsize=f["figsize"])


def shap_rf(feats: pd.DataFrame, folds: pd.DataFrame, cfg: dict) -> None:
    """Fold dışı (out-of-fold) SHAP: her pencere, kendisini görmemiş fold modeliyle açıklanır."""
    from gait.explain.shap_utils import plot_summary, shap_values_tree
    from gait.models.classical import build_pipeline, feature_columns

    ev = cfg["evaluation"]
    best = json.loads((resolve(ev["paths"]["predictions_dir"]) / "best_params_rf.json").read_text())
    cols = feature_columns(feats)
    X, y = feats[cols].to_numpy(float), feats["label"].to_numpy()
    sv = np.zeros((len(feats), len(cols), len(ev["classes"])))
    for k, tr, te in iter_folds(feats["subject_id"], folds):
        bp = {f"clf__{a}": v for a, v in best[k].items() if a not in ("fold", "inner_score")}
        pipe = build_pipeline("rf", cfg["classical"], cfg["project"]["seed"]).set_params(**bp).fit(X[tr], y[tr])
        sv[te] = shap_values_tree(pipe, feats.iloc[te][cols])
    fdir = resolve(ev["paths"]["figures_dir"]) / "shap_rf"
    plot_summary(sv, feats[cols], ev["class_display_names"], fdir, cfg["shap"]["max_display"])
    imp = pd.DataFrame(np.abs(sv).mean(0), index=cols, columns=ev["class_display_names"])
    imp["toplam"] = imp.sum(1)
    imp.sort_values("toplam", ascending=False).to_csv(resolve(ev["paths"]["tables_dir"]) / "shap_rf_mean_abs.csv")
    print("RF SHAP ilk 10:\n", imp.sort_values("toplam", ascending=False).head(10).round(4).to_string())


def shap_lstm(w: dict, folds: pd.DataFrame, cfg: dict) -> None:
    """LSTM kanal önemi (GradientExplainer), son fold'da: arka plan eğitim, açıklanan test pencereleri."""
    import shap
    import tensorflow as tf

    from gait.models.lstm import ChannelScaler, build_lstm, class_weights, subject_validation_split

    ev, lcfg = cfg["evaluation"], cfg["lstm"]
    seed, nc = cfg["project"]["seed"], len(ev["classes"])
    X, y = np.asarray(w[lcfg["input"]], float), np.asarray(w["y"])
    groups = np.asarray(w["groups"]).astype(str)
    k, tr, te = list(iter_folds(groups, folds))[0]
    tf.keras.utils.set_random_seed(seed + k)
    itr, iva = subject_validation_split(groups[tr], y[tr], lcfg["validation_subject_fraction"], seed + k)
    sc = ChannelScaler().fit(X[tr[itr]])
    model = build_lstm(X.shape[1:], nc, lcfg)
    model.fit(sc.transform(X[tr[itr]]), y[tr[itr]], validation_data=(sc.transform(X[tr[iva]]), y[tr[iva]]),
              epochs=lcfg["epochs"], batch_size=lcfg["batch_size"], class_weight=class_weights(y[tr[itr]], nc),
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=lcfg["early_stopping_patience"],
                                                          restore_best_weights=True)], verbose=0)
    rng = np.random.default_rng(seed)
    bg = sc.transform(X[rng.choice(tr[itr], size=min(cfg["shap"]["background_size"], len(itr)), replace=False)])
    expl = shap.GradientExplainer(model, bg)
    sv = expl.shap_values(sc.transform(X[te]))
    sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)          # (N, L, C, K)
    chan = np.abs(sv).mean(axis=(0, 1))                                          # (C, K)
    channels = list(w["channels"])
    order = np.argsort(chan.sum(1))
    fig, ax = plt.subplots(figsize=(7, 5))
    left = np.zeros(len(channels))
    for ci, cname in enumerate(ev["class_display_names"]):
        ax.barh(np.array(channels)[order], chan[order, ci], left=left, label=cname)
        left += chan[order, ci]
    ax.set_xlabel("ortalama |SHAP| (zaman adımları üzerinden)")
    ax.set_title(f"LSTM kanal önemi – fold {k} test denekleri")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(resolve(ev["paths"]["figures_dir"]) / "shap_lstm_channels.png", dpi=ev["figures"]["dpi"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lstm", action="store_true", help="yalnızca SHAP grafiklerini üret")
    args = ap.parse_args()
    cfg = load_config()
    ev, out = cfg["evaluation"], cfg["output"]
    proc = resolve(out["processed_dir"])
    w = dict(np.load(proc / out["windows_file"]))
    w["window_idx"] = pd.read_csv(proc / out["windows_meta_file"])["window_idx"].to_numpy()
    folds = load_folds(resolve(ev["paths"]["folds"]), ev["n_splits"])
    if not args.skip_lstm:
        run_lstm(w, folds, cfg)
    shap_rf(pd.read_parquet(resolve(cfg["features"]["output_file"])), folds, cfg)
    try:
        shap_lstm(w, folds, cfg)
    except Exception as e:  # SHAP/TF sürüm uyumsuzluğu demo'yu engellemesin
        print(f"LSTM SHAP atlandı: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
