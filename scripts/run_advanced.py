"""İleri analizler – features.parquet + steps_clean.parquet + folds.csv → results/advanced/

  1  leakage      Sızıntı deneyi: pencere bazlı (sızıntılı) vs denek bazlı (dürüst) CV
  2  stats        Tekrarlı denek bazlı CV, bootstrap %95 GA, permütasyon testi
  3  nonlinear    DFA-α + Sample Entropy eklenince ne değişiyor (eşleştirilmiş tekrarlı CV)
  4  conformal    Denek bazlı çapraz-conformal tahmin kümeleri (hedef kapsama %90)
  5  mondrian     Sınıf koşullu conformal (kapsama garantisi her sınıf için ayrı)
  7  selection    Fold içi öznitelik seçimi (top 15) ve denek düzeyi modeller (lojistik / RF)
  6  hierarchical Önce sağlıklı/hasta, sonra hangi hastalık; düz modelle eşleştirilmiş karşılaştırma + tarama metrikleri

Tümü aynı RF ayarlarıyla (iç içe CV'de fold'ların çoğunda seçilen) çalışır → karşılaştırmalar adil.
Kullanım: python scripts/run_advanced.py [leakage stats nonlinear conformal] [--perms 200]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message="The least populated class")

from gait.evaluation.splits import iter_folds, load_folds  # noqa: E402
from gait.features.build import ID_COLUMNS  # noqa: E402
from gait.features.nonlinear import subject_nonlinear_features  # noqa: E402
from gait.utils import load_config, resolve  # noqa: E402

CFG = load_config()
SEED = CFG["project"]["seed"]
CLASSES = CFG["evaluation"]["class_display_names"]
K = len(CLASSES)
OUT = resolve("results/advanced")
RF_PARAMS = dict(n_estimators=200, min_samples_leaf=5, max_depth=None, max_features="sqrt", class_weight="balanced")


def rf(seed=SEED, n_jobs=2):
    return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **RF_PARAMS)


def load():
    feats = pd.read_parquet(resolve(CFG["features"]["output_file"]))
    cols = [c for c in feats.columns if c not in ID_COLUMNS]
    return feats, cols


def subject_probs(groups, y, proba):
    """Pencere olasılıklarını denek başına ortalar → (subject_ids, y_subj, P_subj)."""
    df = pd.DataFrame(proba, columns=range(K)).assign(g=np.asarray(groups), y=np.asarray(y))
    agg = df.groupby("g", sort=False).mean()
    return agg.index.to_numpy(), agg["y"].to_numpy().astype(int), agg[list(range(K))].to_numpy()


def cv_oof(X, y, groups, splits, seed=SEED):
    """Verilen bölmelerle fold dışı pencere olasılıkları."""
    P = np.zeros((len(y), K))
    for tr, te in splits:
        m = rf(seed).fit(X[tr], y[tr])
        P[te] = m.predict_proba(X[te])
    return P


def sgkf_splits(y, groups, seed, n=5):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def scores(y, P):
    yp = P.argmax(1)
    return accuracy_score(y, yp), f1_score(y, yp, average="macro")


# --------------------------------------------------------------------------- 1. sızıntı
def exp_leakage(feats, cols):
    X, y, g = feats[cols].to_numpy(float), feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    rows = []
    for seed in range(5):
        leaky = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))  # sizinti-deneyi: bilerek sızıntılı
        P = cv_oof(X, y, g, leaky, seed)
        acc, f1 = scores(y, P)
        rows.append(dict(seed=seed, yontem="Pencere bazlı (sızıntılı)", duzey="pencere", accuracy=acc, macro_f1=f1))
        honest = sgkf_splits(y, g, seed)
        P = cv_oof(X, y, g, honest, seed)
        acc, f1 = scores(y, P)
        rows.append(dict(seed=seed, yontem="Denek bazlı (dürüst)", duzey="pencere", accuracy=acc, macro_f1=f1))
        _, ys, Ps = subject_probs(g, y, P)
        acc, f1 = scores(ys, Ps)
        rows.append(dict(seed=seed, yontem="Denek bazlı (dürüst)", duzey="denek", accuracy=acc, macro_f1=f1))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "leakage_runs.csv", index=False)
    summ = df.groupby(["yontem", "duzey"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
    summ.to_csv(OUT / "leakage_summary.csv")
    print(summ.to_string())

    # sızıntı mekanizması: sızıntılı bölmede test penceresinin aynı deneği eğitimde ne sıklıkla var?
    leaky = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))  # sizinti-deneyi: bilerek sızıntılı
    share = np.mean([np.isin(g[te], g[tr]).mean() for tr, te in leaky])
    print(f"Sızıntılı bölmede test pencerelerinin %{100 * share:.0f}'ünün deneği eğitimde de var.")

    lab = ["Pencere bazlı\n(sızıntılı)", "Denek bazlı\n(dürüst, pencere)", "Denek bazlı\n(dürüst, denek)"]
    key = [("Pencere bazlı (sızıntılı)", "pencere"), ("Denek bazlı (dürüst)", "pencere"), ("Denek bazlı (dürüst)", "denek")]
    m = [df[(df.yontem == a) & (df.duzey == b)]["accuracy"].mean() for a, b in key]
    s = [df[(df.yontem == a) & (df.duzey == b)]["accuracy"].std() for a, b in key]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(lab, m, yerr=s, capsize=6, color=["#B8453B", "#0E6E64", "#0E6E64"])
    ax.axhline(0.302, ls="--", color="#5E6E72", lw=1)
    ax.text(-0.42, 0.318, "şans (en sık sınıf) %30", ha="left", fontsize=9, color="#5E6E72",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for b_, v in zip(bars, m):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.03, f"%{100 * v:.0f}", ha="center", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Doğruluk")
    ax.set_title("Aynı veri, aynı model: doğrulama yöntemi sonucu nasıl değiştiriyor?", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "leakage.png", dpi=200)
    plt.close(fig)
    return dict(leaky_acc=m[0], honest_window_acc=m[1], honest_subject_acc=m[2], leak_share=share)


# --------------------------------------------------------------------------- 2. istatistik
def exp_stats(feats, cols, n_perm=200, n_rep=10):
    X, y, g = feats[cols].to_numpy(float), feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    rep = []
    for seed in range(n_rep):
        P = cv_oof(X, y, g, sgkf_splits(y, g, seed), seed)
        _, ys, Ps = subject_probs(g, y, P)
        acc, f1 = scores(ys, Ps)
        rep.append(dict(seed=seed, accuracy=acc, macro_f1=f1))
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / "repeated_cv.csv", index=False)

    # bootstrap: sabit folds.csv ile fold dışı denek tahminleri üzerinden, denekleri yeniden örnekle
    folds = load_folds(resolve(CFG["evaluation"]["paths"]["folds"]), CFG["evaluation"]["n_splits"])
    splits = [(tr, te) for _, tr, te in iter_folds(g, folds)]
    P = cv_oof(X, y, g, splits)
    _, ys, Ps = subject_probs(g, y, P)
    yp = Ps.argmax(1)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(ys), len(ys))
        boot.append((accuracy_score(ys[i], yp[i]), f1_score(ys[i], yp[i], average="macro")))
    boot = np.array(boot)
    ci = np.percentile(boot, [2.5, 97.5], axis=0)

    # permütasyon testi: denek etiketlerini karıştır (sınıf sayıları korunur), aynı CV'yi tekrarla
    subj = pd.DataFrame({"g": g, "y": y}).drop_duplicates("g").set_index("g")["y"]
    obs_acc, obs_f1 = scores(ys, Ps)
    null = []
    t0 = time.time()
    for k in range(n_perm):
        perm = pd.Series(rng.permutation(subj.to_numpy()), index=subj.index)
        yperm = perm.loc[g].to_numpy()
        Pp = cv_oof(X, yperm, g, sgkf_splits(yperm, g, 1000 + k), 1000 + k)
        _, ysp, Psp = subject_probs(g, yperm, Pp)
        null.append(scores(ysp, Psp))
        if k % 50 == 49:
            print(f"  permütasyon {k + 1}/{n_perm} ({time.time() - t0:.0f} s)")
    null = np.array(null)
    p_acc = (1 + (null[:, 0] >= obs_acc).sum()) / (1 + n_perm)
    p_f1 = (1 + (null[:, 1] >= obs_f1).sum()) / (1 + n_perm)
    pd.DataFrame(null, columns=["accuracy", "macro_f1"]).to_csv(OUT / "permutation_null.csv", index=False)

    res = dict(
        repeated_acc_mean=rep.accuracy.mean(), repeated_acc_std=rep.accuracy.std(),
        repeated_f1_mean=rep.macro_f1.mean(), repeated_f1_std=rep.macro_f1.std(),
        repeated_acc_min=rep.accuracy.min(), repeated_acc_max=rep.accuracy.max(),
        fixed_acc=obs_acc, fixed_f1=obs_f1,
        boot_acc_ci=ci[:, 0].tolist(), boot_f1_ci=ci[:, 1].tolist(),
        perm_null_acc_mean=null[:, 0].mean(), perm_null_acc_max=null[:, 0].max(),
        p_acc=p_acc, p_f1=p_f1, n_perm=n_perm,
    )
    print(json.dumps(res, indent=1, default=float))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(null[:, 0], bins=20, color="#B9C3C6", edgecolor="white", label=f"etiketler karıştırılınca ({n_perm} deneme)")
    ax.axvline(obs_acc, color="#0E6E64", lw=3, label=f"gerçek etiketler: %{100 * obs_acc:.0f}")
    ax.set_xlabel("Denek düzeyi doğruluk")
    ax.set_ylabel("Deneme sayısı")
    ax.set_title(f"Permütasyon testi: p = {p_acc:.3f}" + (" (hiçbir karıştırma gerçek sonuca ulaşmadı)" if null[:, 0].max() < obs_acc else ""), fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "permutation.png", dpi=200)
    plt.close(fig)
    return res


# --------------------------------------------------------------------------- 3. doğrusal olmayan
def exp_nonlinear(feats, cols, n_rep=10):
    steps = pd.read_parquet(resolve(CFG["output"]["processed_dir"]) / CFG["output"]["step_table_file"])
    nl = subject_nonlinear_features(steps)
    nl.to_csv(OUT / "nonlinear_by_subject.csv")
    lab = steps.drop_duplicates("subject_id").set_index("subject_id")["label"]
    by_class = nl.join(lab).groupby("label").agg(["median"]).round(3)
    by_class.index = [CLASSES[i] for i in by_class.index]
    print(by_class.to_string())
    by_class.to_csv(OUT / "nonlinear_by_class.csv")

    f2 = feats.join(nl, on="subject_id")
    ncols = cols + list(nl.columns)
    y, g = feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    X1, X2 = f2[cols].to_numpy(float), f2[ncols].to_numpy(float)
    rows, cms = [], {"base": np.zeros((K, K), int), "nl": np.zeros((K, K), int)}
    for seed in range(n_rep):
        sp = sgkf_splits(y, g, seed)                       # AYNI bölmeler → eşleştirilmiş karşılaştırma
        for name, X in (("base", X1), ("nl", X2)):
            P = cv_oof(X, y, g, sp, seed)
            _, ys, Ps = subject_probs(g, y, P)
            acc, f1 = scores(ys, Ps)
            per = f1_score(ys, Ps.argmax(1), average=None, labels=range(K))
            cms[name] += confusion_matrix(ys, Ps.argmax(1), labels=range(K))
            rows.append(dict(seed=seed, model=name, accuracy=acc, macro_f1=f1, **{f"f1_{CLASSES[i]}": per[i] for i in range(K)}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nonlinear_cv.csv", index=False)
    piv = df.pivot(index="seed", columns="model", values="macro_f1")
    diff = piv["nl"] - piv["base"]
    wins = int((diff > 0).sum())
    summ = df.groupby("model").mean(numeric_only=True).drop(columns="seed").round(3)
    print(summ.to_string())
    print(f"Macro-F1 farkı (DFA+SampEn − temel): {diff.mean():+.3f} ± {diff.std():.3f}; {wins}/{n_rep} tekrarda iyileşme")
    pd_hd = {n: int(cms[n][1, 2] + cms[n][2, 1]) for n in cms}
    print("PD↔HD karışması (10 tekrar toplamı):", pd_hd)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, ttl in ((axes[0], "stride_l__dfa_alpha", "DFA-α (sol stride)"), (axes[1], "stride_l__sampen", "Sample Entropy (sol stride)")):
        data = [nl.join(lab).query("label == @i")[key].dropna() for i in range(K)]
        bp = ax.boxplot(data, tick_labels=CLASSES, patch_artist=True, widths=0.55)
        for patch, c in zip(bp["boxes"], ["#4C9A6A", "#C9822B", "#8E5EA2", "#C44E52"]):
            patch.set_facecolor(c)
            patch.set_alpha(.55)
        ax.set_title(ttl)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[0].axhline(1.0, ls=":", color="#5E6E72", lw=1)
    axes[0].axhline(0.5, ls=":", color="#5E6E72", lw=1)
    axes[0].text(4.45, 1.0, "1/f", va="center", fontsize=8, color="#5E6E72")
    axes[0].text(4.45, 0.5, "rastgele", va="center", fontsize=8, color="#5E6E72")
    fig.tight_layout()
    fig.savefig(OUT / "nonlinear_by_class.png", dpi=200)
    plt.close(fig)
    return dict(base=summ.loc["base"].to_dict(), nl=summ.loc["nl"].to_dict(), diff_mean=diff.mean(), diff_std=diff.std(),
                wins=wins, n_rep=n_rep, pd_hd_confusions=pd_hd)


# --------------------------------------------------------------------------- 4. conformal
def exp_conformal(feats, cols, alpha=0.10, n_rep=10):
    """Her dış fold'da: eğitim denekleri üzerinde iç 5-kat CV → fold dışı denek olasılıkları →
    uygunsuzluk skoru s = 1 − p(gerçek sınıf) → q = ⌈(n+1)(1−α)⌉/n kuantili. Tüm eğitimle eğitilen
    model test deneği için {k : 1 − p_k ≤ q} kümesini verir (çapraz-conformal, LAC skoru)."""
    X, y, g = feats[cols].to_numpy(float), feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    recs = []
    for seed in range(n_rep):
        for tr, te in sgkf_splits(y, g, seed):
            inner = sgkf_splits(y[tr], g[tr], seed + 100)
            Pin = np.zeros((len(tr), K))
            for itr, ite in inner:
                Pin[ite] = rf(seed).fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])
            _, ycal, Pcal = subject_probs(g[tr], y[tr], Pin)
            s = 1 - Pcal[np.arange(len(ycal)), ycal]
            n = len(s)
            q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
            Pte = rf(seed).fit(X[tr], y[tr]).predict_proba(X[te])
            sid, yte, Ps = subject_probs(g[te], y[te], Pte)
            for i in range(len(yte)):
                S = [k for k in range(K) if 1 - Ps[i, k] <= q]
                recs.append(dict(seed=seed, subject=sid[i], y=int(yte[i]), pred=int(Ps[i].argmax()), set=S, size=len(S),
                                 covered=int(yte[i]) in S, q=q))
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "conformal_sets.csv", index=False)
    cov = df.covered.mean()
    size = df["size"].mean()
    single = (df["size"] == 1).mean()
    single_acc = df[df["size"] == 1].eval("y == pred").mean()
    by_class = df.groupby("y").agg(kapsama=("covered", "mean"), ort_kume=("size", "mean"))
    by_class.index = [CLASSES[i] for i in by_class.index]
    sets = df[df["size"] == 2]["set"].map(lambda s: " + ".join(CLASSES[k] for k in s)).value_counts().head(5)
    print(f"Hedef kapsama %{100 * (1 - alpha):.0f} → gerçekleşen %{100 * cov:.1f}; ort. küme {size:.2f}; tek etiketli %{100 * single:.0f} (doğruluk %{100 * single_acc:.0f})")
    print(by_class.round(3).to_string())
    print("En sık iki etiketli kümeler:\n", sets.to_string())
    by_class.round(3).to_csv(OUT / "conformal_by_class.csv")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    vc = df["size"].value_counts().reindex(range(0, K + 1), fill_value=0) / len(df)
    ax.bar([str(i) for i in vc.index], vc.values, color=["#B9C3C6", "#0E6E64", "#5B7FD6", "#C9822B", "#B8453B"])
    for i, v in enumerate(vc.values):
        if v > 0:
            ax.text(i, v + 0.01, f"%{100 * v:.0f}", ha="center", fontsize=11)
    ax.set_xlabel("Tahmin kümesindeki hastalık sayısı")
    ax.set_ylabel("Deneklerin oranı")
    ax.set_title(f"Model ne zaman 'emin değilim' diyor? (hedef %90 kapsama, gerçekleşen %{100 * cov:.0f})", fontsize=10.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "conformal_sizes.png", dpi=200)
    plt.close(fig)
    return dict(target=1 - alpha, coverage=cov, mean_size=size, single_share=single, single_acc=single_acc,
                top_pairs=sets.to_dict(), by_class=by_class.round(3).to_dict())


# --------------------------------------------------------------------------- 5. sınıf koşullu conformal
def exp_mondrian(feats, cols, alpha=0.10, n_rep=10):
    """Mondrian (sınıf koşullu) çapraz-conformal: her sınıf için ayrı eşik q_k → kapsama garantisi
    sınıf BAŞINA sağlanır (genel garanti Parkinson'u %81'de bırakmıştı). Bedeli: daha geniş kümeler."""
    X, y, g = feats[cols].to_numpy(float), feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    recs = []
    for seed in range(n_rep):
        for tr, te in sgkf_splits(y, g, seed):
            Pin = np.zeros((len(tr), K))
            for itr, ite in sgkf_splits(y[tr], g[tr], seed + 100):
                Pin[ite] = rf(seed).fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])
            _, ycal, Pcal = subject_probs(g[tr], y[tr], Pin)
            q = np.ones(K)
            for k in range(K):
                s = 1 - Pcal[ycal == k, k]
                n = len(s)
                if n:
                    lvl = np.ceil((n + 1) * (1 - alpha)) / n
                    q[k] = 1.0 if lvl > 1 else np.quantile(s, lvl, method="higher")
            Pte = rf(seed).fit(X[tr], y[tr]).predict_proba(X[te])
            sid, yte, Ps = subject_probs(g[te], y[te], Pte)
            for i in range(len(yte)):
                S = [k for k in range(K) if 1 - Ps[i, k] <= q[k]]
                recs.append(dict(seed=seed, subject=sid[i], y=int(yte[i]), size=len(S), covered=int(yte[i]) in S))
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "mondrian_sets.csv", index=False)
    by = df.groupby("y").agg(kapsama=("covered", "mean"), ort_kume=("size", "mean"))
    by.index = [CLASSES[i] for i in by.index]
    print(f"Mondrian: genel kapsama %{100 * df.covered.mean():.1f}, ort. küme {df['size'].mean():.2f}, tek etiketli %{100 * (df['size'] == 1).mean():.0f}")
    print(by.round(3).to_string())
    return dict(coverage=df.covered.mean(), mean_size=df["size"].mean(), single_share=(df["size"] == 1).mean(),
                by_class=by.round(3).to_dict())


# --------------------------------------------------------------------------- 6. hiyerarşik model
def exp_hierarchical(feats, cols, n_rep=10):
    """1. aşama: sağlıklı mı, hasta mı? 2. aşama (yalnızca hasta pencerelerle eğitilir): hangi hastalık?
    P(Kontrol) = p1(sağlıklı);  P(hastalık k) = p1(hasta) · p2(k).  Düz 4 sınıflı RF ile AYNI bölmelerde karşılaştırılır."""
    from sklearn.metrics import roc_auc_score
    X, y, g = feats[cols].to_numpy(float), feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    rows, screen = [], []
    for seed in range(n_rep):
        sp = sgkf_splits(y, g, seed)
        Pflat = cv_oof(X, y, g, sp, seed)
        Ph = np.zeros((len(y), K))
        for tr, te in sp:
            yb = (y[tr] > 0).astype(int)
            m1 = rf(seed).fit(X[tr], yb)
            p1 = m1.predict_proba(X[te])[:, 1]
            dis = tr[y[tr] > 0]
            m2 = rf(seed).fit(X[dis], y[dis])
            p2 = np.zeros((len(te), K - 1))
            p2[:, m2.classes_ - 1] = m2.predict_proba(X[te])
            Ph[te, 0] = 1 - p1
            Ph[te, 1:] = p1[:, None] * p2
        for name, P in (("düz", Pflat), ("hiyerarşik", Ph)):
            _, ys, Ps = subject_probs(g, y, P)
            acc, f1 = scores(ys, Ps)
            rows.append(dict(seed=seed, model=name, accuracy=acc, macro_f1=f1))
        # tarama (sağlıklı vs hasta) performansı – hiyerarşik modelin 1. aşaması
        _, ys, Ps = subject_probs(g, y, Ph)
        sick = (ys > 0).astype(int)
        p_sick = 1 - Ps[:, 0]
        pred = (p_sick >= 0.5).astype(int)
        screen.append(dict(seed=seed, auc=roc_auc_score(sick, p_sick),
                           sensitivity=(pred[sick == 1] == 1).mean(), specificity=(pred[sick == 0] == 0).mean()))
    df, sc = pd.DataFrame(rows), pd.DataFrame(screen)
    df.to_csv(OUT / "hierarchical_cv.csv", index=False)
    sc.to_csv(OUT / "screening_cv.csv", index=False)
    piv = df.pivot(index="seed", columns="model", values="macro_f1")
    diff = piv["hiyerarşik"] - piv["düz"]
    summ = df.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
    print(summ.to_string())
    print(f"ΔMacro-F1 (hiyerarşik − düz): {diff.mean():+.3f} ± {diff.std():.3f}; {(diff > 0).sum()}/{n_rep} tekrarda iyileşme")
    print("Tarama (sağlıklı vs herhangi bir hastalık):", sc.mean(numeric_only=True).drop("seed").round(3).to_dict())
    return dict(flat=df[df.model == "düz"][["accuracy", "macro_f1"]].mean().to_dict(),
                hier=df[df.model == "hiyerarşik"][["accuracy", "macro_f1"]].mean().to_dict(),
                diff_mean=diff.mean(), diff_std=diff.std(), wins=int((diff > 0).sum()), n_rep=n_rep,
                screening=sc.mean(numeric_only=True).drop("seed").to_dict(),
                screening_std=sc.std(numeric_only=True).drop("seed").to_dict())


# --------------------------------------------------------------------------- 7. öznitelik seçimi ve denek düzeyi model
def exp_selection(feats, cols, n_rep=10, top_k=15):
    """(a) temel RF, (b) fold İÇİNDE RF önemine göre en iyi top_k öznitelik (SelectFromModel, yalnızca eğitime fit),
    (c) denek düzeyi: pencere özniteliklerinin denek ortancası + DFA/SampEn → lojistik regresyon ve RF.
    Hepsi aynı denek bölmeleri üzerinde, eşleştirilmiş karşılaştırma."""
    from sklearn.feature_selection import SelectFromModel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, g = feats[cols].to_numpy(float), feats["label"].to_numpy(int), feats["subject_id"].to_numpy(str)
    steps = pd.read_parquet(resolve(CFG["output"]["processed_dir"]) / CFG["output"]["step_table_file"])
    nl = subject_nonlinear_features(steps)
    subj = feats.groupby("subject_id")[cols].median().join(nl)
    ys_all = feats.groupby("subject_id")["label"].first().loc[subj.index].to_numpy(int)
    Xs_all = subj.to_numpy(float)
    sid_all = subj.index.to_numpy(str)
    rows = []
    for seed in range(n_rep):
        sp = sgkf_splits(y, g, seed)
        # (a) temel ve (b) fold içi seçim – pencere düzeyi
        Pa, Pb = np.zeros((len(y), K)), np.zeros((len(y), K))
        for tr, te in sp:
            Pa[te] = rf(seed).fit(X[tr], y[tr]).predict_proba(X[te])
            sel = make_pipeline(SelectFromModel(rf(seed), max_features=top_k, threshold=-np.inf), rf(seed))
            Pb[te] = sel.fit(X[tr], y[tr]).predict_proba(X[te])
        for name, P in (("a_temel", Pa), ("b_fold_ici_secim", Pb)):
            _, ys, Ps = subject_probs(g, y, P)
            rows.append(dict(seed=seed, model=name, **dict(zip(("accuracy", "macro_f1"), scores(ys, Ps)))))
        # (c) denek düzeyi – AYNI denek bölmeleri
        for name, mk in (("c_denek_lojistik", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))),
                         ("c_denek_rf", lambda s=seed: rf(s))):
            Pc = np.zeros((len(ys_all), K))
            for tr, te in sp:
                trs, tes = np.isin(sid_all, np.unique(g[tr])), np.isin(sid_all, np.unique(g[te]))
                m = mk().fit(Xs_all[trs], ys_all[trs])
                Pc[tes] = m.predict_proba(Xs_all[tes])
            rows.append(dict(seed=seed, model=name, **dict(zip(("accuracy", "macro_f1"), scores(ys_all, Pc)))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "selection_cv.csv", index=False)
    piv = df.pivot(index="seed", columns="model", values="macro_f1")
    out = {}
    for m in piv.columns:
        d = piv[m] - piv["a_temel"]
        out[m] = dict(macro_f1=piv[m].mean(), sd=piv[m].std(), diff=d.mean(), diff_sd=d.std(), wins=int((d > 0).sum()),
                      accuracy=df[df.model == m].accuracy.mean())
    print(pd.DataFrame(out).T.round(3).to_string())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["leakage", "stats", "nonlinear", "conformal"])
    ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    feats, cols = load()
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for w in a.which:
        t = time.time()
        print(f"\n=== {w} ===")
        if w == "leakage":
            summary[w] = exp_leakage(feats, cols)
        elif w == "stats":
            summary[w] = exp_stats(feats, cols, n_perm=a.perms)
        elif w == "nonlinear":
            summary[w] = exp_nonlinear(feats, cols)
        elif w == "conformal":
            summary[w] = exp_conformal(feats, cols)
        elif w == "mondrian":
            summary[w] = exp_mondrian(feats, cols)
        elif w == "hierarchical":
            summary[w] = exp_hierarchical(feats, cols)
        elif w == "selection":
            summary[w] = exp_selection(feats, cols)
        print(f"({time.time() - t:.0f} s)")
        summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
