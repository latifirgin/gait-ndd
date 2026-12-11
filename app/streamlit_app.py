"""K5 – Klinik karar destek demosu.

Çalıştır:  pip install -e ".[app,ml]"  &&  streamlit run app/streamlit_app.py

Akış: .ts yükle (ya da örnek denek seç) → ham sinyal grafiği → predict() → tahmin +
sınıf olasılıkları + SHAP + doktor için kısa açıklama.
predict() sözleşmesi: src/gait/models/predict.py

Örnek denek modu dürüst bir demo içindir: seçilen deneği eğitimde HİÇ görmemiş model
(o deneğin test fold'unda eğitilen RF) kullanılır. Dosya yükleme modunda tüm veriyle
eğitilmiş nihai model (rf.joblib) kullanılır.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gait.data.loader import parse_ts  # noqa: E402
from gait.models import predict as pr  # noqa: E402
from gait.preprocessing.cleaning import SensorFailure  # noqa: E402
from gait.utils import load_config, resolve  # noqa: E402

cfg = load_config()
d, ev = cfg["data"], cfg["evaluation"]
CLASSES = ev["classes"]
NAMES = dict(zip(CLASSES, ev["class_display_names"]))
COLORS = {"control": "#4C9A6A", "park": "#C9822B", "hunt": "#8E5EA2", "als": "#C44E52"}

CHANNEL_TR = {
    "stride": "adım süresi", "swing": "salınım süresi", "stance": "duruş süresi",
    "swing_pct": "salınım oranı", "stance_pct": "duruş oranı",
    "dsupport": "çift destek süresi", "dsupport_pct": "çift destek oranı",
}
FEATURE_TR = {
    "mean": "ortalaması", "std": "değişkenliği (SD)", "var": "varyansı", "rms": "büyüklüğü (RMS)",
    "cov": "değişkenlik katsayısı (CoV)", "dominant_freq": "baskın ritim frekansı",
    "spectral_entropy": "düzensizliği (spektral entropi)",
}


def humanize(feature: str) -> str:
    """'stride_l__cov' → 'Sol adım süresi değişkenlik katsayısı (CoV)'"""
    parts = feature.split("__")
    if parts[0] == "asym":
        base = parts[1].rsplit("_", 1)[0]
        return f"Sol-sağ {CHANNEL_TR.get(base, base)} asimetrisi"
    ch, feat = parts
    side = ""
    if ch.endswith(("_l", "_r")):
        side = "Sol " if ch.endswith("_l") else "Sağ "
        ch = ch[:-2]
    text = f"{side}{CHANNEL_TR.get(ch, ch)} {FEATURE_TR.get(feat, feat)}"
    return text[0].upper() + text[1:]


@st.cache_resource
def final_model():
    return pr.load_model(resolve(cfg["classical"]["model_dir"]) / "rf.joblib")


@st.cache_resource
def fold_model(fold: int):
    """Belirli bir dış fold'un eğitim deneğiyle eğitilen RF (o fold'un test deneklerini görmez)."""
    from gait.evaluation.splits import iter_folds, load_folds
    from gait.models.classical import build_pipeline, feature_columns

    feats = pd.read_parquet(resolve(cfg["features"]["output_file"]))
    folds = load_folds(resolve(ev["paths"]["folds"]), ev["n_splits"])
    best = json.loads((resolve(ev["paths"]["predictions_dir"]) / "best_params_rf.json").read_text())
    cols = feature_columns(feats)
    for k, tr, _ in iter_folds(feats["subject_id"], folds):
        if k == fold:
            params = {f"clf__{a}": v for a, v in best[k].items() if a not in ("fold", "inner_score")}
            pipe = build_pipeline("rf", cfg["classical"], cfg["project"]["seed"]).set_params(**params)
            pipe.fit(feats.iloc[tr][cols].to_numpy(float), feats.iloc[tr]["label"].to_numpy())
            pipe.feature_names_ = cols
            return pipe
    raise KeyError(fold)


ALPHA = 0.10  # conformal: %90 kapsama hedefi


@st.cache_resource
def conformal_thresholds(fold: int | None):
    """Sınıf koşullu (Mondrian) conformal eşikleri q_k.

    fold verilirse yalnızca o fold'un EĞİTİM denekleri, verilmezse tüm denekler kullanılır.
    Bu denekler üzerinde iç 5 katlı denek bazlı CV → fold dışı denek olasılıkları →
    uygunsuzluk skoru 1 − p(gerçek sınıf) → her sınıf için ⌈(n+1)(1−α)⌉/n kuantili.
    Test deneği için küme = {k : 1 − p_k ≤ q_k}  (scripts/run_advanced.py, deney 5 ile aynı yöntem).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    from gait.evaluation.splits import iter_folds, load_folds
    from gait.models.classical import build_pipeline, consensus_params, feature_columns

    feats = pd.read_parquet(resolve(cfg["features"]["output_file"]))
    best = json.loads((resolve(ev["paths"]["predictions_dir"]) / "best_params_rf.json").read_text())
    if fold is None:
        idx, bp = np.arange(len(feats)), consensus_params(best)
    else:
        folds = load_folds(resolve(ev["paths"]["folds"]), ev["n_splits"])
        idx = next(tr for k, tr, _ in iter_folds(feats["subject_id"], folds) if k == fold)
        bp = {a: v for a, v in best[fold].items() if a not in ("fold", "inner_score")}
    cols = feature_columns(feats)
    X = feats.iloc[idx][cols].to_numpy(float)
    y = feats.iloc[idx]["label"].to_numpy(int)
    g = feats.iloc[idx]["subject_id"].astype(str).to_numpy()
    P = np.zeros((len(y), len(CLASSES)))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg["project"]["seed"])
    for itr, ite in inner.split(X, y, g):
        pipe = build_pipeline("rf", cfg["classical"], cfg["project"]["seed"]).set_params(**{f"clf__{a}": v for a, v in bp.items()})
        pipe.fit(X[itr], y[itr])
        P[ite] = pipe.predict_proba(X[ite])
    subj = pd.DataFrame(P).assign(g=g, y=y).groupby("g").mean()
    q = np.ones(len(CLASSES))
    for k in range(len(CLASSES)):
        sc = 1 - subj.loc[subj["y"] == k, k].to_numpy()
        n = len(sc)
        lvl = np.ceil((n + 1) * (1 - ALPHA)) / n if n else 2
        q[k] = 1.0 if lvl > 1 else float(np.quantile(sc, lvl, method="higher"))
    return q


@st.cache_data
def dfa_reference() -> pd.DataFrame | None:
    path = resolve("results/advanced/nonlinear_by_subject.csv")
    if not path.exists():
        return None
    nl = pd.read_csv(path, index_col=0)
    nl["grup"] = [next(c for c in CLASSES if sid.startswith(c)) for sid in nl.index]
    nl["alpha"] = nl[["stride_l__dfa_alpha", "stride_r__dfa_alpha"]].mean(axis=1)
    return nl


def dfa_figure(alpha_val: float, ref: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for c in CLASSES:
        v = ref.loc[ref["grup"] == c, "alpha"].dropna()
        fig.add_box(x=v, name=NAMES[c], marker_color=COLORS[c], boxpoints="all", jitter=0.4, pointpos=0, line_width=1.2,
                    fillcolor="rgba(0,0,0,0)", hoverinfo="x")
    fig.add_vline(x=alpha_val, line_width=3, line_color="#1B2A2F")
    fig.add_annotation(x=alpha_val, y=1.16, yref="paper", text=f"bu kayıt: {alpha_val:.2f}".replace(".", ","), showarrow=False, font=dict(size=13))
    for xv, lab in ((0.5, "rastgele (0,5)"), (1.0, "1/f düzen (1,0)")):
        fig.add_vline(x=xv, line_dash="dot", line_color="#9AAAA8")
        fig.add_annotation(x=xv, y=1.04, yref="paper", text=lab, showarrow=False, font=dict(size=11, color="#5E6E72"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=56, b=40), showlegend=False, xaxis_title="DFA-α")
    return fig


@st.cache_data
def sample_subjects() -> pd.DataFrame:
    """Ham verisi diskte bulunan ve folds.csv'de yer alan denekler."""
    raw = resolve(d["raw_dir"])
    folds_path = resolve(ev["paths"]["folds"])
    if not raw.exists() or not folds_path.exists():
        return pd.DataFrame(columns=["subject_id", "label", "fold"])
    folds = pd.read_csv(folds_path)
    have = {p.stem.lower() for p in raw.glob("*.ts")}
    return folds[folds["subject_id"].isin(have)].reset_index(drop=True)


def signal_figure(steps: pd.DataFrame) -> go.Figure:
    t = d["time_column"]
    fig = go.Figure()
    fig.add_scatter(x=steps[t], y=steps["stride_l"], name="Sol ayak", mode="lines", line=dict(width=1.3))
    fig.add_scatter(x=steps[t], y=steps["stride_r"], name="Sağ ayak", mode="lines", line=dict(width=1.3))
    fig.add_vrect(x0=0, x1=cfg["preprocessing"]["trim_start_s"], fillcolor="grey", opacity=0.15,
                  line_width=0, annotation_text="atılan başlangıç", annotation_position="top left")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                      xaxis_title="Zaman (s)", yaxis_title="Adım süresi (s)")
    return fig


def proba_figure(proba: dict) -> go.Figure:
    keys = list(proba)
    fig = go.Figure(go.Bar(x=[100 * proba[k] for k in keys], y=[NAMES[k] for k in keys], orientation="h",
                           marker_color=[COLORS[k] for k in keys],
                           text=[f"%{100 * proba[k]:.0f}" for k in keys], textposition="outside"))
    fig.update_layout(height=230, margin=dict(l=10, r=30, t=10, b=10), xaxis=dict(range=[0, 105],
                      title="Olasılık (%)"), yaxis=dict(autorange="reversed"))
    return fig


def shap_figure(shap_df: pd.DataFrame, label: str) -> go.Figure:
    s = shap_df.iloc[::-1]
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in s["shap"]]
    fig = go.Figure(go.Bar(x=s["shap"], y=[humanize(f) for f in s["feature"]], orientation="h", marker_color=colors))
    fig.update_layout(height=40 * len(s) + 80, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title=f"SHAP katkısı → {NAMES[label]} (kırmızı: lehine, mavi: aleyhine)")
    return fig


def explanation(res: dict) -> str:
    label, proba = res["label"], res["proba"]
    ranked = sorted(proba.items(), key=lambda kv: -kv[1])
    second = ranked[1]
    pos = res["shap"][res["shap"]["shap"] > 0]["feature"].head(3).tolist()
    margin = proba[label] - second[1]
    certainty = "belirgin" if margin > 0.25 else "orta" if margin > 0.10 else "zayıf"
    txt = (f"Model bu yürüyüş kaydını **{NAMES[label]}** örüntüsüne en yakın buldu "
           f"(%{100 * proba[label]:.0f}); ikinci olasılık **{NAMES[second[0]]}** (%{100 * second[1]:.0f}). "
           f"Ayrım gücü **{certainty}**. ")
    if pos:
        txt += "Bu yönde en çok etki eden ölçümler: " + "; ".join(humanize(f)[0].lower() + humanize(f)[1:] for f in pos) + ". "
    txt += (f"Karar {res['n_windows']} adet 32 adımlık pencerenin ortalamasıdır. "
            "Bu çıktı klinik muayene ve öykünün yerine geçmez.")
    return txt


# ---------------------------------------------------------------------------- arayüz
st.set_page_config(page_title="Yürüyüş Analizi – Karar Destek", layout="wide")
st.title("Yürüyüş analizi ile nörodejeneratif hastalık ön değerlendirmesi")
st.caption("⚠ Araştırma prototipidir; tanı aracı değildir. Karar her zaman klinisyene aittir.")

with st.sidebar:
    st.header("Kayıt kaynağı")
    samples = sample_subjects()
    modes = (["Örnek denek (PhysioNet)"] if len(samples) else []) + ["Dosya yükle (.ts)"]
    mode = st.radio("Kaynak", modes, label_visibility="collapsed")
    with st.expander("Model performansı (5 katlı çapraz doğrulama)"):
        try:
            m = pd.read_csv(resolve(ev["paths"]["metrics_dir"]) / "metrics_rf.csv")
            m = m[m["level"] == "subject"]
            st.write(f"Denek düzeyi doğruluk: **{m['accuracy'].mean():.2f} ± {m['accuracy'].std():.2f}**")
            st.write(f"Macro-F1: **{m['macro_f1'].mean():.2f}**, ROC-AUC: **{m['roc_auc'].mean():.2f}**")
            st.caption("Şans düzeyi (en sık sınıf) doğruluk ≈ 0.30. Performans iddiası yalnızca bu tablodan yapılır.")
        except FileNotFoundError:
            st.caption("metrics_rf.csv yok – önce scripts/run_step3.py")

steps, model, true_label, note, fold_used = None, None, None, "", None
if mode.startswith("Örnek"):
    opts = samples.assign(disp=lambda x: x["subject_id"] + "  ·  " + x["label"].map(lambda i: NAMES[CLASSES[i]]))
    pick = st.sidebar.selectbox("Denek", opts["disp"])
    row = opts[opts["disp"] == pick].iloc[0]
    steps = parse_ts(resolve(d["raw_dir"]) / f"{row['subject_id']}.ts", d["time_column"], d["channels"])
    true_label = CLASSES[int(row["label"])]
    try:
        with st.spinner("Bu deneği görmemiş model hazırlanıyor…"):
            model = fold_model(int(row["fold"]))
            fold_used = int(row["fold"])
        note = (f"Bu denek (**{row['subject_id']}**) fold {int(row['fold'])}'in test kümesindedir; "
                "kullanılan model onu eğitimde hiç görmemiştir.")
    except Exception as e:  # features/folds yoksa
        st.warning(f"Fold modeli hazırlanamadı ({e}); nihai model kullanılıyor (deneği eğitimde görmüştür).")
else:
    up = st.sidebar.file_uploader("Yürüyüş kaydı (.ts, PhysioNet gaitndd formatı)", type=["ts", "txt"])
    if up is None:
        st.info("Başlamak için soldan bir .ts dosyası yükleyin ya da örnek denek seçin.")
        st.stop()
    try:
        steps = parse_ts(up.getvalue().decode("utf-8", errors="replace"), d["time_column"], d["channels"])
    except ValueError as e:
        st.error(f"Dosya okunamadı: {e}")
        st.stop()
    note = "Tüm veriyle eğitilmiş nihai model kullanılıyor."

if model is None:
    try:
        model = final_model()
    except FileNotFoundError:
        st.error("Model dosyası yok: results/models/rf.joblib → `python scripts/run_step3.py` çalıştırın.")
        st.stop()

st.subheader("1 · Kayıt")
c1, c2, c3 = st.columns(3)
c1.metric("Adım sayısı", len(steps))
c2.metric("Süre", f"{steps[d['time_column']].iloc[-1]:.0f} s")
c3.metric("Ortalama adım süresi", f"{np.nanmedian(steps[['stride_l', 'stride_r']].to_numpy()):.2f} s")
st.plotly_chart(signal_figure(steps), width="stretch")

try:
    res = pr.predict(steps, model=model, cfg=cfg, top_k=10)
except SensorFailure as e:
    st.error(f"Sensör arızası tespit edildi, kayıt değerlendirilemez: {e}")
    st.stop()
except ValueError as e:
    st.error(f"Kayıt değerlendirilemedi: {e}")
    st.stop()

st.subheader("2 · Sonuç")
st.caption(note)
c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Tahmin edilen örüntü", NAMES[res["label"]], f"%{100 * res['proba'][res['label']]:.0f} olasılık",
              delta_color="off")
    if true_label is not None:
        ok = true_label == res["label"]
        (st.success if ok else st.warning)(f"Gerçek tanı: **{NAMES[true_label]}** " + ("✓" if ok else "✗"))
with c2:
    st.plotly_chart(proba_figure(res["proba"]), width="stretch")

try:
    with st.spinner("Güven kümesi hesaplanıyor…"):
        q = conformal_thresholds(fold_used)
    cset = [c for i, c in enumerate(CLASSES) if 1 - res["proba"][c] <= q[i]]
    names_set = ", ".join(NAMES[c] for c in cset) or "hiçbiri"
    if len(cset) == 1:
        st.success(f"**%90 güvenceli karar:** {names_set}. Model bu kayıtta tek bir örüntüde yeterince emin.")
    else:
        st.info(f"**%90 güvenceli aday küme:** {names_set}. Model bu kayıtta {len(cset)} örüntü arasında kesin ayrım "
                "yapamıyor; gerçek sınıfın bu kümede olma olasılığı en az %90'dır.")
    st.caption("Sınıf koşullu conformal tahmin. Model emin olmadığında tek bir tahmine zorlamak yerine bunu açıkça söyler.")
except Exception as e:  # özellik dosyası yoksa demo yine çalışsın
    st.caption(f"Güven kümesi hesaplanamadı: {e}")

st.subheader("3 · Neden bu sonuç? (SHAP)")
st.markdown(explanation(res))
st.plotly_chart(shap_figure(res["shap"], res["label"]), width="stretch")
with st.expander("Ham SHAP tablosu"):
    st.dataframe(res["shap"].assign(açıklama=res["shap"]["feature"].map(humanize)), width="stretch")

ref = dfa_reference()
if ref is not None:
    from gait.features.nonlinear import dfa_alpha
    from gait.preprocessing.cleaning import clean_subject
    st.subheader("4 · Adım ritminin fraktal düzeni (DFA-α)")
    try:
        body = steps[[d["time_column"], *d["channels"]]].reset_index(drop=True)
        clean, _ = clean_subject(body, cfg["preprocessing"], d["time_column"], d["channels"])
        a = float(np.nanmean([dfa_alpha(clean["stride_l"].to_numpy()), dfa_alpha(clean["stride_r"].to_numpy())]))
        st.markdown(
            "Sağlıklı yürüyüşte adım süreleri rastgele değil, uzun erimli bir düzen taşır (α ≈ 1). "
            "Huntington hastalığında bu düzen kaybolur ve α rastgeleliğe (0,5) yaklaşır "
            "(Hausdorff vd., 1997; bizim verimizde Huntington 0,63, sağlıklı 0,94, p = 0,00015). "
            f"Bu kaydın değeri **{a:.2f}**.".replace(f"{a:.2f}", f"{a:.2f}".replace(".", ",")))
        st.plotly_chart(dfa_figure(a, ref), width="stretch")
        st.caption("Kutular: veri setindeki 63 deneğin grup dağılımı. DFA-α tek başına tanı koymaz; sınıflandırıcıya eklendiğinde "
                   "doğruluğu artırmadı, ancak Huntington'daki dinamik bozulmayı açıkça gösterir.")
    except Exception as e:
        st.caption(f"DFA-α hesaplanamadı: {e}")
