# Yürüyüş Analizi ile Nörodejeneratif Hastalık Sınıflandırma

Ayakkabı altı kuvvet sensörlerinden çıkarılan adım-adım yürüyüş serilerinden bir kişinin
**Sağlıklı / Parkinson / Huntington / ALS** olduğunu tahmin eden ve kararını **SHAP** ile
açıklayan klinik karar destek prototipi.

> Araştırma prototipidir; tanı aracı değildir.

## Veri

[PhysioNet Gait in Neurodegenerative Disease Database v1.0.0](https://physionet.org/content/gaitndd/1.0.0/):
64 denek (16 Kontrol, 15 Parkinson, 20 Huntington, 13 ALS), ~5 dk yürüyüş. `.ts` dosyalarında her
satır bir adım; 13 sütun (geçen süre + 12 kanal: sol/sağ adım, salınım, duruş süreleri ve yüzdeleri, çift destek).
Veri repoya **girmez**; `run_step1.py` indirir. İnternet yoksa **sentetik** veri üretilir
(yalnızca geliştirme içindir; `windows.npz` içindeki `source` alanı bunu kaydeder, sonuçlar rapora girmez).

## Kurulum

```bash
git clone https://github.com/latifirgin/gait-ndd.git
cd gait-ndd
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"            # temel + test araçları
# K3/K4: pip install -e ".[dev,ml]"   K4: + ".[dl]"   K5: + ".[app]"
pytest -q                          # hepsi geçmeli (uygulanmamış görevler SKIP görünür)
```

## Boru hattı

| Adım | Komut | Çıktı | Sahibi |
|---|---|---|---|
| 1. Veri + ön işleme | `python scripts/run_step1.py` | `data/processed/windows.npz`, `windows_meta.csv` | K1 |
| Bölme + değerlendirme | `python scripts/run_evaluation_setup.py` | `data/processed/folds.csv`, şans referansı | K1 |
| 2. Özellikler | `python scripts/run_step2.py` | `data/processed/features.parquet` | K2 |
| 3. Klasik modeller | `python scripts/run_step3.py` | `results/metrics/metrics_{rf,svm,knn}.csv` | K3 |
| 4. LSTM + SHAP | `python scripts/run_step4.py` | `results/metrics/metrics_lstm.csv`, SHAP figürleri | K4 |
| Demo | `streamlit run app/streamlit_app.py` | – | K5 |

Ön işleme: ilk 20 s kırpma → fizyolojik sınır (adım 0,5–3 s) → denek içi IQR (k=3, yalnızca adım süresi
kanalları; aykırı adımın tüm kanalları geçersiz) → doğrusal enterpolasyon → sıfır fazlı Butterworth
(derece 2, kesim 0,35, eksen = adım indeksi) → 32 adımlık pencere, %50 örtüşme. Filtresiz (`X_clean`) ve
filtreli (`X_filt`) seriler birlikte saklanır, çünkü filtre CoV'yi düşürür.

## Değerlendirme protokolü

Kişi bazlı 5 katlı `StratifiedGroupKFold` (seed=42) → tek bir `folds.csv`; **aynı denek asla hem eğitimde
hem testte olmaz**. Birincil metrik: denek düzeyi Macro-F1. Ayrıntı: [docs/evaluation.md](docs/evaluation.md).

## Sonuçlar (gerçek veri, 63 denek)

hunt20 sağ ayak sensörü arızalı olduğu için atıldı (`data/processed/cleaning_report.csv`).
Denek düzeyi, 5 katlı kişi bazlı çapraz doğrulama, ortalama ± std:

| Model | Doğruluk | Macro-F1 | ROC-AUC |
|---|---|---|---|
| **Random Forest** | **0.678 ± 0.179** | **0.668 ± 0.199** | **0.865 ± 0.081** |
| KNN | 0.677 ± 0.151 | 0.639 ± 0.166 | 0.852 ± 0.091 |
| SVM | 0.647 ± 0.144 | 0.615 ± 0.152 | 0.859 ± 0.085 |
| LSTM | 0.454 | 0.396 | 0.675 |
| Şans (en sık sınıf) | 0.302 ± 0.035 | 0.116 ± 0.011 | 0.500 |

LSTM, 63 denekte ilk 1–2 epoch'tan sonra aşırı öğreniyor (`results/figures/lstm_training_curves.png`);
öznitelik tabanlı RF bu veri boyutunda belirgin biçimde daha iyi. Grafikler: `results/figures/`.

## Demo

![demo](docs/demo.png)

"Örnek denek" modunda, seçilen deneği eğitimde hiç görmemiş fold modeli kullanılır (dürüst demo).

## İleri analizler

`python scripts/run_advanced.py` → `results/advanced/` (ayrıntı: [`results/advanced/README.md`](results/advanced/README.md))

| Soru | Sonuç |
|---|---|
| Literatürdeki yüksek doğruluklar neden yanıltıcı? | Aynı RF ile **pencere bazlı (sızıntılı) CV %86,9**, denek bazlı (dürüst) %62,4 (pencere düzeyi) → **+24,5 puan şişme** |
| Model şanstan iyi mi? | 10×5 tekrarlı CV **%70,2 ± 2,6**; bootstrap %95 GA %57–79; **permütasyon testi p = 0,005** (200 karıştırmanın en iyisi %40) |
| Hastalığın dinamik izi var mı? | **DFA-α Huntington 0,63 vs Kontrol 0,94** (Mann-Whitney p = 0,00015) – Hausdorff 1997 yeniden üretildi; sınıflandırmaya eklenince iyileşme yok (ΔMacro-F1 −0,019) |
| Model ne zaman emin değil? | Conformal tahmin, hedef %90 → gerçekleşen **%91,6**; ort. küme 2,41; en sık belirsizlik **Parkinson + Huntington** |

![ileri analizler](results/advanced/leakage.png)

## Adım – telefonla yürüyüş ölçümü (web uygulaması)

**Canlı:** https://latifirgin.github.io/gait-ndd/ (iPhone Safari / Android Chrome, kurulum gerektirmez) · kaynak: [`web/`](web/)

Telefon ön cepte 60–120 s yürüyüş → tempo, adım düzensizliği (CoV), sol-sağ dengesizliği, düzenlilik;
yürüyüş imzası (Poincaré grafiği), sade dilde açıklama, PDF rapor, kişi bazlı gidişat.
Elde sallama gibi yürüyüş olmayan kayıtları reddeder. Ölçümler cihazda kalır; kullanıcı **açık rıza** verirse
yalnızca sonuç değerleri (isim/konum/ham sinyal olmadan) Google Apps Script üzerinden
araştırma tablosuna gönderilir ([`web/apps-script/Code.gs`](web/apps-script/Code.gs)).
Araştırma prototipidir; klinik olarak doğrulanmamıştır, tanı aracı değildir.

## Repo yapısı

```
config/config.yaml        tüm parametreler (kodda sabit sayı yok)
src/gait/
  data/                   indirme, .ts okuma, sentetik yedek
  preprocessing/          temizleme, filtre, pencereleme
  evaluation/             folds, metrikler, grafikler          (K1)
  features/               zaman/frekans özellikleri            (K2)
  models/                 classical (K3), lstm (K4), predict (K3→K5)
  explain/                SHAP                                  (K4)
scripts/                  run_step*.py, setup_github.sh
tests/                    birim testleri + test_contract_k*.py (ekip kabul testleri)
app/                      Streamlit demo                        (K5)
docs/                     TEAM_PLAN, evaluation, features, tasks/
```

## Ekip

Görevler, takvim ve sözleşmeler: [docs/TEAM_PLAN.md](docs/TEAM_PLAN.md) · Çalışma kuralları: [CONTRIBUTING.md](CONTRIBUTING.md)
