# Özellik sözlüğü (K2 doldurur)

| Sütun deseni | Formül | Birim | Klinik anlam |
|---|---|---|---|
| `<kanal>__mean` | μ = (1/L) Σ xᵢ | kanal birimi | Ortalama tempo; ALS'de adım süresi uzar, çift destek artar |
| `<kanal>__std` | ddof=1 | kanal birimi | Mutlak adım-adım dalgalanma |
| `<kanal>__var` | σ² | kanal birimi² | std ile aynı bilgi; ağaç modelleri için ölçek farkı |
| `<kanal>__rms` | √((1/L) Σ xᵢ²) | kanal birimi | Ortalama + dalgalanmanın birleşik büyüklüğü |
| `<kanal>__cov` | 100·σ/μ | % | Adım-adım değişkenlik; HD ve ALS'de artar |
| `<kanal>__dominant_freq` | argmax_{k≥1} P_k / L | döngü/adım | Dalgalanmanın periyodik mi (yüksek f: adımdan adıma zikzak) yoksa yavaş kayma mı (düşük f) olduğu |
| `<kanal>__spectral_entropy` | −Σ p log₂ p / log₂ K | 0–1 | Düzensizlik; 1'e yakın = beyaz gürültü benzeri, ritmin kontrolü zayıf (HD'de beklenir) |
| `asym__<sol>__<sağ>` | 100·\|μ_L−μ_R\| / (0,5(μ_L+μ_R)) | % | Sol-sağ asimetri; PD'de tek taraflı başlangıç |

Kanallar: stride, swing, stance (s ve %), double support (s ve %) – bkz. `config/config.yaml`.

Notlar: `cov` için μ ≤ 0 ise 0 döndürülür; sabit pencerede `dominant_freq` ve `spectral_entropy` 0'dır. Frekans özelliklerinde DC (k=0) hariç tutulur.
