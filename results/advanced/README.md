# İleri analizler – sonuç özeti

`python scripts/run_advanced.py` ile üretilir (63 denek, hunt20 sensör arızası nedeniyle dışarıda).
Tüm deneylerde aynı Random Forest ayarı kullanılır (200 ağaç, min_samples_leaf=5, max_features=sqrt,
class_weight=balanced; iç içe CV'de fold'ların çoğunda seçilen ayar) → karşılaştırmalar adildir.

## 1. Sızıntı deneyi – literatürdeki yüksek doğruluklar neden yanıltıcı?

| Doğrulama | Düzey | Doğruluk (5 tekrar) |
|---|---|---|
| Pencere bazlı (sızıntılı) | pencere | **%86,9 ± 0,3** |
| Denek bazlı (dürüst) | pencere | %62,4 ± 2,4 |
| Denek bazlı (dürüst) | denek | %69,5 ± 2,8 |

Aynı veri ve aynı modelle yalnızca bölme yöntemi değişince pencere düzeyi doğruluk **24,5 puan** şişiyor.
Sızıntılı bölmede test pencerelerinin %100'ünün sahibi olan denek eğitimde de bulunuyor: model hastalığı değil
kişiyi tanımayı öğreniyor. Grafik: `leakage.png`.

## 2. İstatistiksel kanıt

- **Tekrarlı denek bazlı CV (10 × 5 kat):** doğruluk %70,2 ± 2,6 (aralık %66,7–%74,6), Macro-F1 0,697 ± 0,025.
- **Bootstrap %95 güven aralığı** (sabit fold'lar, 2000 yeniden örnekleme): doğruluk %57–%79, Macro-F1 0,56–0,79.
- **Permütasyon testi** (denek etiketleri 200 kez karıştırıldı, sınıf sayıları korunarak): karıştırılmış
  etiketlerle ortalama %26, en iyi %40; gerçek etiketlerle %68. **p = 0,005** (200 denemede ulaşılabilecek en küçük değer).
  Grafik: `permutation.png`.

## 3. Doğrusal olmayan dinamikler: DFA-α ve Sample Entropy

Denek başına tüm temiz stride serisinden (ortalama ~240 adım) hesaplandı.

| Grup | DFA-α (sol) | DFA-α (sağ) | SampEn (sol) |
|---|---|---|---|
| Kontrol | 0,94 | 0,95 | 1,84 |
| Parkinson | 0,84 | 0,96 | 1,83 |
| Huntington | **0,63** | **0,63** | 2,00 |
| ALS | 0,95 | 0,91 | 1,90 |

- Huntington'da stride serisinin fraktal korelasyonu kayboluyor (α → 0,5 rastgeleliğe yaklaşıyor);
  Hausdorff vd. (1997) bulgusu kendi verimizde yeniden üretildi. HD–Kontrol Mann-Whitney **p = 0,00015** (sol),
  p = 0,00033 (sağ); 4 grup Kruskal-Wallis p = 0,00045.
- **Ancak** bu 4 öznitelik 87 özniteliğe eklendiğinde sınıflandırma iyileşmedi: Macro-F1 farkı −0,019 ± 0,033
  (10 eşleştirilmiş tekrarın 4'ünde iyileşme). PD↔HD karışması 54 → 50 (10 tekrar toplamı).
  Yorum: DFA-α'nın taşıdığı bilginin büyük kısmı pencere değişkenliği öznitelikleri (CoV, entropi) tarafından zaten
  yakalanıyor; 63 denekle ek öznitelik gürültü de getiriyor. Grafik: `nonlinear_by_class.png`.

## 4. Conformal prediction – "emin değilim" diyebilen model

Denek bazlı çapraz-conformal (LAC skoru), hedef kapsama %90, 10 tekrar × 5 kat:

- Gerçekleşen kapsama **%91,6** (garanti sağlanıyor).
- Ortalama küme büyüklüğü **2,41** hastalık; tek etiketli kesin karar deneklerin yalnızca **%14**'ünde (bunların %84'ü doğru).
- En sık iki etiketli küme **Parkinson + Huntington** (92 kez): model bu iki hastalığı ayırmakta zorlandığını açıkça söylüyor.
- Sınıf bazında kapsama: Kontrol %94, Parkinson **%81**, Huntington %93, ALS %100. Genel garanti sınıf başına garanti
  değildir; Parkinson hedefin altında kalıyor (çözüm: sınıf koşullu / Mondrian conformal).

Yorum: 63 denekle %90 güvence ancak geniş kümelerle verilebiliyor. Bu bir zayıflık değil, verinin gerçek belirsizliğinin
dürüst ölçüsü; tek tahmin veren bir model aynı belirsizliği gizler. Grafik: `conformal_sizes.png`.

## 5. Sınıf koşullu (Mondrian) conformal

Genel conformal Parkinson'da kapsamayı %81'de bırakıyordu. Her sınıf için ayrı eşik kullanınca:

| | Kontrol | Parkinson | Huntington | ALS | Genel |
|---|---|---|---|---|---|
| Kapsama | %93.8 | **%92.7** | %93.2 | %92.3 | %93.0 |
| Ort. küme | 2.52 | 2.71 | 2.42 | 2.84 | 2.60 |

Bütün sınıflar hedefin (%90) üstünde. Bedeli: ortalama küme 2,41 → 2.60, tek etiketli karar %14 → %5.
Her sınıfta yalnızca ~10–16 kalibrasyon deneği olduğundan eşikler kaba; daha fazla denekle kümeler daralır.

## 6. Hiyerarşik model ve tarama performansı

Önce "sağlıklı mı, hasta mı?", sonra "hangi hastalık?" (10 eşleştirilmiş tekrar):

- 4 sınıflı sonuç **iyileşmedi**: Macro-F1 0.680 (düz 0.697), fark -0.018 ± 0.016, 2/10 tekrarda iyileşme.
- **Tarama (sağlıklı vs herhangi bir nörodejeneratif hastalık):** ROC-AUC **0.918 ± 0.019**,
  duyarlılık **%91.5**, özgüllük %72.5 (eşik 0,5).
  Yani model hastaların büyük çoğunluğunu yakalıyor ama sağlıklıların ~dörtte birini de "hasta" diye işaretliyor;
  tarama aracında kabul edilebilir yön (kaçırmak yerine fazladan yönlendirme), ama eşik klinik amaca göre ayarlanmalı.

## 7. Öznitelik seçimi ve denek düzeyi modeller (neden bu model?)

Aynı denek bölmeleri, 10 eşleştirilmiş tekrar; öznitelik seçimi yalnızca eğitim fold'unda yapılır (sızıntısız).

| Model | Doğruluk | Macro-F1 | Fark (temele göre) | İyileşen tekrar |
|---|---|---|---|---|
| Temel RF (87 öznitelik, pencere) | 0.702 | 0.697 ± 0.025 | +0.000 | 0/10 |
| Fold içinde en iyi 15 öznitelik | 0.665 | 0.665 ± 0.063 | -0.033 | 3/10 |
| Denek düzeyi lojistik regresyon | 0.600 | 0.587 ± 0.025 | -0.110 | 0/10 |
| Denek düzeyi RF (ortanca + DFA/SampEn) | 0.668 | 0.661 ± 0.036 | -0.036 | 2/10 |

Hiçbir alternatif temel modeli geçmedi. 87 öznitelik ve pencere düzeyi eğitim, 63 denekte bile en iyi sonucu veriyor:
pencereler denek başına ~13 örnek sağlayarak modelin kişi içi değişkenliği öğrenmesine izin veriyor; denek başına tek satıra
indirgemek bu bilgiyi kaybettiriyor. Fold içi seçim ise küçük eğitim kümelerinde kararsız (sd 0,063).
