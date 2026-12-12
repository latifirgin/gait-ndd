# Adım – telefonla yürüyüş ölçümü (web uygulaması)

iPhone/Android tarayıcısında çalışır, kurulum gerektirmez. Telefon ön cepte 60–120 s yürüyüş →
tempo, stride süresi, değişkenlik (CoV), adım asimetrisi, düzenlilik (otokorelasyon).

- `index.html` – arayüz (iOS sensör izni, ekranı açık tutma, cep kilidi, geçmiş, CSV paylaşımı)
- `gait.js` – bağımlılıksız analiz (50 Hz yeniden örnekleme → |a| → 0.5–3 Hz Butterworth → tepe bulma)
- `?demo` – örnek sonuç, `?test` – otomatik test için kısa süreler

Yerelde: `python -m http.server` → telefonda sensör için **https** gerekir (GitHub Pages).
Araştırma prototipidir; tanı aracı değildir. Veriler yalnızca cihazda (localStorage) tutulur.

## Testler

`node --test web/tests/*.test.js` (bağımlılık yok, Node ≥ 18). GitHub CI her PR'da çalıştırır.
Kabul edilmesi gerekenler: iPhone 60 Hz, Android 50/100 Hz (ters eksen işareti), cepte ters duran telefon,
zayıf karşı ayak, yavaş/hızlı/değişken/asimetrik yürüyüş, başta-sonda bekleme, dönüşler.
Reddedilmesi gerekenler: 6 farklı elde sallama/titreme senaryosu, hareketsiz telefon, çok kısa kayıt.
Not: testler sentetik sinyallerle yapılır; gerçek telefon kayıtlarıyla doğrulama henüz yapılmadı.
