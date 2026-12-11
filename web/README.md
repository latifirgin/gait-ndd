# Adım – telefonla yürüyüş ölçümü (web uygulaması)

iPhone/Android tarayıcısında çalışır, kurulum gerektirmez. Telefon ön cepte 60–120 s yürüyüş →
tempo, stride süresi, değişkenlik (CoV), adım asimetrisi, düzenlilik (otokorelasyon).

- `index.html` – arayüz (iOS sensör izni, ekranı açık tutma, cep kilidi, geçmiş, CSV paylaşımı)
- `gait.js` – bağımlılıksız analiz (50 Hz yeniden örnekleme → |a| → 0.5–3 Hz Butterworth → tepe bulma)
- `?demo` – örnek sonuç, `?test` – otomatik test için kısa süreler

Yerelde: `python -m http.server` → telefonda sensör için **https** gerekir (GitHub Pages).
Araştırma prototipidir; tanı aracı değildir. Veriler yalnızca cihazda (localStorage) tutulur.
