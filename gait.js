/*
 * gait.js – telefon ivmeölçerinden yürüyüş ölçütleri (tarayıcı + Node, bağımlılıksız).
 *
 * Girdi : [{t: saniye, x, y, z}]  (accelerationIncludingGravity, m/s²)
 * Çıktı : adım zamanları + tempo, adım/stride süresi, değişkenlik (CoV), simetri,
 *         düzenlilik (otokorelasyon; Moe-Nilssen & Helbostad 2004).
 *
 * Yöntem
 *  1. Düzensiz örnekleri 50 Hz'e doğrusal enterpolasyon.
 *  2. Yönelimden bağımsız büyüklük |a| − ortalama  (telefon cepte nasıl durursa dursun).
 *  3. 0.5–3 Hz Butterworth bant geçiren, ileri-geri (sıfır faz) → adım frekansı bandı.
 *  4. Stride (adım çifti) süreleri yalnızca telefonun bulunduğu taraftaki güçlü vuruşlardan;
 *     sol-sağ asimetrisi tek cepten güvenilir ölçülemediği için 'deneysel' işaretlidir.
 *  4b. Adım periyodu otokorelasyondan; her beklenen adım penceresinde en güçlü tepe (zayıf karşı ayak
 *     vuruşlarını kaçırmaz); parabolik alt-örnek zamanlama. Dönüş/duraklama stride'ları CoV'dan hariç.
 *  5. Başta/sonda 3 s atılır (başlama/durma), 0.25–1.5 s dışındaki adım aralıkları atılır.
 *
 * Araştırma prototipidir; tanı amaçlı değildir.
 */
(function (root) {
  "use strict";

  const FS = 50;

  function mean(a) { let s = 0; for (const v of a) s += v; return a.length ? s / a.length : NaN; }
  function std(a) {
    if (a.length < 2) return NaN;
    const m = mean(a); let s = 0; for (const v of a) s += (v - m) ** 2;
    return Math.sqrt(s / (a.length - 1));
  }
  function median(a) {
    if (!a.length) return NaN;
    const b = [...a].sort((p, q) => p - q), n = b.length;
    return n % 2 ? b[(n - 1) / 2] : 0.5 * (b[n / 2 - 1] + b[n / 2]);
  }

  /** Düzensiz zaman damgalı örnekleri sabit FS'e enterpole eder. */
  function resample(samples, fs = FS) {
    const s = samples.filter(p => [p.t, p.x, p.y, p.z].every(Number.isFinite)).sort((a, b) => a.t - b.t);
    if (s.length < 2) return { t: [], mag: [], gx: [], gy: [], gz: [] };
    const t0 = s[0].t, t1 = s[s.length - 1].t, n = Math.floor((t1 - t0) * fs) + 1;
    const t = new Array(n), mag = new Array(n), gx = new Array(n), gy = new Array(n), gz = new Array(n);
    let j = 0;
    for (let i = 0; i < n; i++) {
      const ti = t0 + i / fs;
      while (j < s.length - 2 && s[j + 1].t < ti) j++;
      const a = s[j], b = s[j + 1], w = b.t > a.t ? (ti - a.t) / (b.t - a.t) : 0;
      const x = a.x + w * (b.x - a.x), y = a.y + w * (b.y - a.y), z = a.z + w * (b.z - a.z);
      t[i] = ti - t0; mag[i] = Math.hypot(x, y, z); gx[i] = x; gy[i] = y; gz[i] = z;
    }
    return { t, mag, gx, gy, gz };
  }

  /** RBJ biquad katsayıları (Q = 1/√2 → 2. derece Butterworth). */
  function biquad(type, fc, fs) {
    const w = 2 * Math.PI * fc / fs, c = Math.cos(w), al = Math.sin(w) / (2 * Math.SQRT1_2);
    const b = type === "low" ? [(1 - c) / 2, 1 - c, (1 - c) / 2] : [(1 + c) / 2, -(1 + c), (1 + c) / 2];
    const a0 = 1 + al;
    return { b: b.map(v => v / a0), a: [1, -2 * c / a0, (1 - al) / a0] };
  }
  function lfilter(f, x) {
    const y = new Array(x.length); let x1 = x[0], x2 = x[0], y1 = x[0], y2 = x[0];
    // durağan başlangıç: sabit girdiye karşılık gelen çıktı (alçak geçirende x0, yüksek geçirende 0)
    const dc = (f.b[0] + f.b[1] + f.b[2]) / (1 + f.a[1] + f.a[2]);
    y1 = y2 = dc * x[0];
    for (let i = 0; i < x.length; i++) {
      const v = f.b[0] * x[i] + f.b[1] * x1 + f.b[2] * x2 - f.a[1] * y1 - f.a[2] * y2;
      x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
    }
    return y;
  }
  /** İleri-geri filtreleme (filtfilt eşdeğeri, sıfır faz). */
  function filtfilt(f, x) { return lfilter(f, lfilter(f, x).reverse()).reverse(); }
  function bandpass(x, lo = 0.5, hi = 3.0, fs = FS) {
    return filtfilt(biquad("low", hi, fs), filtfilt(biquad("high", lo, fs), x));
  }

  /** Yerel tepeler: eşik üstü, en az minDist örnek aralıklı (büyük tepe öncelikli). */
  function findPeaks(x, minDist, thr) {
    const cand = [];
    for (let i = 1; i < x.length - 1; i++) if (x[i] > thr && x[i] >= x[i - 1] && x[i] > x[i + 1]) cand.push(i);
    cand.sort((a, b) => x[b] - x[a]);
    const taken = new Uint8Array(x.length), out = [];
    for (const i of cand) {
      let ok = true;
      for (let k = Math.max(0, i - minDist + 1); k < Math.min(x.length, i + minDist); k++) if (taken[k]) { ok = false; break; }
      if (ok) { taken[i] = 1; out.push(i); }
    }
    return out.sort((a, b) => a - b);
  }

  /** Normalleştirilmiş (yansız) otokorelasyon, gecikme 0..maxLag. */
  function autocorr(x, maxLag) {
    const m = mean(x), d = x.map(v => v - m), n = d.length;
    let v0 = 0; for (const v of d) v0 += v * v; v0 /= n;
    const r = new Array(maxLag + 1);
    for (let k = 0; k <= maxLag; k++) {
      let s = 0; for (let i = 0; i < n - k; i++) s += d[i] * d[i + k];
      r[k] = v0 > 0 ? (s / (n - k)) / v0 : 0;
    }
    return r;
  }
  function peakNear(r, center, halfWidth) {
    let best = -Infinity, at = -1;
    for (let k = Math.max(1, Math.round(center - halfWidth)); k <= Math.min(r.length - 1, Math.round(center + halfWidth)); k++)
      if (r[k] > best) { best = r[k]; at = k; }
    return { value: best, lag: at };
  }

  /** Basit DFT güç spektrumu, [fLo, fHi] aralığında df adımlarla. */
  function powerSpectrum(x, fs, fLo, fHi, df = 0.05) {
    const freqs = [], P = [];
    for (let f = fLo; f <= fHi + 1e-9; f += df) {
      let re = 0, im = 0; const w = 2 * Math.PI * f / fs;
      for (let i = 0; i < x.length; i++) { re += x[i] * Math.cos(w * i); im -= x[i] * Math.sin(w * i); }
      freqs.push(f); P.push((re * re + im * im) / x.length);
    }
    return { freqs, P };
  }

  /**
   * "Bu kayıt yürüyüşe benziyor mu?" denetimi. Elde sallama, telefonu masada titretme vb.
   * kayıtları reddeder. Eşikler muhafazakârdır; gerçek kayıtlarla ayarlanacak (CALIB).
   * @returns {{ok:boolean, reason?:string, features:object}}
   */
  const CALIB = { minMagStd: 0.35, maxMagStd: 9.0, minKurtosis: 2.3, minCadence: 60, maxCadence: 150, minStrideReg: 0.25, maxFlatFrac: 0.85 };
  function kurtosis(a) {
    const m = mean(a); let s2 = 0, s4 = 0;
    for (const v of a) { const d = (v - m) ** 2; s2 += d; s4 += d * d; }
    s2 /= a.length; s4 /= a.length; return s2 > 0 ? s4 / (s2 * s2) : 0;
  }
  /**
   * "Bu kayıt yürüyüşe benziyor mu?" denetimi.
   * Yürüyüşte her topuk vuruşu sivri bir ivme darbesi üretir → ham |a| sinyalinin basıklığı (kurtosis) yüksektir.
   * Elde sallama ya da titreşim yumuşak, sinüs benzeri bir dalgadır → basıklık ≈ 1.5–2.
   * Eşikler muhafazakârdır; gerçek iPhone kayıtlarıyla ayarlanacak (CALIB).
   */
  function walkingCheck(rawSeg, gseg, strideReg, cadence) {
    const magStd = std(rawSeg), kurt = kurtosis(rawSeg);
    const mx = mean(gseg.x), my = mean(gseg.y), mz = mean(gseg.z), gn = Math.hypot(mx, my, mz) || 1;
    const flatFrac = Math.abs(mz) / gn;
    const features = { mag_std: magStd, kurtosis: kurt, cadence_spm: cadence, stride_regularity: strideReg, flat_fraction: flatFrac };
    const no = reason => ({ ok: false, reason, features });
    if (magStd < CALIB.minMagStd) return no("Hareket çok zayıf; yürüyüş algılanmadı.");
    if (magStd > CALIB.maxMagStd) return no("Hareket yürüyüş için fazla sert; telefon sallanmış ya da düşmüş olabilir.");
    if (flatFrac > CALIB.maxFlatFrac) return no("Telefon düz duruyor; cepte değil gibi. Telefonu ön cebinize dik yerleştirip tekrar deneyin.");
    if (cadence < CALIB.minCadence || cadence > CALIB.maxCadence) return no(`Ritim yürüyüş aralığının dışında (${cadence.toFixed(0)} adım/dk).`);
    if (kurt < CALIB.minKurtosis) return no("Sinyalde topuk vuruşlarına özgü darbeler yok; telefon elde sallanmış ya da titreşmiş olabilir.");
    if (strideReg < CALIB.minStrideReg) return no("Adımlar arasında yürüyüşe özgü tekrar eden desen bulunamadı.");
    return { ok: true, features };
  }

  /**
   * Adım periyodu tahmini (otokorelasyon). Telefon tek cepte olduğundan karşı ayağın vuruşu zayıf
   * kalabilir; o zaman en güçlü tekrar stride'dır (2 adım). Bulunan en güçlü tepenin yarısında da
   * bir tepe varsa adım periyodu odur.
   */
  function stepPeriod(x, fs) {
    const r = autocorr(x, Math.round(2.4 * fs));
    const isMax = k => k > 0 && k < r.length - 1 && r[k] >= r[k - 1] && r[k] > r[k + 1];
    // En yüksek tepenin %85'ine ulaşan İLK tepe (2·stride gibi katları seçmemek için)
    const maxima = []; for (let k = Math.round(0.6 * fs); k < r.length - 1; k++) if (isMax(k)) maxima.push(k);
    if (!maxima.length) return NaN;
    const top = Math.max(...maxima.map(k => r[k]));
    const best = maxima.find(k => r[k] >= 0.85 * top);
    let half = -1, halfR = -Infinity;
    for (let k = Math.round(0.4 * best); k <= Math.round(0.6 * best); k++) if (isMax(k) && r[k] > halfR) { halfR = r[k]; half = k; }
    return (half > 0 && halfR > 0 && half / fs >= 0.25 ? half : best) / fs;
  }

  /**
   * Periyot rehberli tepe seçimi: her beklenen adım penceresinde [0.6T, 1.6T] en güçlü noktayı alır.
   * Sabit eşik kullanmadığı için zayıf taraftaki adımları kaçırmaz; T yavaşça uyarlanır.
   */
  function guidedPeaks(x, fs, T) {
    const out = []; let n = Math.round(T * fs);
    let i0 = 0; for (let i = 1; i < Math.min(x.length, Math.round(1.2 * n)); i++) if (x[i] > x[i0]) i0 = i;
    out.push(i0);
    while (true) {
      const prev = out[out.length - 1], lo = prev + Math.round(0.6 * n), hi = Math.min(x.length - 1, prev + Math.round(1.6 * n));
      if (lo >= x.length - 1) break;
      let k = lo; for (let i = lo; i <= hi; i++) if (x[i] > x[k]) k = i;
      out.push(k);
      const iv = k - prev; if (iv > 0.75 * n && iv < 1.3 * n) n = Math.round(0.85 * n + 0.15 * iv);
      if (hi >= x.length - 1) break;
    }
    return out;
  }

  /**
   * Ana fonksiyon.
   * @returns {object} ölçütler + uyarılar; yeterli veri yoksa {ok:false, error}
   */
  function analyze(samples, opts = {}) {
    const trim = opts.trimSeconds ?? 3, fs = FS;
    const { t, mag, gx, gy, gz } = resample(samples, fs);
    const dur = t.length ? t[t.length - 1] : 0;
    if (dur < 2 * trim + 10) return { ok: false, error: `Kayıt çok kısa (${dur.toFixed(0)} s). En az ${2 * trim + 10} s yürüyün.` };

    const m0 = mean(mag), centered = mag.map(v => v - m0);
    const f = bandpass(centered, 0.5, 3.0, fs);
    const a = Math.round(trim * fs), b = f.length - Math.round(trim * fs);
    const seg = f.slice(a, b), segT = t.slice(a, b);
    const sd = std(seg);
    if (!(sd > 0.15)) return { ok: false, error: "Hareket algılanmadı. Telefonun cepte olduğundan ve yürüdüğünüzden emin olun." };

    const T = stepPeriod(seg, fs);
    if (!(T >= 0.25 && T <= 1.5)) return { ok: false, error: "Yürüyüş ritmi bulunamadı. Düz bir yolda en az 30 s kesintisiz yürüyün." };
    const peaks = guidedPeaks(seg, fs, T);
    // Parabolik interpolasyon: tepe zamanını örnekler arasında bul (20 ms nicemleme hatasını azaltır)
    const stepT = peaks.map(i => {
      if (i <= 0 || i >= seg.length - 1) return segT[i];
      const y0 = seg[i - 1], y1 = seg[i], y2 = seg[i + 1], den = y0 - 2 * y1 + y2;
      const off = den !== 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (y0 - y2) / den)) : 0;
      return segT[i] + off / fs;
    });
    let steps = [];
    for (let i = 1; i < stepT.length; i++) steps.push(stepT[i] - stepT[i - 1]);
    const nRaw = steps.length;
    steps = steps.filter(s => s >= 0.25 && s <= 1.5);
    if (steps.length < 20) return { ok: false, error: `Yeterli adım bulunamadı (${steps.length}). Düz bir koridorda en az 30 s kesintisiz yürüyün.` };

    // Telefon tek cepte: o taraftaki ayağın vuruşu keskin, karşı ayağınki zayıf ve zamanlaması belirsiz.
    // Adım çifti (stride) süresini YALNIZCA güçlü taraftaki ardışık vuruşlardan hesapla (aynı ayak, net zaman).
    const amp = [0, 1].map(par => mean(peaks.filter((_, i) => i % 2 === par).map(i => seg[i])));
    const strongPar = amp[0] >= amp[1] ? 0 : 1;
    const sideRatio = Math.min(amp[0], amp[1]) / Math.max(amp[0], amp[1]);
    const strides = [];
    for (let i = strongPar + 2; i < stepT.length; i += 2) {
      const s = stepT[i] - stepT[i - 2];
      if (s >= 0.5 && s <= 3.0) strides.push(s);
    }
    // Dönüş/duraklama stride'larını çıkar: kişinin KENDİ dağılımına göre sağlam (MAD tabanlı) sınır.
    // Gerçek kayıt (13 Ara): koridor sonundaki 2 dönüş stride'ı (1,34 s ve 1,25 s; tipik 1,04 s) CoV'u %2,8'den %5,7'ye çıkarıyordu.
    // Sınır kişinin yayılımıyla genişler → gerçekten değişken yürüyüşte (ör. Huntington) değişkenlik silinmez.
    const medStride = median(strides);
    const mad = 1.4826 * median(strides.map(v => Math.abs(v - medStride)));
    const band = Math.max(3.5 * mad, 0.06 * medStride);
    const stridesClean = strides.filter(v => v >= 0.6 * medStride && v <= 1.5 * medStride && Math.abs(v - medStride) <= band);
    const odd = steps.filter((_, i) => i % 2 === 0), even = steps.filter((_, i) => i % 2 === 1);
    const mo = mean(odd), me = mean(even);

    const medStep = median(steps);
    const r = autocorr(seg, Math.round(3 * medStep * fs));
    const ad1 = peakNear(r, medStep * fs, 0.25 * medStep * fs);
    const ad2 = peakNear(r, 2 * medStep * fs, 0.35 * medStep * fs);

    const wc = walkingCheck(mag.slice(a, b), { x: gx.slice(a, b), y: gy.slice(a, b), z: gz.slice(a, b) }, ad2.value, 60 / mean(steps));
    if (!wc.ok) return { ok: false, notWalking: true, error: wc.reason + " Bu kayıt değerlendirilmedi.", features: wc.features };

    const res = {
      ok: true,
      walking_features: wc.features,
      duration_s: dur,
      analyzed_s: segT.length ? segT[segT.length - 1] - segT[0] : 0,
      step_count: peaks.length,
      cadence_spm: 60 / mean(steps),
      step_time_s: mean(steps),
      stride_time_s: mean(strides),
      stride_cov_pct: 100 * std(stridesClean) / mean(stridesClean),
      excluded_strides: strides.length - stridesClean.length,
      step_cov_pct: 100 * std(steps) / mean(steps),
      step_asymmetry_pct: 100 * Math.abs(mo - me) / ((mo + me) / 2),
      // Tek cepteki telefonla sol-sağ zamanlama farkı güvenilir ölçülemez (karşı ayak vuruş zamanı belirsiz).
      // İki telefonlu gerçek testte aynı yürüyüş için %0,4 ile %35,7 arası değerler çıktı → yalnızca deneysel.
      asymmetry_reliable: false,
      side_amplitude_ratio: sideRatio,
      step_regularity: ad1.value,
      stride_regularity: ad2.value,
      symmetry_ratio: ad2.value > 0 ? ad1.value / ad2.value : NaN,
      rejected_intervals: nRaw - steps.length,
      warnings: [],
      step_times: stepT,
      _debug: { t: segT, signal: seg, peaks },
    };
    if (res.rejected_intervals > 0.15 * nRaw) res.warnings.push("Adımların bir kısmı tutarsız algılandı (dönüş, duraklama ya da telefon hareketi). Sonuçlar daha az güvenilir.");
    if (res.stride_regularity < 0.4) res.warnings.push("Sinyal düzensiz: telefonu cebe sıkıca yerleştirip tekrar deneyin.");
    if (res.analyzed_s < 45) res.warnings.push("Daha güvenilir değişkenlik ölçümü için en az 60 s yürüyün.");
    return res;
  }

  /** Klinik referans bantları (sağlıklı yetişkin literatürü; yaklaşık, tanısal değil). */
  const REFERENCE = {
    stride_cov_pct: { good: 3, warn: 5, label: "Stride süresi değişkenliği (CoV)", unit: "%",
      note: "Sağlıklı yetişkinlerde genellikle %1–3. Yüksek değişkenlik düzensiz yürüyüşe işaret eder." },
    step_asymmetry_pct: { good: 4, warn: 8, label: "Adım asimetrisi", unit: "%",
      note: "Ardışık adımların süre farkı. Sağlıklılarda genellikle %4'ün altında." },
    cadence_spm: { lo: 95, hi: 130, label: "Tempo", unit: "adım/dk",
      note: "Rahat yürüyüşte yetişkinlerde tipik aralık yaklaşık 95–130 adım/dk." },
  };

  function rate(key, v) {
    const r = REFERENCE[key];
    if (!r || !Number.isFinite(v)) return "na";
    if ("good" in r) return v <= r.good ? "good" : v <= r.warn ? "warn" : "bad";
    return v >= r.lo && v <= r.hi ? "good" : "warn";
  }

  const api = { FS, CALIB, walkingCheck, kurtosis, analyze, resample, bandpass, findPeaks, autocorr, REFERENCE, rate, mean, std, median };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Gait = api;
})(typeof window !== "undefined" ? window : globalThis);
