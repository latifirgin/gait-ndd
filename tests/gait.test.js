// Adım analiz algoritması için otomatik testler (Node yerleşik test koşucusu, bağımlılık yok).
// Çalıştır: node --test web/tests/
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const G = require("../gait.js");

// ---- deterministik rastgelelik
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296); }
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

// ---- yön: telefonun cepteki açısı (yerçekimi ve dikey ivme bu birim vektör boyunca)
function unit(theta, phi) { return [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)]; }

/**
 * Cep telefonu yürüyüş simülasyonu.
 * fs: örnekleme (Hz), cov: adım süresi değişkenliği (%), asym: tek/çift adım süre farkı (%),
 * weak: karşı ayak vuruşu genliği (0–1), pre/post: başta/sonda ayakta bekleme (s),
 * turns: dönüş zamanları (s), orient: [theta, phi] (rad), sign: -1 → Android işaret kuralı
 */
function walk(o = {}) {
  const { dur = 60, step = 0.55, cov = 2, asym = 0, weak = 0.6, noise = 0.4, fs = 60, jitter = 0.15,
          pre = 0, post = 0, turns = [], orient = [0.6, 0.3], sign = 1, seed = 1 } = o;
  const r = rng(seed), [ux, uy, uz] = unit(...orient);
  const steps = []; let t = pre + 1, k = 0;
  while (t < dur - post - 0.5) {
    steps.push([t, k % 2]);
    let st = step * (k % 2 ? 1 + asym / 200 : 1 - asym / 200) * (1 + (cov / 100) * gauss(r));
    if (turns.some(tt => Math.abs(t - tt) < 1.2)) st *= 1.35;           // dönüşte yavaşlama
    t += st; k++;
  }
  const S = []; let ts = 0;
  while (ts < dur) {
    let a = 0;
    for (const [s, side] of steps) {
      const d = ts - s;
      if (d > -0.1 && d < 0.6) { const g = side ? weak : 1; a += g * (3 * Math.exp(-((d - 0.03) ** 2) / 0.00125) + 1.2 * Math.sin(2 * Math.PI * d / 0.55) * Math.exp(-d / 0.25)); }
    }
    const n = () => noise * gauss(r);
    const v = 9.81 + a;
    S.push({ t: ts, x: sign * (ux * v + n()), y: sign * (uy * v + n()), z: sign * (uz * v + n()) });
    ts += (1 / fs) * (1 + jitter * (r() - 0.5));
  }
  const inner = steps.map(x => x[0]).filter(s => s >= 3 && s <= dur - 3);
  const d = []; for (let i = 1; i < inner.length; i++) d.push(inner[i] - inner[i - 1]);
  return { S, truth: { steps: inner.length, cadence: 60 / G.mean(d) } };
}

function shake({ dur = 60, f = 4, amp = 8, jit = 0.15, flat = false, seed = 9 } = {}) {
  const r = rng(seed); const S = []; let ph = 0;
  for (let t = 0; t < dur; t += 1 / 60) {
    ph += (2 * Math.PI * f * (1 + jit * (r() - 0.5))) / 60;
    const a = amp * Math.sin(ph) + 0.5 * gauss(r);
    S.push(flat ? { t, x: 0.6 * a, y: 0.5 * a, z: 9.81 + 0.2 * a } : { t, x: 0.7 * a, y: 8.83 + 0.5 * a, z: 3.92 + 0.3 * a });
  }
  return S;
}

function expectWalk(name, o, tol = {}) {
  test(`yürüyüş: ${name}`, () => {
    const { S, truth } = walk(o);
    const r = G.analyze(S);
    assert.ok(r.ok, `reddedildi: ${r.error}`);
    // trim kenarları ±2 adım oynatabilir
    assert.ok(Math.abs(r.step_count - truth.steps) <= (tol.steps ?? 3), `adım ${r.step_count} vs gerçek ${truth.steps}`);
    assert.ok(Math.abs(r.cadence_spm - truth.cadence) <= (tol.cad ?? 3), `tempo ${r.cadence_spm.toFixed(1)} vs ${truth.cadence.toFixed(1)}`);
    if (tol.covMax !== undefined) assert.ok(r.stride_cov_pct <= tol.covMax, `CoV ${r.stride_cov_pct.toFixed(2)} > ${tol.covMax}`);
    if (tol.asymMin !== undefined) assert.ok(r.step_asymmetry_pct >= tol.asymMin, `asimetri ${r.step_asymmetry_pct.toFixed(1)} < ${tol.asymMin}`);
  });
}

// ---- kabul edilmesi gereken yürüyüşler
expectWalk("sağlıklı, iPhone 60 Hz", { seed: 1 }, { covMax: 3.5 });
expectWalk("Android 50 Hz, ters işaret", { fs: 50, sign: -1, seed: 2 }, { covMax: 3.5 });
expectWalk("Android 100 Hz", { fs: 100, seed: 3 }, { covMax: 3.5 });
expectWalk("cepte ters duran telefon", { orient: [2.6, 1.2], seed: 4 }, { covMax: 3.5 });
expectWalk("karşı ayak çok zayıf (%30)", { weak: 0.3, seed: 5 }, { covMax: 4.5 });
expectWalk("yavaş yürüyüş (ALS benzeri)", { step: 0.72, seed: 6 });
expectWalk("hızlı yürüyüş", { step: 0.45, seed: 7 });
expectWalk("yüksek değişkenlik (%6, Huntington benzeri)", { cov: 6, seed: 8 });
expectWalk("başta/sonda 4 s ayakta bekleme", { dur: 70, pre: 4, post: 4, seed: 9 }, { steps: 12, cad: 4 });
expectWalk("asimetrik (%12)", { asym: 12, seed: 10 }, { asymMin: 6 });
expectWalk("koridorda iki dönüş", { turns: [20, 40], seed: 11 }, { cad: 5, covMax: 3.0 });   // gerçek kayıt: dönüşler CoV'u %2,9 → %5,7 şişiriyordu

// ---- reddedilmesi gereken kayıtlar
for (const [name, o] of [["elde sallama 4 Hz", {}], ["çok hızlı sallama 6 Hz", { f: 6, seed: 2 }], ["sert yavaş sallama 2 Hz", { f: 2, amp: 22, seed: 3 }],
                         ["düzensiz titreme", { f: 2.5, jit: 1.6, amp: 4, seed: 4 }], ["masada düz, ritmik", { f: 1.8, amp: 4, flat: true, seed: 5 }],
                         ["yumuşak ritmik sallama 1,8 Hz", { f: 1.8, amp: 4, seed: 6 }]]) {
  test(`reddet: ${name}`, () => { const r = G.analyze(shake(o)); assert.equal(r.ok, false, "sallama yürüyüş sanıldı"); });
}
test("reddet: hareketsiz telefon", () => {
  const S = Array.from({ length: 3600 }, (_, i) => ({ t: i / 60, x: 0, y: 9.81, z: 0 }));
  assert.equal(G.analyze(S).ok, false);
});
test("reddet: çok kısa kayıt", () => { assert.equal(G.analyze(walk({ dur: 12 }).S).ok, false); });
test("bozuk örnekler (NaN) çökertmez", () => {
  const { S } = walk({ seed: 12 }); for (let i = 0; i < S.length; i += 97) S[i].x = NaN;
  assert.ok(G.analyze(S).ok);
});

// ---- yapı taşları
test("bant geçiren filtre: 1,8 Hz geçer, 8 Hz bastırılır", () => {
  const fs = 50, n = 2000, lo = [], hi = [];
  for (let i = 0; i < n; i++) { lo.push(Math.sin(2 * Math.PI * 1.8 * i / fs)); hi.push(Math.sin(2 * Math.PI * 8 * i / fs)); }
  const rms = a => Math.sqrt(G.mean(a.slice(200, -200).map(v => v * v)));
  assert.ok(rms(G.bandpass(lo)) > 0.6, "1,8 Hz zayıfladı");
  assert.ok(rms(G.bandpass(hi)) < 0.1, "8 Hz geçti");
});
test("otokorelasyon: periyodik sinyalde periyot gecikmesinde tepe", () => {
  const x = Array.from({ length: 1000 }, (_, i) => Math.sin(2 * Math.PI * i / 25));
  const r = G.autocorr(x, 60);
  assert.ok(r[25] > 0.95 && r[12] < -0.9);
});

// ---- gerçek iki telefonlu testten çıkan senaryo (13 Ara 2026): karşı ayak vuruşu zayıf ve iki tümsekli
function pocketRealistic(seed) {
  const r = rng(seed); const steps = []; let t = 1, k = 0;
  while (t < 59.5) { steps.push([t, k % 2, 0.35 + 0.5 * r()]); t += 0.555 * (1 + 0.015 * gauss(r)); k++; }
  const S = []; let ts = 0;
  while (ts < 60) {
    let a = 0;
    for (const [s, side, mix] of steps) {
      const d = ts - s; if (d < -0.1 || d > 0.7) continue;
      if (!side) a += 3 * Math.exp(-((d - 0.03) ** 2) / 0.00125) + 1.2 * Math.sin(2 * Math.PI * d / 0.55) * Math.exp(-d / 0.25);
      else a += 0.55 * (mix * 2.2 * Math.exp(-((d - 0.03) ** 2) / 0.0016) + (1 - mix) * 2.2 * Math.exp(-((d - 0.15) ** 2) / 0.0016));
    }
    const n = () => 0.45 * gauss(r);
    S.push({ t: ts, x: 0.3 * a + n(), y: 7.85 + 0.8 * a + n(), z: 5.89 + 0.5 * a + n() }); ts += (1 / 60) * (1 + 0.15 * (r() - 0.5));
  }
  return S;
}
test("gerçekçi cep sinyali: düzensizlik şişmez, asimetri deneysel işaretli", () => {
  for (const seed of [1, 2, 3]) {
    const r = G.analyze(pocketRealistic(seed));
    assert.ok(r.ok);
    assert.ok(r.stride_cov_pct < 2.0, `CoV ${r.stride_cov_pct.toFixed(2)} (gerçek ≈ 1,1)`);
    assert.equal(r.asymmetry_reliable, false);
  }
});
