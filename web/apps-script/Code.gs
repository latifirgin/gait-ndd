/**
 * Adım – ölçüm toplama uç noktası (Google Apps Script, Web App).
 *
 * KURULUM (bir kez):
 *  1. Google Drive'da yeni bir E-Tablo açın: "Adım Ölçümleri".
 *  2. Uzantılar › Apps Script › bu dosyanın tamamını Code.gs'ye yapıştırın › Kaydet.
 *  3. Üstteki fonksiyon listesinden "kurulum" seçip Çalıştır'a basın (izin isteyecek; kabul edin).
 *  4. Dağıt › Yeni dağıtım › Tür: Web uygulaması
 *       Şu kullanıcı olarak çalıştır: Ben     Erişimi olanlar: Herkes
 *     › Dağıt › çıkan "Web uygulaması URL'si"ni kopyalayın.
 *
 * GÜVENLİK
 *  - Bu kod yalnızca YAZAR (doPost). Tablodaki hiçbir veriyi dışarı VERMEZ (doGet bilgi döndürmez).
 *  - Tabloyu yalnızca siz (ve paylaştığınız kişiler) görebilirsiniz.
 *  - Gelen her alan tür ve aralık açısından denetlenir; isim / serbest metin kabul edilmez.
 *  - Aynı katılımcı kodundan dakikada en fazla 3 gönderim kabul edilir (basit kötüye kullanım sınırı).
 */

const SHEET_NAME = "Ölçümler";
const COLUMNS = [
  ["alindi",              "Alındı (sunucu zamanı)"],
  ["katilimci",           "Katılımcı kodu"],
  ["olcum_zamani",        "Ölçüm zamanı (cihaz)"],
  ["surum",               "Uygulama sürümü"],
  ["platform",            "Platform"],
  ["analiz_sn",           "Analiz edilen süre (sn)"],
  ["adim",                "Adım sayısı"],
  ["tempo",               "Tempo (adım/dk)"],
  ["adim_sure",           "Adım süresi (sn)"],
  ["stride_sure",         "Adım çifti süresi (sn)"],
  ["duzensizlik",         "Adım düzensizliği CoV (%)"],
  ["asimetri",            "Sol-sağ dengesizliği (%)"],
  ["duzenlilik",          "Düzenlilik (0-1)"],
  ["simetri_orani",       "Simetri oranı"],
  ["kurtosis",            "Sinyal basıklığı"],
  ["riza_surum",          "Rıza metni sürümü"],
];
// alan → [min, max] (sayısal alanlar)
const RANGES = {
  analiz_sn: [5, 600], adim: [5, 2000], tempo: [30, 220], adim_sure: [0.2, 2], stride_sure: [0.4, 4],
  duzensizlik: [0, 100], asimetri: [0, 100], duzenlilik: [-1, 1], simetri_orani: [-5, 5], kurtosis: [0, 100],
};

function kurulum() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const sh = ss.getSheetByName(SHEET_NAME) || ss.insertSheet(SHEET_NAME);
  sh.getRange(1, 1, 1, COLUMNS.length).setValues([COLUMNS.map(c => c[1])]).setFontWeight("bold").setBackground("#DCEBE7");
  sh.setFrozenRows(1);
  sh.autoResizeColumns(1, COLUMNS.length);
  // Düzensizlik sütununda renk: ≤3 yeşil, 3–5 sarı, >5 kırmızı
  const col = COLUMNS.findIndex(c => c[0] === "duzensizlik") + 1;
  const rng = sh.getRange(2, col, 5000, 1);
  sh.setConditionalFormatRules([
    SpreadsheetApp.newConditionalFormatRule().whenNumberLessThanOrEqualTo(3).setBackground("#DCEBE7").setRanges([rng]).build(),
    SpreadsheetApp.newConditionalFormatRule().whenNumberBetween(3.0001, 5).setBackground("#F7EBD3").setRanges([rng]).build(),
    SpreadsheetApp.newConditionalFormatRule().whenNumberGreaterThan(5).setBackground("#F5DEDB").setRanges([rng]).build(),
  ]);
}

function doGet() {
  return json({ ok: true, info: "Adım uç noktası çalışıyor. Veri okuma kapalıdır." });
}

function doPost(e) {
  try {
    const body = e && e.postData && e.postData.contents;
    if (!body || body.length > 4000) return json({ ok: false, error: "geçersiz istek" });
    const d = JSON.parse(body);
    const v = validate(d);
    if (!v.ok) return json({ ok: false, error: v.error });

    // basit hız sınırı: aynı koddan dakikada 3 gönderim
    const cache = CacheService.getScriptCache(), key = "rl_" + d.katilimci, n = Number(cache.get(key) || 0);
    if (n >= 3) return json({ ok: false, error: "çok sık gönderim" });
    cache.put(key, String(n + 1), 60);

    const lock = LockService.getScriptLock(); lock.waitLock(5000);
    try {
      const sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_NAME);
      if (!sh) return json({ ok: false, error: "kurulum yapılmamış" });
      sh.appendRow(COLUMNS.map(([k]) => k === "alindi" ? new Date() : d[k]));
    } finally { lock.releaseLock(); }
    return json({ ok: true });
  } catch (err) {
    return json({ ok: false, error: "sunucu hatası" });
  }
}

function validate(d) {
  if (!d || typeof d !== "object") return { ok: false, error: "veri yok" };
  if (d.riza !== true) return { ok: false, error: "açık rıza yok" };
  if (!/^K-[A-Z0-9]{4,8}$/.test(String(d.katilimci || ""))) return { ok: false, error: "katılımcı kodu geçersiz" };
  if (isNaN(Date.parse(d.olcum_zamani))) return { ok: false, error: "zaman geçersiz" };
  if (!/^v\d+\.\d+$/.test(String(d.surum || ""))) return { ok: false, error: "sürüm geçersiz" };
  if (!/^(ios|android|diger)$/.test(String(d.platform || ""))) return { ok: false, error: "platform geçersiz" };
  if (!/^r\d+$/.test(String(d.riza_surum || ""))) return { ok: false, error: "rıza sürümü geçersiz" };
  for (const [k, [lo, hi]] of Object.entries(RANGES)) {
    const x = d[k];
    if (typeof x !== "number" || !isFinite(x) || x < lo || x > hi) return { ok: false, error: k + " geçersiz" };
  }
  return { ok: true };
}

function json(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}
