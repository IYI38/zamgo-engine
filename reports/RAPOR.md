# Zamgo Yakıt Fiyatı Tahmin Motoru — Sonuç Raporu

**Tarih:** Aralık 2026 | **Kapsam:** Türkiye Benzin, Motorin ve LPG (Otogaz) — İstanbul Avrupa Referans Serisi  
**Amaç:** Küresel akaryakıt piyasaları ve döviz kuru hareketlerinden yararlanarak önümüzdeki 3 gün içinde pompa fiyatlarında zam veya indirim oluşup oluşmayacağını tahmin etmek ve Zamgo mobil uygulamasına günlük otomatik güncellenen bir REST API üzerinden servis etmek.

---

## 1. Veri Mimarisi, Saklama ve Sıfır Müdahale Otomasyon

Sistem, karşı ortamda herhangi bir yerel kurulum veya manuel zamanlayıcı gerektirmeyecek şekilde **tak-çalıştır (turnkey) Docker Compose** paketi olarak kurgulanmıştır (`docker compose up -d`). Veriler PostgreSQL (`zamgo_postgres`) üzerinde 4 ilişkisel tabloda (`raw_market_data`, `raw_fuel_prices`, `tax_rates`, `daily_predictions`) UPSERT mantığıyla tutulmaktadır.

| Kaynak | Veri Kapsamı | Tarih Aralığı | Rolü |
| :--- | :--- | :--- | :--- |
| **Yahoo Finance** | Brent (`BZ=F`), USD/TRY (`TRY=X`), RBOB Benzin (`RB=F`), ULSD Motorin (`HO=F`) | 2007–2026 (7.069 gün) | Küresel maliyet ve kur göstergeleri |
| **Opet Arşivi** | İstanbul Avrupa Benzin & Motorin pompa fiyatları | 2022–2026 | Hedef benzin/motorin fiyat serisi | (Petrol Ofisi yahut Shell arşivlerine ulaşılamadığından ötürü OPET tercih edilmiştir.)
| **Aygaz Arşivi** | İstanbul Avrupa LPG (Otogaz) pompa fiyatları | 2013–2026 (5.084 gün) | Hedef LPG serisi (241 değişim günü) | (OPET'ten benzin ve mazot fiyatları çekildiğinden dolayı LPG fiyatları de Opet iştiraki olan AYGAZ'dan çekildi.)
| **ÖTV Referans Tablosu** | Bilinen maktu ÖTV artış günleri (`data/raw/tax_rates.csv`) | 2022–2026 | Vergi şoklarını piyasa sinyallerinden ayırma |

**Otonom Çalışma Döngüsü (`zamgo_scheduler` — TSİ / `Europe/Istanbul`):**
* **Otomatik İlk Kurulum (`Auto-Bootstrap`):** Yeni bir sunucuda boş veritabanı tespit edildiğinde tabloları ve şema sütunlarını oluşturur, geçmiş verileri ve ÖTV tablosunu çeker, son 30 iş gününün geçmiş tahminlerini (`backfill`) ve güncel tahmini otomatik üretir.
* **Günlük & Aylık Güncelleme:** Hafta içi her gün **19:30 TSİ**'de `src/pipeline/daily_run.py` hattını (~10 sn) çalıştırır; ağ kesintisi durumunda 10 dakika arayla en fazla 3 kez yeniden dener. Her ayın ilk iş gününde (`--retrain`) üç modeli taze veriyle otomatik yeniden eğitir.

---

## 2. Gecikme (Lag) ve Piyasa Dinamiği Analizi

2022–2026 verileri üzerinde yapılan korelasyon ve zaman gecikmesi analizi, yakıt türlerine göre iki farklı fiyatlama mekanizması ortaya koymuştur:

* **Benzin ve Motorin (Kısa Vadeli Gecikme):** Pompa değişimleri ham Brent yerine ürün bazlı vadeli fiyatların TL karşılığına (`RBOB × USD/TRY` ve `ULSD × USD/TRY`) tepki vermekte; zirve korelasyon **2–3 gün gecikmeyle** oluşmaktadır. Son 10 günde piyasa maliyeti ile pompaya yansıyan değişim arasındaki farkı ölçen **`10G Cost-Gap`** metriği ve benzin/motorin çapraz maliyet baskısı en güçlü tahminleyiciler olmuştur.
* **LPG / Otogaz (Aylık Sonatrach Döngüsü):** LPG fiyatları ortalama **27,5 günde bir** güncellenmekte; değişimlerin **%56,1'i ayın ilk 5 gününde** (%71,3'ü ilk 10 günde) yoğunlaşmaktadır. Günlük Brent değişiminin korelasyonu sıfıra yakınken (`r ≈ 0,00`), **20–30 günlük Brent penceresi** (`r = +0,38 / +0,41`) ve **5–10 günlük USD/TRY** (`r = +0,30`) belirleyici olmaktadır.

![Gecikme ve LPG Sonatrach Analizi](figures/01_eda_lag_and_sonatrach.png)

---

## 3. Model Mimarisi ve İki Kademeli Karar Kapısı

Maktu ÖTV artış günleri hedef etiketlerden izole edilmiş, tüm modeller **5 katlı `TimeSeriesSplit(gap=4)`** ile zaman sızıntısı olmadan (*out-of-sample*) doğrulanmıştır:

* **Benzin & Motorin (`ensemble_costgap`):** Zam ve indirim için iki ayrı ikili sınıflandırıcı kurulmuş; Lojistik Regresyon (%55) ve düzenlileştirilmiş LightGBM (%45) olasılıkları birleştirilmiştir.
* **LPG (`lgbm_sonatrach`):** Ay başı Sonatrach penceresi ile 30 günlük maliyet makası (`30G Cost-Gap`) arasındaki doğrusal olmayan etkileşimi yakalamak için ikili LightGBM kullanılmıştır.
* **İki Kademeli Sinyal + Cost-Gap Kilidi:** Yanlış push bildirimlerini engellemek amacıyla model olasılığına ek olarak maliyet makası kilidi (`|Cost-Gap| >= %2,0`) uygulanır:
  * **Kademe 1 — Yüksek Güven (`high_confidence`):** Push bildirim eşiği (Benzin/Motorin `0,65`, LPG `0,30`).
  * **Kademe 2 — İzlemede (`monitoring`):** Uygulama içi baskı göstergesi (Benzin/Motorin `0,45`, LPG `0,22`).

![Out-of-Sample ROC Eğrileri](figures/02_roc_curves.png)

---

## 4. Sayısal Geçmiş Testi (Out-of-Sample Backtest)

Modelin eğitimde **hiç görmediği** 2022 sonu – Aralık 2026 dönemindeki (~4 yıl / 1.050+ iş günü) dışsal doğrulama performansı aşağıdadır.

### 4.1 Genel Performans ve Alarm Özeti

| Yakıt | Test Günü | Naive Doğruluk | Ort. ROC-AUC (Zam / İnd.) | Kademe 1 Doğruluk | Kademe 1 Alarm İsabeti | Kademe 2 Doğruluk | Kademe 2 Alarm İsabeti |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Benzin** | 1.050 | %75,5 | **0,8331** (0,816 / 0,850) | %76,4 | **%56,8** (25 / 44) | %76,6 | %53,0 (61 / 115) |
| **Motorin** | 1.050 | %67,9 | **0,8466** (0,827 / 0,866) | %70,4 | **%77,8** (35 / 45) | %72,2 | %61,5 (110 / 179) |
| **LPG** | 1.065 | %89,1 | **0,8272** (0,858 / 0,797) | %89,7 | **%61,1** (11 / 18) | %89,3 | %45,5 (20 / 44) |

### 4.2 Sınıf Bazlı Kesin Sayılar (Kaç Zam/İndirim Doğru, Kaçı Yanlış?)

| Yakıt & Kademe | Yön | Gerçek Olay | Model Tahmini | Doğru (TP) | Yanlış Alarm (FP) | Kaçırılan (FN) | İsabet (Precision) | Yakalama (Recall) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Benzin — Kademe 1 (Push)** | Zam | 140 | 21 | **10** | 11 | 130 | %47,6 | %7,1 |
| **Benzin — Kademe 1 (Push)** | İndirim | 117 | 23 | **15** | 8 | 102 | %65,2 | %12,8 |
| **Benzin — Kademe 2 (İzlemede+)** | Zam | 140 | 56 | **25** | 31 | 115 | %44,6 | %17,9 |
| **Benzin — Kademe 2 (İzlemede+)** | İndirim | 117 | 59 | **36** | 23 | 81 | %61,0 | %30,8 |
| **Motorin — Kademe 1 (Push)** | Zam | 176 | 11 | **10** | 1 | 166 | **%90,9** | %5,7 |
| **Motorin — Kademe 1 (Push)** | İndirim | 161 | 34 | **25** | 9 | 136 | **%73,5** | %15,5 |
| **Motorin — Kademe 2 (İzlemede+)** | Zam | 176 | 69 | **43** | 26 | 133 | %62,3 | %24,4 |
| **Motorin — Kademe 2 (İzlemede+)** | İndirim | 161 | 110 | **67** | 43 | 94 | %60,9 | %41,6 |
| **LPG — Kademe 1 (Push)** | Zam | 82 | 18 | **11** | 7 | 71 | **%61,1** | %13,4 |
| **LPG — Kademe 1 (Push)** | İndirim | 34 | 0 | **0** | 0 | 34 | %0,0 | %0,0 |
| **LPG — Kademe 2 (İzlemede+)** | Zam | 82 | 43 | **20** | 23 | 62 | %46,5 | %24,4 |
| **LPG — Kademe 2 (İzlemede+)** | İndirim | 34 | 1 | **0** | 1 | 34 | %0,0 | %0,0 |

![Out-of-Sample Karmaşıklık Matrisleri](figures/03_confusion_matrices.png)

![Son Test Dilimi Canlı Senaryo Doğrulaması](figures/04_out_of_sample_timeline.png)

---

## 5. Zamgo Mobil Uygulama Entegrasyonu (API Özeti)

FastAPI servisi (`zamgo_api`, port `8000`, CORS etkin) mobil uygulamanın ihtiyaç duyduğu yön (`zam` / `indirim` / `sabit`), olasılık, beklenen tarih, güncel pompa fiyatı ve maliyet etkenini tek JSON yanıtında sunar:

* `GET /health` — Veritabanı bağlantısı, son tahmin tarihi ve aktif yakıt listesi.
* `GET /predictions/latest` — Benzin, motorin ve LPG için son iş günü tahminleri + güncel TL/L pompa fiyatları.
* `GET /predictions/history/{fuel_type}?days=30` — Seçilen yakıt için 1–90 iş günlük geçmiş tahmin serisi.
* **İstemci Bildirim Kuralı:** `confidence_tier == "high_confidence"` → push bildirimi; `"monitoring"` → uygulama içi bilgi rozeti; `"none"` → sabit görünüm. *(Detaylı örnek istek/yanıtlar `docs/API.md` ve `/docs` Swagger arayüzündedir.)*

---

## 6. Değerlendirme, Sınırlamalar ve Sonraki Adımlar

* **Güçlü Yön:** Kademe 1'de toplam 107 alarmın yalnızca 6'sı ters yönde gerçekleşmiştir. Motorin zam bildirimlerindeki **%90,9 isabet** (10 doğru / 1 yanlış) ve toplam **%77,8 alarm isabeti**, mobil kullanıcıya yüksek güvenilirlikli uyarı sağlamaktadır.
* **Bilinen Sınırlamalar:**
  1. Pompa fiyatlarını belirleyen **CIF Akdeniz (Platts)** ve **Sonatrach propan/bütan** bültenleri ücretli olduğundan uluslararası vadeli kontratlar (`RB=F`, `HO=F`, `BZ=F`) proxy olarak kullanılmıştır.
  2. LPG indirimleri çok nadir gerçekleştiği için (1.065 iş gününde 34 gün) indirim modeli sıralamada başarılı olsa da (`0,7969 AUC`) sabit `0,22/0,30` eşiklerini aşamamıştır; sonraki sürümde LPG indirim için bağımsız bir alt eşik kalibre edilebilir.
  3. Kademe 1 kasıtlı olarak muhafazakâr tutulmuştur; canlı kullanıcı geri bildirimine göre `Kademe 2` eşikleri uygulama içi gösterge olarak ölçeklenebilir.

  # Faydalı Operasyon Komutları

  1. # Günlük veri + tahmin akışını elle tetikleme
docker compose exec api python -m src.pipeline.daily_run

  2. # 3 yakıt modelini güncel verilerle yeniden eğitme
docker compose exec api python -m src.pipeline.daily_run --retrain

  3. # Out-of-sample geçmiş testi ve rapor grafiklerini yeniden üretme (yerel .venv)
python -m src.models.backtest_report