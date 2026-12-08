# Zamgo Yakıt Fiyatı Tahmin Motoru

Türkiye **benzin, motorin ve LPG (otogaz)** pompa fiyatları için küresel emtia ve kur hareketlerinden 3 gün önceden zam/indirim sinyali üreten, kendi kendine güncellenen makine öğrenmesi ve FastAPI backend servisi.

## Öne Çıkan Özellikler

* **Sıfır Müdahale Docker Paketi:** Tek komutla (`docker compose up -d`) PostgreSQL, FastAPI ve otonom zamanlayıcı ayağa kalkar. Boş veritabanı algılandığında şema, geçmiş veriler ve son 30 iş günlük tahminler otomatik kurulur.
* **Otomatik Günlük & Aylık Akış:** `zamgo_scheduler` servisi her iş günü **19:30 TSİ**'de piyasa ve pompa verilerini güncelleyip yeni tahmin üretir; her ayın ilk iş gününde 3 modeli yeniden eğitir (`--retrain`).
* **Yakıt Bazlı Mimari:**
  * **Benzin & Motorin (`ensemble_costgap`):** Ürün bazlı vadeli fiyatlar (`RBOB`, `ULSD`), `10G Cost-Gap` ve çapraz yakıt baskısı kullanan 2x İkili Ensemble (`%55 Logistic Regression + %45 LightGBM`).
  * **LPG (`lgbm_sonatrach`):** Aylık Sonatrach fiyatlama takvimi ve `30G Cost-Gap` kullanan 2x İkili LightGBM.
* **İki Kademeli Bildirim Kapısı:** Yanlış push bildirimlerini engellemek için olasılık eşiğine ek olarak `|Cost-Gap| >= %2,0` kilidi uygulanır (`high_confidence` ve `monitoring`).

---

## Hızlı Başlangıç (Karşı Ortam / Mobil Ekip)

Ön koşul olarak yalnızca **Docker Desktop** (veya Docker Engine + Compose) yeterlidir. `.env` dosyası oluşturmak isteğe bağlıdır; varsayılan değerlerle doğrudan çalışır.

```bash
git clone <https://github.com/IYI38/zamgo-engine>
cd zamgo-engine
docker compose up -d --build
```

İlk açılışta `zamgo_scheduler` boş veritabanını tespit edip geçmiş verileri ve ilk tahminleri otomatik yükler (yaklaşık 1–2 dakika). Durumu izlemek için:

```bash
docker compose logs -f scheduler
```

Hazır olduğunda servis adresleri:
* **Tahmin API'si:** `http://localhost:8000/predictions/latest`
* **Swagger UI:** `http://localhost:8000/docs`
* **Sağlık Kontrolü:** `http://localhost:8000/health`
* **Veritabanı Arayüzü (Adminer):** `http://localhost:8080`

> Tüm uç noktalar, örnek JSON yanıtları ve mobil bildirim kuralları için [`docs/API.md`](docs/API.md) dosyasına bakın.

---

## Dışsal Geçmiş Testi Özeti (Out-of-Sample Backtest)

5 katlı `TimeSeriesSplit(gap=4)` doğrulaması (2022 sonu – Aralık 2026, 1.050+ iş günü, ÖTV artış günleri izole edilmiş):

| Yakıt | Ort. ROC-AUC (Zam / İnd.) | Naive Doğruluk | Kademe 1 Doğruluk | Kademe 1 Alarm İsabeti | Kademe 2 Alarm İsabeti |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Benzin** | **0,8331** (0,816 / 0,850) | %75,5 | %76,4 | **%56,8** (25 / 44) | %53,0 (61 / 115) |
| **Motorin** | **0,8466** (0,827 / 0,866) | %67,9 | %70,4 | **%77,8** (35 / 45) | %61,5 (110 / 179) |
| **LPG** | **0,8272** (0,858 / 0,797) | %89,1 | %89,7 | **%61,1** (11 / 18) | %45,5 (20 / 44) |

Detaylı gecikme analizi, sınıf bazlı Confusion Matrix sayıları ve 4 grafik için [`reports/RAPOR.md`](reports/RAPOR.md) raporuna bakın.

---

## Proje Yapısı

```text
zamgo-engine/
├── artifacts/               # Eğitilmiş .joblib modelleri (benzin, motorin, lpg)
├── data/raw/tax_rates.csv   # Maktu ÖTV değişiklik referans tablosu
├── docs/API.md              # Mobil ekip için kısa REST API dokümanı
├── reports/
│   ├── RAPOR.md             # 1–2 sayfalık grafikli sonuç raporu
│   ├── backtest_summary.json
│   └── figures/             # Analiz, ROC, Confusion Matrix ve zaman serisi grafikleri
├── src/
│   ├── api/                 # FastAPI servisi ve Pydantic şemaları
│   ├── collectors/          # Yahoo Finance, Opet, Aygaz ve ÖTV toplayıcıları
│   ├── db/                  # PostgreSQL bağlantı ve şema kurulumu
│   ├── models/              # Feature mühendisliği, eğitim, tahmin, backfill ve backtest
│   └── pipeline/            # Tek komutluk daily_run.py ve otonom scheduler.py
├── docker-compose.yml       # postgres + adminer + api + scheduler
├── Dockerfile
├── .env.example
└── requirements.txt
```

## Faydalı Operasyon Komutları

```bash
# Günlük veri + tahmin akışını elle tetikleme
docker compose exec api python -m src.pipeline.daily_run

# 3 yakıt modelini güncel verilerle yeniden eğitme
docker compose exec api python -m src.pipeline.daily_run --retrain

# Out-of-sample geçmiş testi ve rapor grafiklerini yeniden üretme (yerel .venv)
python -m src.models.backtest_report
```