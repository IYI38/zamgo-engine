# Zamgo Fuel Prediction API — Kısa Entegrasyon Dokümanı (v1.0.0)

**Base URL (Yerel / Docker):** `http://localhost:8000`  
**İnteraktif Swagger UI:** `GET /docs` | **OpenAPI JSON:** `GET /openapi.json`  
**CORS:** Tüm origin'ler için `GET` istekleri açıktır.

---

## 1. Sistem Sağlığı — `GET /health`

Veritabanı bağlantısını, son tahmin tarihini ve aktif yakıt listesini kontrol eder.

```bash
curl -s http://localhost:8000/health