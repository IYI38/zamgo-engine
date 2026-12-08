import argparse
import time
from datetime import date, timedelta
import pandas as pd
import requests
from psycopg2.extras import execute_values
from src.db.connection import get_engine

URL = "https://api.opet.com.tr/api/fuelprices/prices/archive"
DISTRICT_CODE = "934015"  # Istanbul Avrupa
CITY = "istanbul_avrupa"
SOURCE = "opet"

HEADERS = {
    "accept": "*/*",
    "accept-language": "tr-TR",
    "channel": "Web",
    "origin": "https://www.opet.com.tr",
    "user-agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}


def extract_daily_fuels(prices_list: list[dict]) -> dict[str, float]:
    """Bir gunun urun listesinden gecerli benzin ve motorin fiyatini ayiklar."""
    valid = [p for p in prices_list if (p.get("amount") or 0) > 0]

    benzin = None
    motorin = None

    # 1) Benzin: oncelik A100 (Kursunsuz Benzin 95)
    for p in valid:
        if p.get("productCode") == "A100":
            benzin = float(p["amount"])
            break
    if benzin is None:
        for p in valid:
            name = (p.get("productName") or "").lower()
            if "benzin" in name or "kurşunsuz" in name:
                benzin = float(p["amount"])
                break

    # 2) Motorin: oncelik A121 (Motorin UltraForce), yoksa A128 veya diger motorin
    for code in ("A121", "A128"):
        for p in valid:
            if p.get("productCode") == code:
                motorin = float(p["amount"])
                break
        if motorin is not None:
            break
    if motorin is None:
        for p in valid:
            name = (p.get("productName") or "").lower()
            if "motorin" in name:
                motorin = float(p["amount"])
                break

    result = {}
    if benzin is not None:
        result["benzin"] = round(benzin, 2)
    if motorin is not None:
        result["motorin"] = round(motorin, 2)
    return result


def fetch_opet_history(start_date: date, end_date: date) -> pd.DataFrame:
    """Opet API'sinden 90'ar gunluk parcalar halinde fiyat gecmisini ceker."""
    session = requests.Session()
    session.headers.update(HEADERS)

    rows = []
    current = start_date
    total_chunks = ((end_date - start_date).days // 90) + 1
    chunk_no = 0

    while current <= end_date:
        chunk_no += 1
        chunk_end = min(current + timedelta(days=89), end_date)
        params = {
            "DistrictCode": DISTRICT_CODE,
            "StartDate": f"{current.isoformat()}T00:00:00.000Z",
            "EndDate": f"{chunk_end.isoformat()}T23:59:59.000Z",
            "IncludeAllProducts": "true",
        }

        try:
            resp = session.get(URL, params=params, timeout=20)
        except requests.RequestException as exc:
            print(f"  [Uyari] {current} -> {chunk_end} ag hatasi: {exc}")
            current = chunk_end + timedelta(days=1)
            continue

        if resp.status_code == 200:
            data = resp.json()
            for item in data:
                # Saat dilimi kaymasi olmamasi icin sadece YYYY-MM-DD kismini aliyoruz
                day_str = item["day"][:10]
                fuels = extract_daily_fuels(item.get("prices", []))
                if fuels:
                    fuels["date"] = pd.Timestamp(day_str)
                    rows.append(fuels)
            print(
                f"  [{chunk_no}/{total_chunks}] {current} -> {chunk_end}: "
                f"{len(data)} degisim gunu bulundu."
            )
        elif resp.status_code == 404:
            print(f"  [{chunk_no}/{total_chunks}] {current} -> {chunk_end}: Kayit yok (atlandi).")
        else:
            print(
                f"  [{chunk_no}/{total_chunks}] {current} -> {chunk_end}: "
                f"HTTP {resp.status_code}"
            )

        current = chunk_end + timedelta(days=1)
        time.sleep(0.2)

    if not rows:
        raise ValueError("Opet API'sinden hic fiyat verisi cekilemedi.")

    df = pd.DataFrame(rows).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")

    # Fiyat degismeyen ara gunleri bir onceki gecerli fiyatla doldur
    full_range = pd.date_range(start=df.index.min(), end=pd.Timestamp(end_date), freq="D")
    df = df.reindex(full_range).ffill()
    df.index.name = "date"
    return df.reset_index()


def save_fuel_prices(df: pd.DataFrame) -> int:
    records = []
    for row in df.itertuples(index=False):
        day = row.date.date()
        if pd.notna(getattr(row, "benzin", None)):
            records.append((day, "benzin", float(row.benzin), CITY, SOURCE))
        if pd.notna(getattr(row, "motorin", None)):
            records.append((day, "motorin", float(row.motorin), CITY, SOURCE))

    upsert_sql = """
        INSERT INTO raw_fuel_prices (date, fuel_type, price_try, city, source, updated_at)
        VALUES %s
        ON CONFLICT (date, fuel_type, city, source) DO UPDATE SET
            price_try = EXCLUDED.price_try,
            updated_at = CURRENT_TIMESTAMP;
    """

    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        cursor = raw_conn.cursor()
        execute_values(
            cursor,
            upsert_sql,
            records,
            template="(%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)",
        )
        raw_conn.commit()
        cursor.close()
    finally:
        raw_conn.close()

    return len(records)


def run(days_back: int | None = None):
    today = date.today()
    if days_back is not None:
        start = today - timedelta(days=days_back)
        print(f"Son {days_back} gunluk Opet fiyatlari cekiliyor ({start} -> {today})...")
    else:
        start = date(2012, 1, 1)
        print(f"Opet tum arsiv taraniyor ({start} -> {today})...")

    df = fetch_opet_history(start, today)
    count = save_fuel_prices(df)

    print(f"\nBasarili! Toplam {count} satir (benzin + motorin) veritabanina kaydedildi.")
    print(f"Gun sayisi: {len(df)} | Tarih araligi: {df['date'].min().date()} -> {df['date'].max().date()}")
    print("\nIlk 3 gun:")
    print(df.head(3).to_string(index=False))
    print("\nSon 5 gun:")
    print(df.tail(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recent",
        type=int,
        default=None,
        help="Sadece son N gunu cekmek icin (orn: --recent 30)",
    )
    args = parser.parse_args()
    run(days_back=args.recent)