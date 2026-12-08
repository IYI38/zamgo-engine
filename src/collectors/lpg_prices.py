import argparse
import base64
import json
import re
import time
import uuid
from datetime import date
import pandas as pd
import requests
from psycopg2.extras import execute_values
from src.db.connection import get_engine

PAGE_URL = "https://www.aygaz.com.tr/fiyatlar/otogaz/istanbul-avrupa"
PROXY_URL = "https://www.aygaz.com.tr/api/proxy?type=Njc%3D"
CITY_ID = "341"  # Istanbul (Avrupa)

BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8",
    "Referer": PAGE_URL,
}


def encode_params(city_id: str, validity_date: str) -> str:
    payload = json.dumps(
        {"cityId": city_id, "validityDate": validity_date},
        separators=(",", ":"),
    )
    return base64.b64encode(payload.encode("utf-8")).decode("ascii")


def init_session_and_dates() -> tuple[requests.Session, list[tuple[pd.Timestamp, str]], str, str]:
    session = requests.Session()
    session.headers.update(BASE_HEADERS)

    resp = session.get(PAGE_URL, timeout=20)
    resp.raise_for_status()

    match = re.search(
        r'id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        resp.text,
        flags=re.DOTALL,
    )
    if not match:
        raise RuntimeError("__NEXT_DATA__ blogu bulunamadi.")

    page_props = json.loads(match.group(1))["props"]["pageProps"]
    raw_dates = page_props.get("expiryDates", [])
    if not raw_dates:
        raise RuntimeError("Aygaz expiryDates listesi bos dondu.")

    parsed = []
    for item in raw_dates:
        val = item.get("value")
        if val:
            parsed.append((pd.Timestamp(val).normalize(), val))
    parsed.sort(key=lambda x: x[0])

    cookies = session.cookies.get_dict()
    device_token = cookies.get("device-token") or str(uuid.uuid4())
    session_token = cookies.get("session-token", "")

    return session, parsed, device_token, session_token


def fetch_price_for_date(
    session: requests.Session,
    dt_str: str,
    device_token: str,
    session_token: str,
    retries: int = 3,
) -> float | None:
    headers = {
        "Accept": "application/json, text/plain, */*",
        "X-CALL-TYPE": "67",
        "X-DEVICE-TOKEN": device_token,
        "X-PARAMS": encode_params(CITY_ID, dt_str),
    }
    if session_token:
        headers["X-SessionToken"] = session_token

    for attempt in range(1, retries + 1):
        try:
            r = session.get(PROXY_URL, headers=headers, timeout=15)
            if r.status_code == 200:
                payload = r.json()
                data = payload.get("Data") or {}
                if payload.get("IsSuccess") and data.get("Price") is not None:
                    return float(data["Price"])
        except requests.RequestException:
            pass
        time.sleep(0.4 * attempt)

    return None


def build_lpg_dataframe(recent_days: int | None = None) -> tuple[pd.DataFrame, int]:
    session, all_dates, device_token, session_token = init_session_and_dates()
    today_ts = pd.Timestamp(date.today())

    cutoff_ts = None
    if recent_days is not None:
        cutoff_ts = today_ts - pd.Timedelta(days=recent_days)
        in_window = [d for d in all_dates if d[0] >= cutoff_ts]
        before_window = [d for d in all_dates if d[0] < cutoff_ts]
        # ffill baslangic fiyati icin pencere oncesindeki en son degisim gununu de al
        target_dates = ([before_window[-1]] if before_window else []) + in_window
        print(
            f"Son {recent_days} gunluk Aygaz LPG fiyatlari cekiliyor "
            f"({len(target_dates)} degisim noktasi)..."
        )
    else:
        target_dates = all_dates
        print(
            f"Tum Aygaz LPG arsivi cekiliyor "
            f"({target_dates[0][0].date()} -> {target_dates[-1][0].date()}, {len(target_dates)} degisim gunu)..."
        )

    rows = []
    failed = 0
    total = len(target_dates)

    for idx, (ts, raw_val) in enumerate(target_dates, start=1):
        price = fetch_price_for_date(session, raw_val, device_token, session_token)
        if price is not None:
            rows.append({"date": ts, "price_try": round(price, 4)})
        else:
            failed += 1

        if idx % 40 == 0 or idx == total:
            print(f"  Ilerleme: {idx}/{total} (basarili: {len(rows)}, hatali: {failed})")

    if not rows:
        raise RuntimeError("Hicbir LPG fiyat kaydi cekilemedi.")

    change_df = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .set_index("date")
    )

    end_ts = max(change_df.index.max(), today_ts)
    full_range = pd.date_range(start=change_df.index.min(), end=end_ts, freq="D")
    daily_df = change_df.reindex(full_range).ffill()

    if cutoff_ts is not None:
        daily_df = daily_df[daily_df.index >= cutoff_ts]

    daily_df = daily_df.reset_index().rename(columns={"index": "date"})
    return daily_df, len(change_df)


def save_lpg_prices(df: pd.DataFrame) -> int:
    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        cursor = raw_conn.cursor()

        # Tablo sutunlarini ve unique anahtari dinamik dogrula
        cursor.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'raw_fuel_prices'
            """
        )
        existing_cols = {row[0] for row in cursor.fetchall()}

        cursor.execute(
            """
            SELECT tc.constraint_name, kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_name = 'raw_fuel_prices'
              AND tc.constraint_type IN ('PRIMARY KEY', 'UNIQUE')
            ORDER BY tc.constraint_name, kcu.ordinal_position
            """
        )
        constraints: dict[str, list[str]] = {}
        for cname, col in cursor.fetchall():
            constraints.setdefault(cname, []).append(col)

        conflict_cols = ["date", "fuel_type"]
        for cols in constraints.values():
            if {"date", "fuel_type"}.issubset(set(cols)):
                conflict_cols = cols
                break

        insert_cols = ["date", "fuel_type", "price_try"]
        if "city" in existing_cols:
            insert_cols.append("city")
        if "source" in existing_cols:
            insert_cols.append("source")

        records = []
        for row in df.itertuples(index=False):
            rec = [row.date.date(), "lpg", float(row.price_try)]
            if "city" in existing_cols:
                rec.append("istanbul_avrupa")
            if "source" in existing_cols:
                rec.append("aygaz")
            records.append(tuple(rec))

        placeholders = ", ".join(["%s"] * len(insert_cols))
        col_list = ", ".join(insert_cols)
        conflict_str = ", ".join(conflict_cols)

        update_parts = ["price_try = EXCLUDED.price_try"]
        if "source" in existing_cols and "source" not in conflict_cols:
            update_parts.append("source = EXCLUDED.source")

        if "updated_at" in existing_cols:
            col_list += ", updated_at"
            placeholders += ", CURRENT_TIMESTAMP"
            update_parts.append("updated_at = CURRENT_TIMESTAMP")

        upsert_sql = f"""
            INSERT INTO raw_fuel_prices ({col_list})
            VALUES %s
            ON CONFLICT ({conflict_str}) DO UPDATE SET
                {', '.join(update_parts)};
        """

        execute_values(cursor, upsert_sql, records, template=f"({placeholders})")
        raw_conn.commit()
        cursor.close()
    finally:
        raw_conn.close()

    return len(records)


def run():
    parser = argparse.ArgumentParser(description="Aygaz Istanbul Avrupa LPG fiyat toplayicisi")
    parser.add_argument(
        "--recent",
        type=int,
        default=None,
        help="Sadece son N gunluk fiyatlari cek (gunluk guncelleme icin).",
    )
    args = parser.parse_args()

    df, change_count = build_lpg_dataframe(recent_days=args.recent)
    saved = save_lpg_prices(df)

    print(f"\nBasarili! Toplam {saved} gunluk LPG satiri veritabanina kaydedildi.")
    print(f"Degisim gunu: {change_count} | Tarih araligi: {df['date'].min().date()} -> {df['date'].max().date()}")
    print("\nIlk 3 gun:")
    print(df.head(3).to_string(index=False))
    print("\nSon 5 gun:")
    print(df.tail(5).to_string(index=False))


if __name__ == "__main__":
    run()