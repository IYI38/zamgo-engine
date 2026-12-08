from datetime import date
import pandas as pd
import yfinance as yf
from psycopg2.extras import execute_values
from src.db.connection import get_engine


def fetch_series(ticker: str) -> pd.Series:
    """Yahoo Finance uzerinden mevcut en uzun gunluk kapanis verisini ceker."""
    data = yf.Ticker(ticker).history(period="max", interval="1d")
    if data.empty:
        raise ValueError(f"{ticker} icin veri cekilemedi.")

    series = data["Close"].dropna().copy()
    idx = pd.to_datetime(series.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    series.index = idx.normalize()
    return series[~series.index.duplicated(keep="last")]


def build_market_dataframe() -> pd.DataFrame:
    print("Piyasa verileri cekiliyor (BZ=F, TRY=X, RB=F, HO=F)...")
    brent = fetch_series("BZ=F")
    usd_try = fetch_series("TRY=X")
    rbob = fetch_series("RB=F")
    ulsd = fetch_series("HO=F")

    common_start = max(
        brent.index.min(),
        usd_try.index.min(),
        rbob.index.min(),
        ulsd.index.min(),
    )
    end_dt = max(
        brent.index.max(),
        usd_try.index.max(),
        rbob.index.max(),
        ulsd.index.max(),
        pd.Timestamp(date.today()),
    )

    full_range = pd.date_range(start=common_start, end=end_dt, freq="D")
    df = pd.DataFrame(
        {
            "brent_usd": brent,
            "usd_try": usd_try,
            "rbob_usd": rbob,
            "ulsd_usd": ulsd,
        }
    ).reindex(full_range)

    df = df.ffill().bfill()

    df["brent_usd"] = df["brent_usd"].round(4)
    df["usd_try"] = df["usd_try"].round(4)
    df["brent_try"] = (df["brent_usd"] * df["usd_try"]).round(4)
    df["rbob_usd"] = df["rbob_usd"].round(4)
    df["ulsd_usd"] = df["ulsd_usd"].round(4)

    return df.reset_index().rename(columns={"index": "date"})


def save_market_data(df: pd.DataFrame) -> int:
    records = [
        (
            row.date.date(),
            float(row.brent_usd),
            float(row.usd_try),
            float(row.brent_try),
            float(row.rbob_usd),
            float(row.ulsd_usd),
        )
        for row in df.itertuples(index=False)
    ]

    upsert_sql = """
        INSERT INTO raw_market_data (
            date, brent_usd, usd_try, brent_try, rbob_usd, ulsd_usd, updated_at
        )
        VALUES %s
        ON CONFLICT (date) DO UPDATE SET
            brent_usd = EXCLUDED.brent_usd,
            usd_try = EXCLUDED.usd_try,
            brent_try = EXCLUDED.brent_try,
            rbob_usd = EXCLUDED.rbob_usd,
            ulsd_usd = EXCLUDED.ulsd_usd,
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
            template="(%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)",
        )
        raw_conn.commit()
        cursor.close()
    finally:
        raw_conn.close()

    return len(records)


def run():
    df = build_market_dataframe()
    count = save_market_data(df)
    print(f"\nBasarili! Toplam {count} gunluk piyasa verisi (RBOB/ULSD dahil) kaydedildi.")
    print(f"Tarih araligi: {df['date'].min().date()} -> {df['date'].max().date()}")
    print("\nSon 3 gun:")
    print(df.tail(3).to_string(index=False))


if __name__ == "__main__":
    run()