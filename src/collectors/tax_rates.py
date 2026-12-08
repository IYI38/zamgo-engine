from pathlib import Path
import pandas as pd
from psycopg2.extras import execute_values
from src.db.connection import get_engine

CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "tax_rates.csv"


def load_tax_rates(csv_path: Path = CSV_PATH) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV dosyasi bulunamadi: {csv_path}")

    df = pd.read_csv(csv_path)
    df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.date

    records = [
        (
            row.effective_date,
            str(row.fuel_type).strip().lower(),
            float(row.otv_try),
            float(row.kdv_rate),
            str(row.note) if pd.notna(row.note) else None,
        )
        for row in df.itertuples(index=False)
    ]

    upsert_sql = """
        INSERT INTO tax_rates (effective_date, fuel_type, otv_try, kdv_rate, note)
        VALUES %s
        ON CONFLICT (effective_date, fuel_type) DO UPDATE SET
            otv_try = EXCLUDED.otv_try,
            kdv_rate = EXCLUDED.kdv_rate,
            note = EXCLUDED.note;
    """

    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        cursor = raw_conn.cursor()
        execute_values(cursor, upsert_sql, records)
        raw_conn.commit()
        cursor.close()
    finally:
        raw_conn.close()

    return len(records)


def run():
    count = load_tax_rates()
    print(f"Basarili! Toplam {count} OTV/KDV kaydi tax_rates tablosuna yuklendi.")


if __name__ == "__main__":
    run()