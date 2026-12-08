from pathlib import Path
from src.db.connection import get_engine


def init_db():
    schema_path = Path(__file__).parent / "schema.sql"
    sql_script = schema_path.read_text(encoding="utf-8")

    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        cursor = raw_conn.cursor()
        cursor.execute(sql_script)
        raw_conn.commit()
        cursor.close()
        print("Basarili! Tum tablolar PostgreSQL veritabaninda olusturuldu.")
    finally:
        raw_conn.close()


if __name__ == "__main__":
    init_db()