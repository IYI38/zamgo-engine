import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from sqlalchemy import text
from src.db.connection import get_engine

TRT = timezone(timedelta(hours=3))
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
RUN_HOUR = 19
RUN_MINUTE = 30
MAX_DAILY_RETRIES = 3
RETRY_COOLDOWN_SEC = 600


def log(msg: str) -> None:
    ts = datetime.now(TRT).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts} TSİ] [SCHEDULER] {msg}", flush=True)


def run_module(module_args: list[str], label: str) -> None:
    log(f"Basliyor: {label}")
    result = subprocess.run([sys.executable, "-m", *module_args])
    if result.returncode != 0:
        raise RuntimeError(f"{label} basarisiz oldu (cikis kodu: {result.returncode})")
    log(f"Tamamlandi: {label}")


def wait_for_db(timeout_sec: int = 60) -> None:
    engine = get_engine()
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return
        except Exception as exc:
            log(f"Veritabani bekleniyor... ({exc})")
            time.sleep(2)
    raise RuntimeError("Veritabanina baglanilamadi.")


def ensure_schema() -> None:
    run_module(["src.db.init_db"], "Veritabani semasi (init_db)")

    # Eksik tablo sutunlarini guvenceye al
    migrations = [
        "ALTER TABLE raw_market_data ADD COLUMN IF NOT EXISTS rbob_usd DOUBLE PRECISION;",
        "ALTER TABLE raw_market_data ADD COLUMN IF NOT EXISTS ulsd_usd DOUBLE PRECISION;",
        "ALTER TABLE daily_predictions ADD COLUMN IF NOT EXISTS confidence_tier VARCHAR(32) DEFAULT 'none';",
        "ALTER TABLE daily_predictions ADD COLUMN IF NOT EXISTS cost_gap_10d DOUBLE PRECISION;",
        "ALTER TABLE daily_predictions ADD COLUMN IF NOT EXISTS model_version VARCHAR(64);",
    ]
    engine = get_engine()
    with engine.begin() as conn:
        for stmt in migrations:
            conn.execute(text(stmt))
    log("Tablo sutunlari dogrulandi.")


def needs_bootstrap() -> bool:
    engine = get_engine()
    with engine.connect() as conn:
        fuel_count = conn.execute(text("SELECT COUNT(*) FROM raw_fuel_prices")).scalar() or 0
        pred_count = conn.execute(text("SELECT COUNT(*) FROM daily_predictions")).scalar() or 0
    return fuel_count < 100 or pred_count == 0


def models_exist() -> bool:
    return all(
        (ARTIFACTS_DIR / f"model_{fuel}.joblib").exists()
        for fuel in ("benzin", "motorin", "lpg")
    )


def run_bootstrap() -> None:
    log("Bos veritabani tespit edildi -> Otomatik ilk kurulum (bootstrap) basliyor...")
    run_module(["src.collectors.market_data"], "Tam piyasa gecmisi (Yahoo Finance)")
    run_module(["src.collectors.tax_rates"], "OTV referans tablosu")
    run_module(["src.collectors.fuel_prices"], "Tam Opet benzin/motorin gecmisi")
    run_module(["src.collectors.lpg_prices"], "Tam Aygaz LPG gecmisi")

    if not models_exist():
        run_module(["src.models.train_model"], "3 yakit model egitimi")
    else:
        log("Hazir .joblib modelleri bulundu, egitim atlandi.")

    run_module(["src.models.backfill_predictions", "--days", "30"], "Son 30 is gunu backfill")
    run_module(["src.models.predict"], "Guncel gunluk tahmin")
    log("Otomatik ilk kurulum (bootstrap) basariyla tamamlandi!")


def get_latest_prediction_date():
    engine = get_engine()
    with engine.connect() as conn:
        return conn.execute(text("SELECT MAX(prediction_date) FROM daily_predictions")).scalar()


def main() -> None:
    log("Zamgo otonom zamanlayici baslatildi.")
    wait_for_db()
    ensure_schema()

    if needs_bootstrap():
        run_bootstrap()
    else:
        log("Mevcut veritabani dolu; bootstrap atlandi.")

    last_run_date = get_latest_prediction_date()
    last_retrain_ym = None
    retry_state = {"date": None, "count": 0, "next_try_ts": 0.0}

    log(f"Zamanlama aktif: Hafta ici her gun {RUN_HOUR:02d}:{RUN_MINUTE:02d} (TSI). Son tahmin tarihi: {last_run_date}")

    while True:
        now = datetime.now(TRT)
        today = now.date()
        is_weekday = now.weekday() < 5
        past_schedule = (now.hour, now.minute) >= (RUN_HOUR, RUN_MINUTE)

        if retry_state["date"] != today:
            retry_state = {"date": today, "count": 0, "next_try_ts": 0.0}

        should_run = (
            is_weekday
            and past_schedule
            and last_run_date != today
            and retry_state["count"] < MAX_DAILY_RETRIES
            and time.time() >= retry_state["next_try_ts"]
        )

        if should_run:
            args = ["src.pipeline.daily_run"]
            ym = (now.year, now.month)
            if now.day <= 3 and last_retrain_ym != ym:
                args.append("--retrain")
                log("Ay basi otomatik yeniden egitim (--retrain) aktif.")

            try:
                run_module(args, f"Gunluk pipeline ({today})")
                last_run_date = today
                if "--retrain" in args:
                    last_retrain_ym = ym
            except Exception as exc:
                retry_state["count"] += 1
                retry_state["next_try_ts"] = time.time() + RETRY_COOLDOWN_SEC
                log(
                    f"HATA ({retry_state['count']}/{MAX_DAILY_RETRIES}): {exc} "
                    f"-> {RETRY_COOLDOWN_SEC // 60} dk sonra tekrar denenecek."
                )

        time.sleep(30)


if __name__ == "__main__":
    main()