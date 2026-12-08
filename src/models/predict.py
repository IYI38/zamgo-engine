from datetime import date, timedelta
from pathlib import Path
import joblib
import pandas as pd
from psycopg2.extras import execute_values
from src.db.connection import get_engine
from src.models.features import (
    build_cross_fuel_datasets,
    build_lpg_dataset,
    load_lpg_merged,
    load_raw_merged,
)

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def detect_primary_driver(prod_pct: float, usd_pct: float) -> str:
    abs_p = abs(prod_pct)
    abs_u = abs(usd_pct)
    if abs_p >= abs_u * 1.5:
        return "brent_petrol"
    if abs_u >= abs_p * 1.5:
        return "usd_try"
    return "both"


def predict_for_fuel(ds: pd.DataFrame, fuel_type: str) -> dict:
    model_path = ARTIFACTS_DIR / f"model_{fuel_type}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model dosyasi bulunamadi: {model_path}. Once train_model.py calistirin."
        )

    bundle = joblib.load(model_path)
    feature_cols = bundle["feature_cols"]
    lr_w = float(bundle["lr_weight"])
    lg_w = float(bundle["lg_weight"])
    high_tau = float(bundle["high_threshold"])
    watch_tau = float(bundle["watch_threshold"])
    gap_gate = float(bundle["min_gap_gate"])
    gap_col = bundle.get("gap_col", "cost_gap_10d")
    driver_col = bundle.get("driver_col", "cum_prod_try_pct")

    valid_df = ds.dropna(subset=feature_cols).reset_index(drop=True)
    latest = valid_df.iloc[-1]
    X_latest = valid_df.iloc[[-1]][feature_cols]

    p_zam = lg_w * float(bundle["lg_zam"].predict_proba(X_latest)[0, 1])
    p_ind = lg_w * float(bundle["lg_ind"].predict_proba(X_latest)[0, 1])
    if bundle.get("lr_zam") is not None and lr_w > 0:
        p_zam += lr_w * float(bundle["lr_zam"].predict_proba(X_latest)[0, 1])
    if bundle.get("lr_ind") is not None and lr_w > 0:
        p_ind += lr_w * float(bundle["lr_ind"].predict_proba(X_latest)[0, 1])

    p_sab = max(0.0, 1.0 - max(p_zam, p_ind))
    cost_gap_val = round(float(latest[gap_col]), 2)

    if p_zam >= high_tau and p_zam >= p_ind and cost_gap_val >= gap_gate:
        direction, tier, probability = "zam", "high_confidence", p_zam
    elif p_ind >= high_tau and p_ind > p_zam and cost_gap_val <= -gap_gate:
        direction, tier, probability = "indirim", "high_confidence", p_ind
    elif p_zam >= watch_tau and p_zam >= p_ind and cost_gap_val >= gap_gate:
        direction, tier, probability = "zam", "monitoring", p_zam
    elif p_ind >= watch_tau and p_ind > p_zam and cost_gap_val <= -gap_gate:
        direction, tier, probability = "indirim", "monitoring", p_ind
    else:
        direction, tier, probability = "sabit", "none", p_sab

    pred_date = latest["date"].date()
    expected_date = pred_date + timedelta(days=2) if direction != "sabit" else None

    brent_chg = round(float(latest["cum_brent_usd_pct"]), 4)
    usd_chg = round(float(latest["cum_usd_try_pct"]), 4)
    primary_driver = detect_primary_driver(float(latest[driver_col]), usd_chg)

    return {
        "prediction_date": pred_date,
        "fuel_type": fuel_type,
        "direction": direction,
        "confidence_tier": tier,
        "probability": round(probability, 4),
        "expected_date": expected_date,
        "primary_driver": primary_driver,
        "brent_change_pct": brent_chg,
        "usd_try_change_pct": usd_chg,
        "cost_gap_10d": cost_gap_val,
        "gap_label": "30G Cost-Gap" if fuel_type == "lpg" else "10G Cost-Gap",
        "model_version": bundle.get("model_version", "ensemble_costgap"),
        "probs_detail": {
            "indirim": round(p_ind, 3),
            "sabit": round(p_sab, 3),
            "zam": round(p_zam, 3),
        },
    }


def save_predictions(results: list[dict]) -> int:
    records = [
        (
            r["prediction_date"],
            r["fuel_type"],
            r["direction"],
            r["confidence_tier"],
            r["probability"],
            r["expected_date"],
            r["primary_driver"],
            r["brent_change_pct"],
            r["usd_try_change_pct"],
            r["cost_gap_10d"],
            r["model_version"],
        )
        for r in results
    ]

    upsert_sql = """
        INSERT INTO daily_predictions (
            prediction_date, fuel_type, direction, confidence_tier, probability,
            expected_date, primary_driver, brent_change_pct,
            usd_try_change_pct, cost_gap_10d, model_version, created_at
        )
        VALUES %s
        ON CONFLICT (prediction_date, fuel_type) DO UPDATE SET
            direction = EXCLUDED.direction,
            confidence_tier = EXCLUDED.confidence_tier,
            probability = EXCLUDED.probability,
            expected_date = EXCLUDED.expected_date,
            primary_driver = EXCLUDED.primary_driver,
            brent_change_pct = EXCLUDED.brent_change_pct,
            usd_try_change_pct = EXCLUDED.usd_try_change_pct,
            cost_gap_10d = EXCLUDED.cost_gap_10d,
            model_version = EXCLUDED.model_version,
            created_at = CURRENT_TIMESTAMP;
    """

    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        cursor = raw_conn.cursor()
        execute_values(
            cursor,
            upsert_sql,
            records,
            template="(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)",
        )
        raw_conn.commit()
        cursor.close()
    finally:
        raw_conn.close()

    return len(records)


def run():
    df = load_raw_merged(start_date="2025-01-01")
    datasets = build_cross_fuel_datasets(df, min_pct=1.0, horizon_days=3, weekdays_only=True)

    lpg_raw = load_lpg_merged(start_date="2025-01-01")
    datasets["lpg"] = build_lpg_dataset(
        lpg_raw, start_date="2025-01-01", min_pct=1.0, horizon_days=3, weekdays_only=True
    )

    results = [predict_for_fuel(datasets[fuel], fuel) for fuel in ("benzin", "motorin", "lpg")]
    saved = save_predictions(results)

    print("=" * 78)
    print(f"GUNLUK TAHMINLER KAYDEDILDI ({saved} kayit: benzin, motorin, lpg)")
    if results[0]["prediction_date"] < date.today():
        print(f"Not: Hafta sonu nedeniyle son islem gunu ({results[0]['prediction_date']}) baz alindi.")
    print("=" * 78)

    tier_labels = {
        "high_confidence": "YUKSEK GUVEN (Push Alarm)",
        "monitoring": "IZLEMEDE (Uygulama Ici Baski)",
        "none": "SABIT (Alarm Yok)",
    }

    for r in results:
        print(
            f"\n[{r['fuel_type'].upper()}] Tarih: {r['prediction_date']} | "
            f"Yon: {r['direction'].upper()} | Kademe: {tier_labels[r['confidence_tier']]}"
        )
        print(f"  Olasilik       : %{r['probability']*100:.1f} | Detay: {r['probs_detail']} | Model: {r['model_version']}")
        print(f"  Beklenen Tarih : {r['expected_date'] or '-'}")
        print(
            f"  Etkenler       : {r['primary_driver']} "
            f"(Brent: %{r['brent_change_pct']:+.2f}, Kur: %{r['usd_try_change_pct']:+.2f}, "
            f"{r['gap_label']}: %{r['cost_gap_10d']:+.2f})"
        )


if __name__ == "__main__":
    run()