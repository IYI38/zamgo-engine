import argparse
from datetime import timedelta
from pathlib import Path
import joblib
import pandas as pd
from src.models.features import (
    build_cross_fuel_datasets,
    build_lpg_dataset,
    load_lpg_merged,
    load_raw_merged,
)
from src.models.predict import detect_primary_driver, save_predictions

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def backfill_for_fuel(ds: pd.DataFrame, fuel_type: str, days: int) -> list[dict]:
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
    model_version = bundle.get("model_version", "ensemble_costgap")

    valid_df = ds.dropna(subset=feature_cols).reset_index(drop=True)
    tail_df = valid_df.tail(days).reset_index(drop=True)
    if tail_df.empty:
        return []

    # Tum satirlari tek seferde DataFrame olarak tahmin et (LightGBM dtype korumasi)
    X_batch = tail_df[feature_cols]
    p_zam_arr = lg_w * bundle["lg_zam"].predict_proba(X_batch)[:, 1]
    p_ind_arr = lg_w * bundle["lg_ind"].predict_proba(X_batch)[:, 1]

    if bundle.get("lr_zam") is not None and lr_w > 0:
        p_zam_arr += lr_w * bundle["lr_zam"].predict_proba(X_batch)[:, 1]
    if bundle.get("lr_ind") is not None and lr_w > 0:
        p_ind_arr += lr_w * bundle["lr_ind"].predict_proba(X_batch)[:, 1]

    records = []
    for i in range(len(tail_df)):
        row = tail_df.iloc[i]
        p_zam = float(p_zam_arr[i])
        p_ind = float(p_ind_arr[i])
        p_sab = max(0.0, 1.0 - max(p_zam, p_ind))
        cost_gap_val = round(float(row[gap_col]), 2)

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

        pred_date = row["date"].date()
        expected_date = pred_date + timedelta(days=2) if direction != "sabit" else None
        brent_chg = round(float(row["cum_brent_usd_pct"]), 4)
        usd_chg = round(float(row["cum_usd_try_pct"]), 4)
        primary_driver = detect_primary_driver(float(row[driver_col]), usd_chg)

        records.append(
            {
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
                "model_version": model_version,
            }
        )

    return records


def run():
    parser = argparse.ArgumentParser(
        description="Son N is gununun tahminlerini geriye donuk doldurur (backfill)."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Geriye donuk hesaplanacak is gunu sayisi (varsayilan: 30).",
    )
    args = parser.parse_args()

    df = load_raw_merged(start_date="2025-01-01")
    datasets = build_cross_fuel_datasets(df, min_pct=1.0, horizon_days=3, weekdays_only=True)

    lpg_raw = load_lpg_merged(start_date="2025-01-01")
    datasets["lpg"] = build_lpg_dataset(
        lpg_raw, start_date="2025-01-01", min_pct=1.0, horizon_days=3, weekdays_only=True
    )

    all_records = []
    print("=" * 78)
    print(f"GERIYE DONUK TAHMIN DOLDURMA (BACKFILL) - SON {args.days} IS GUNU")
    print("=" * 78)

    for fuel in ("benzin", "motorin", "lpg"):
        fuel_records = backfill_for_fuel(datasets[fuel], fuel, days=args.days)
        all_records.extend(fuel_records)

        hi = sum(1 for r in fuel_records if r["confidence_tier"] == "high_confidence")
        mon = sum(1 for r in fuel_records if r["confidence_tier"] == "monitoring")
        sab = sum(1 for r in fuel_records if r["confidence_tier"] == "none")

        start_dt = fuel_records[0]["prediction_date"]
        end_dt = fuel_records[-1]["prediction_date"]
        print(
            f"\n[{fuel.upper()}] {start_dt} -> {end_dt} ({len(fuel_records)} gun) | "
            f"Yuksek Guven: {hi} | Izlemede: {mon} | Sabit: {sab}"
        )

        alarms = [r for r in fuel_records if r["direction"] != "sabit"]
        if alarms:
            for a in alarms:
                print(
                    f"  - {a['prediction_date']} | {a['direction'].upper():<7} | "
                    f"{a['confidence_tier']:<15} | Olasilik: %{a['probability']*100:>4.1f} | "
                    f"Cost-Gap: %{a['cost_gap_10d']:+.2f}"
                )
        else:
            print("  - Bu aralikta alarm sinyali uretilmedi.")

    saved = save_predictions(all_records)
    print("\n" + "=" * 78)
    print(f"Basarili! Toplam {saved} tahmin kaydi daily_predictions tablosuna yazildi.")
    print("=" * 78)


if __name__ == "__main__":
    run()