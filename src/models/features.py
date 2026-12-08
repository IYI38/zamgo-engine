import numpy as np
import pandas as pd
from sqlalchemy import text
from src.db.connection import get_engine

FEATURE_COLS = [
    "cum_prod_try_pct",
    "cum_brent_try_pct",
    "cum_usd_try_pct",
    "prod_try_1d_pct",
    "prod_try_2d_pct",
    "prod_try_3d_pct",
    "prod_try_5d_pct",
    "prod_try_7d_pct",
    "prod_try_ma5_gap_pct",
    "brent_try_3d_pct",
    "usd_try_3d_pct",
    "crack_spread_5d_pct",
    "days_since_last_change",
    "pump_clean_5d_pct",
    "pump_clean_10d_pct",
    "pump_clean_15d_pct",
    "cost_gap_5d",
    "cost_gap_10d",
    "cost_gap_15d",
    "cost_gap_20d",
    "ratio_zscore_30d",
    "other_cost_gap_10d",
    "other_pump_3d_pct",
    "day_of_week",
]

LPG_FEATURES = [
    "is_sonatrach_pre_window",
    "is_first_10_days",
    "dom_sin",
    "dom_cos",
    "month_cos",
    "days_since_last_change",
    "brent_try_20d_pct",
    "brent_try_30d_pct",
    "brent_usd_20d_pct",
    "brent_usd_30d_pct",
    "brent_month_avg_gap_pct",
    "brent_try_5d_pct",
    "usd_try_5d_pct",
    "usd_try_10d_pct",
    "usd_try_20d_pct",
    "cum_brent_try_pct",
    "cum_brent_usd_pct",
    "cum_usd_try_pct",
    "lpg_cost_gap_20d",
    "lpg_cost_gap_30d",
    "ratio_zscore_60d",
]

KNOWN_LPG_TAX_DATES = {
    "2023-07-16",
    "2024-01-01",
    "2024-07-02",
    "2024-07-03",
    "2025-01-01",
    "2025-07-03",
    "2026-01-01",
    "2026-07-01",
    "2026-07-02",
}

LABEL_TO_ID = {"indirim": 0, "sabit": 1, "zam": 2}
ID_TO_LABEL = {0: "indirim", 1: "sabit", 2: "zam"}


def load_raw_merged(start_date: str = "2022-01-01") -> pd.DataFrame:
    engine = get_engine()
    with engine.connect() as conn:
        market = pd.read_sql(
            text(
                """
                SELECT date, brent_usd, usd_try, brent_try, rbob_usd, ulsd_usd
                FROM raw_market_data
                ORDER BY date
                """
            ),
            conn,
        )
        fuels = pd.read_sql(
            text(
                """
                SELECT date, fuel_type, price_try
                FROM raw_fuel_prices
                WHERE fuel_type IN ('benzin', 'motorin')
                ORDER BY date
                """
            ),
            conn,
        )
        taxes = pd.read_sql(
            text("SELECT effective_date AS date, fuel_type FROM tax_rates"),
            conn,
        )

    market["date"] = pd.to_datetime(market["date"])
    fuels["date"] = pd.to_datetime(fuels["date"])
    taxes["date"] = pd.to_datetime(taxes["date"])

    for col in ["brent_usd", "usd_try", "brent_try", "rbob_usd", "ulsd_usd"]:
        market[col] = market[col].astype(float)
    fuels["price_try"] = fuels["price_try"].astype(float)

    taxes["is_known_tax_day"] = True
    df = fuels.merge(market, on="date", how="inner")
    df = df.merge(taxes, on=["date", "fuel_type"], how="left")
    df["is_known_tax_day"] = df["is_known_tax_day"].eq(True)

    df = df[df["date"] >= pd.Timestamp(start_date)].copy()
    return df.sort_values(["fuel_type", "date"]).reset_index(drop=True)


def _build_single_fuel(
    df: pd.DataFrame,
    fuel_type: str,
    min_pct: float = 1.0,
    horizon_days: int = 3,
) -> pd.DataFrame:
    sub = df[df["fuel_type"] == fuel_type].copy().sort_values("date").reset_index(drop=True)

    prod_col = "rbob_usd" if fuel_type == "benzin" else "ulsd_usd"
    sub["prod_usd"] = sub[prod_col].astype(float)
    sub["prod_try"] = sub["prod_usd"] * sub["usd_try"]
    sub["crack_ratio"] = sub["prod_usd"] / sub["brent_usd"]

    sub["price_pct"] = sub["price_try"].pct_change() * 100
    sub["prod_try_1d_pct"] = sub["prod_try"].pct_change(1) * 100
    sub["prod_try_2d_pct"] = sub["prod_try"].pct_change(2) * 100
    sub["prod_try_3d_pct"] = sub["prod_try"].pct_change(3) * 100
    sub["prod_try_5d_pct"] = sub["prod_try"].pct_change(5) * 100
    sub["prod_try_7d_pct"] = sub["prod_try"].pct_change(7) * 100
    sub["prod_try_ma5_gap_pct"] = (sub["prod_try"] / sub["prod_try"].rolling(5).mean() - 1) * 100
    sub["brent_try_3d_pct"] = sub["brent_try"].pct_change(3) * 100
    sub["brent_try_5d_pct"] = sub["brent_try"].pct_change(5) * 100
    sub["usd_try_3d_pct"] = sub["usd_try"].pct_change(3) * 100
    sub["crack_spread_5d_pct"] = sub["crack_ratio"].pct_change(5) * 100
    sub["day_of_week"] = sub["date"].dt.day_of_week

    sub["daily_event"] = "sabit"
    sub.loc[sub["price_pct"] >= min_pct, "daily_event"] = "zam"
    sub.loc[sub["price_pct"] <= -min_pct, "daily_event"] = "indirim"
    sub["is_event"] = sub["daily_event"] != "sabit"

    auto_tax_shock = (sub["price_pct"] >= 4.0) & (sub["brent_try_5d_pct"].abs() < 3.0)
    sub["is_tax_shock"] = sub["is_known_tax_day"] | auto_tax_shock

    sub["is_market_event"] = sub["is_event"] & (~sub["is_tax_shock"])
    event_group = sub["is_market_event"].cumsum()
    sub["days_since_last_change"] = sub.groupby(event_group).cumcount()

    for col, out_name in [
        ("prod_try", "cum_prod_try_pct"),
        ("brent_try", "cum_brent_try_pct"),
        ("brent_usd", "cum_brent_usd_pct"),
        ("usd_try", "cum_usd_try_pct"),
    ]:
        ref = sub[col].where(sub["is_market_event"]).ffill().fillna(sub[col].iloc[0])
        sub[out_name] = ((sub[col] / ref) - 1) * 100

    sub["pump_clean_pct"] = np.where(sub["is_tax_shock"], 0.0, sub["price_pct"].fillna(0.0))
    sub["pump_clean_3d_pct"] = sub["pump_clean_pct"].rolling(3).sum()
    for w in (5, 10, 15, 20):
        pump_sum = sub["pump_clean_pct"].rolling(w).sum()
        prod_chg = sub["prod_try"].pct_change(w) * 100
        if w <= 15:
            sub[f"pump_clean_{w}d_pct"] = pump_sum
        sub[f"cost_gap_{w}d"] = prod_chg - 1.6 * pump_sum

    ratio = sub["prod_try"] / sub["price_try"]
    sub["ratio_zscore_30d"] = (ratio - ratio.rolling(30).mean()) / (ratio.rolling(30).std() + 1e-6)

    targets = []
    n = len(sub)
    events = sub["daily_event"].tolist()
    shocks = sub["is_tax_shock"].tolist()
    dow = sub["day_of_week"].tolist()

    for i in range(n):
        eff_horizon = horizon_days + (1 if dow[i] == 4 else 0)
        if i + eff_horizon >= n:
            targets.append(None)
            continue
        label = "sabit"
        for step in range(1, eff_horizon + 1):
            if shocks[i + step]:
                continue
            if events[i + step] in ("zam", "indirim"):
                label = events[i + step]
                break
        targets.append(label)

    sub["target"] = targets
    return sub


def build_cross_fuel_datasets(
    df: pd.DataFrame,
    min_pct: float = 1.0,
    horizon_days: int = 3,
    weekdays_only: bool = True,
) -> dict[str, pd.DataFrame]:
    built = {
        f: _build_single_fuel(df, f, min_pct=min_pct, horizon_days=horizon_days)
        for f in ("benzin", "motorin")
    }

    out = {}
    for fuel, other in [("benzin", "motorin"), ("motorin", "benzin")]:
        other_cols = built[other][["date", "cost_gap_10d", "pump_clean_3d_pct"]].rename(
            columns={
                "cost_gap_10d": "other_cost_gap_10d",
                "pump_clean_3d_pct": "other_pump_3d_pct",
            }
        )
        merged = built[fuel].merge(other_cols, on="date", how="left")
        if weekdays_only:
            merged = merged[merged["day_of_week"] < 5]
        out[fuel] = merged.reset_index(drop=True)

    return out


def load_lpg_merged(start_date: str = "2022-01-01") -> pd.DataFrame:
    engine = get_engine()
    with engine.connect() as conn:
        market = pd.read_sql(
            text(
                """
                SELECT date, brent_usd, usd_try, brent_try
                FROM raw_market_data
                ORDER BY date
                """
            ),
            conn,
        )
        lpg = pd.read_sql(
            text(
                """
                SELECT date, price_try
                FROM raw_fuel_prices
                WHERE fuel_type = 'lpg'
                ORDER BY date
                """
            ),
            conn,
        )
        taxes = pd.read_sql(
            text("SELECT effective_date AS date FROM tax_rates WHERE fuel_type = 'lpg'"),
            conn,
        )

    market["date"] = pd.to_datetime(market["date"])
    lpg["date"] = pd.to_datetime(lpg["date"])
    taxes["date"] = pd.to_datetime(taxes["date"])

    for col in ["brent_usd", "usd_try", "brent_try"]:
        market[col] = market[col].astype(float)
    lpg["price_try"] = lpg["price_try"].astype(float)

    df = lpg.merge(market, on="date", how="inner")
    tax_set = set(taxes["date"].dt.strftime("%Y-%m-%d").tolist()) | KNOWN_LPG_TAX_DATES
    df["is_known_tax_day"] = df["date"].dt.strftime("%Y-%m-%d").isin(tax_set)

    warmup_start = pd.Timestamp(start_date) - pd.Timedelta(days=90)
    return df[df["date"] >= warmup_start].sort_values("date").reset_index(drop=True)


def build_lpg_dataset(
    df: pd.DataFrame,
    start_date: str = "2022-01-01",
    min_pct: float = 1.0,
    horizon_days: int = 3,
    weekdays_only: bool = True,
) -> pd.DataFrame:
    sub = df.copy().sort_values("date").reset_index(drop=True)

    sub["price_pct"] = sub["price_try"].pct_change() * 100
    sub["day_of_month"] = sub["date"].dt.day
    sub["day_of_week"] = sub["date"].dt.day_of_week
    sub["month"] = sub["date"].dt.month

    # Sonatrach ay basi penceresi ve dongusel takvim ozellikleri
    sub["is_sonatrach_pre_window"] = ((sub["day_of_month"] >= 28) | (sub["day_of_month"] <= 4)).astype(int)
    sub["is_first_10_days"] = (sub["day_of_month"] <= 9).astype(int)
    sub["dom_sin"] = np.sin(2 * np.pi * sub["day_of_month"] / 31.0)
    sub["dom_cos"] = np.cos(2 * np.pi * sub["day_of_month"] / 31.0)
    sub["month_cos"] = np.cos(2 * np.pi * (sub["month"] - 1) / 12.0)

    # Aylik Brent (Sonatrach referans proxy) ve kisa vadeli kur sinyalleri
    sub["brent_try_5d_pct"] = sub["brent_try"].pct_change(5) * 100
    sub["brent_try_20d_pct"] = sub["brent_try"].pct_change(20) * 100
    sub["brent_try_30d_pct"] = sub["brent_try"].pct_change(30) * 100
    sub["brent_usd_20d_pct"] = sub["brent_usd"].pct_change(20) * 100
    sub["brent_usd_30d_pct"] = sub["brent_usd"].pct_change(30) * 100

    recent_10 = sub["brent_usd"].rolling(10).mean()
    prev_30 = sub["brent_usd"].rolling(30).mean().shift(10)
    sub["brent_month_avg_gap_pct"] = (recent_10 / prev_30 - 1) * 100

    sub["usd_try_5d_pct"] = sub["usd_try"].pct_change(5) * 100
    sub["usd_try_10d_pct"] = sub["usd_try"].pct_change(10) * 100
    sub["usd_try_20d_pct"] = sub["usd_try"].pct_change(20) * 100

    sub["daily_event"] = "sabit"
    sub.loc[sub["price_pct"] >= min_pct, "daily_event"] = "zam"
    sub.loc[sub["price_pct"] <= -min_pct, "daily_event"] = "indirim"
    sub["is_event"] = sub["daily_event"] != "sabit"

    sub["is_tax_shock"] = sub["is_known_tax_day"] & (sub["price_pct"] >= 3.0)
    sub["is_market_event"] = sub["is_event"] & (~sub["is_tax_shock"])

    event_group = sub["is_market_event"].cumsum()
    sub["days_since_last_change"] = sub.groupby(event_group).cumcount()

    for col, out_name in [
        ("brent_try", "cum_brent_try_pct"),
        ("brent_usd", "cum_brent_usd_pct"),
        ("usd_try", "cum_usd_try_pct"),
    ]:
        ref = sub[col].where(sub["is_market_event"]).ffill().fillna(sub[col].iloc[0])
        sub[out_name] = ((sub[col] / ref) - 1) * 100

    sub["pump_clean_pct"] = np.where(sub["is_tax_shock"], 0.0, sub["price_pct"].fillna(0.0))
    for w in (20, 30):
        pump_sum = sub["pump_clean_pct"].rolling(w).sum()
        brent_chg = sub["brent_try"].pct_change(w) * 100
        sub[f"lpg_cost_gap_{w}d"] = brent_chg - 1.4 * pump_sum

    ratio = sub["brent_try"] / sub["price_try"]
    sub["ratio_zscore_60d"] = (ratio - ratio.rolling(60).mean()) / (ratio.rolling(60).std() + 1e-6)

    targets = []
    n = len(sub)
    events = sub["daily_event"].tolist()
    shocks = sub["is_tax_shock"].tolist()
    dow = sub["day_of_week"].tolist()

    for i in range(n):
        eff_horizon = horizon_days + (1 if dow[i] == 4 else 0)
        if i + eff_horizon >= n:
            targets.append(None)
            continue
        label = "sabit"
        for step in range(1, eff_horizon + 1):
            if shocks[i + step]:
                continue
            if events[i + step] in ("zam", "indirim"):
                label = events[i + step]
                break
        targets.append(label)

    sub["target"] = targets
    sub = sub[sub["date"] >= pd.Timestamp(start_date)]
    if weekdays_only:
        sub = sub[sub["day_of_week"] < 5]
    return sub.reset_index(drop=True)