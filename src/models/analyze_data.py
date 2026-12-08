import pandas as pd
from sqlalchemy import text
from src.db.connection import get_engine


def load_merged_data(start_date: str = "2022-01-01") -> pd.DataFrame:
    """Piyasa, pompa fiyati ve vergi tablolarini birlestirir."""
    engine = get_engine()
    with engine.connect() as conn:
        market = pd.read_sql(
            text("SELECT date, brent_usd, usd_try, brent_try FROM raw_market_data ORDER BY date"),
            conn,
        )
        fuels = pd.read_sql(
            text("SELECT date, fuel_type, price_try FROM raw_fuel_prices ORDER BY date"),
            conn,
        )
        taxes = pd.read_sql(
            text("SELECT effective_date AS date, fuel_type, otv_try, note FROM tax_rates"),
            conn,
        )

    market["date"] = pd.to_datetime(market["date"])
    fuels["date"] = pd.to_datetime(fuels["date"])
    taxes["date"] = pd.to_datetime(taxes["date"])

    for col in ["brent_usd", "usd_try", "brent_try"]:
        market[col] = market[col].astype(float)
    fuels["price_try"] = fuels["price_try"].astype(float)

    df = fuels.merge(market, on="date", how="inner")
    taxes["is_known_tax_day"] = True
    df = df.merge(
        taxes[["date", "fuel_type", "is_known_tax_day", "note"]],
        on=["date", "fuel_type"],
        how="left",
    )
    df["is_known_tax_day"] = df["is_known_tax_day"].eq(True)

    df = df[df["date"] >= pd.Timestamp(start_date)].copy()
    return df.sort_values(["fuel_type", "date"]).reset_index(drop=True)


def analyze_fuel(df: pd.DataFrame, fuel_type: str, event_threshold_pct: float = 0.5):
    sub = df[df["fuel_type"] == fuel_type].copy().sort_values("date").reset_index(drop=True)

    # Gunluk yuzde degisimler
    sub["price_diff"] = sub["price_try"].diff()
    sub["price_pct"] = sub["price_try"].pct_change() * 100
    sub["brent_usd_pct"] = sub["brent_usd"].pct_change() * 100
    sub["usd_try_pct"] = sub["usd_try"].pct_change() * 100
    sub["brent_try_pct"] = sub["brent_try"].pct_change() * 100

    # Son 5 gundeki piyasa degisimi (vergi soku tespiti icin)
    sub["brent_try_5d_pct"] = (sub["brent_try"] / sub["brent_try"].shift(5) - 1) * 100

    # Kucuk kurus gurultulerini (< %0.5) eleyerek gercek olaylari etiketle
    sub["event"] = "sabit"
    sub.loc[sub["price_pct"] >= event_threshold_pct, "event"] = "zam"
    sub.loc[sub["price_pct"] <= -event_threshold_pct, "event"] = "indirim"
    sub["is_event"] = sub["event"] != "sabit"

    # Son fiyat degisiminden bir onceki aksama (t-1) kadar biriken piyasa degisimi (veri sizintisi yok)
    for col in ["brent_try", "brent_usd", "usd_try"]:
        ref = sub[col].where(sub["is_event"]).ffill().shift(1)
        sub[f"cum_{col}_pct"] = ((sub[col].shift(1) / ref) - 1) * 100

    print("=" * 72)
    print(f"YAKIT TURU: {fuel_type.upper()}  ({sub['date'].min().date()} -> {sub['date'].max().date()})")
    print("=" * 72)

    # 1) Sinif dagilimi
    counts = sub["event"].value_counts()
    total = len(sub)
    print("\n1) Gun Dagilimi (Esik: >= %0.5 degisim):")
    for label in ["sabit", "zam", "indirim"]:
        c = int(counts.get(label, 0))
        print(f"   - {label:<8}: {c:>4} gun (%{c / total * 100:.1f})")

    # 2) Olasi eksik OTV/vergi soku gunleri
    shocks = sub[
        (sub["price_pct"] >= 4.0)
        & (sub["brent_try_5d_pct"].abs() < 3.0)
    ][["date", "price_try", "price_diff", "price_pct", "brent_try_5d_pct", "is_known_tax_day"]]

    print("\n2) Piyasa Sakinken Pompanin >=%4 Zipladigi Gunler (OTV/Vergi Soku Adaylari):")
    if shocks.empty:
        print("   Bulunamadi.")
    else:
        shocks_disp = shocks.copy()
        shocks_disp["date"] = shocks_disp["date"].dt.date
        for col in ["price_diff", "price_pct", "brent_try_5d_pct"]:
            shocks_disp[col] = shocks_disp[col].round(2)
        print(shocks_disp.to_string(index=False))

    # Analizde bilinen vergi soku gunlerini disarida birak
    clean = sub[~sub["is_known_tax_day"]].copy()

    # 3) Gecikme (Lag) Korelasyonu
    print("\n3) Gecikme (Lag) Korelasyonu (Pompa % Degisimi vs Gecmis Piyasa % Degisimi):")
    print(f"   {'Gecikme':<10} | {'Brent_TRY':>10} | {'Brent_USD':>10} | {'USD_TRY':>10}")
    print("   " + "-" * 49)
    best_lag = None
    best_corr = -1.0
    for lag in range(0, 8):
        c_try = clean["price_pct"].corr(clean["brent_try_pct"].shift(lag))
        c_usd = clean["price_pct"].corr(clean["brent_usd_pct"].shift(lag))
        c_fx = clean["price_pct"].corr(clean["usd_try_pct"].shift(lag))
        if pd.notna(c_try) and c_try > best_corr:
            best_corr = c_try
            best_lag = lag
        print(f"   t-{lag:<8} | {c_try:>10.4f} | {c_usd:>10.4f} | {c_fx:>10.4f}")
    print(f"   >> En guclu tekil gun korelasyonu: t-{best_lag} gun (r = {best_corr:.4f})")

    # 4) Olay oncesi biriken kümülatif degisim ortalamalari
    print("\n4) Son Zam/Indirimden Bu Yana Biriken Ortalama Piyasa Degisimi (%):")
    summary = (
        clean.groupby("event")[["cum_brent_try_pct", "cum_brent_usd_pct", "cum_usd_try_pct"]]
        .agg(["mean", "median"])
        .round(2)
    )
    print(summary.to_string())
    print()


def run():
    df = load_merged_data(start_date="2022-01-01")
    for fuel in ["benzin", "motorin"]:
        analyze_fuel(df, fuel)


if __name__ == "__main__":
    run()