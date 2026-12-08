import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import TimeSeriesSplit

from src.models.features import (
    FEATURE_COLS,
    LABEL_TO_ID,
    LPG_FEATURES,
    build_cross_fuel_datasets,
    build_lpg_dataset,
    load_lpg_merged,
    load_raw_merged,
)
from src.models.train_model import (
    ENSEMBLE_LG_WEIGHT,
    ENSEMBLE_LR_WEIGHT,
    TIER_CONFIG,
    apply_gated_threshold,
    make_lgbm,
    make_logreg,
    make_lpg_lgbm,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
    }
)


def run_oos_backtest(ds: pd.DataFrame, fuel_type: str) -> dict:
    is_lpg = fuel_type == "lpg"
    feat_cols = LPG_FEATURES if is_lpg else FEATURE_COLS
    gap_col = "lpg_cost_gap_30d" if is_lpg else "cost_gap_10d"
    cfg = TIER_CONFIG[fuel_type]

    train_df = ds.dropna(subset=feat_cols + ["target"]).reset_index(drop=True)
    X = train_df[feat_cols]
    y = train_df["target"].map(LABEL_TO_ID).astype(int).values
    cost_gap = train_df[gap_col].values

    tscv = TimeSeriesSplit(n_splits=5, gap=4)
    records = []
    fold_auc_z, fold_auc_i = [], []

    for fold_num, (tr_idx, te_idx) in enumerate(tscv.split(X), start=1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        yz_tr = (y_tr == LABEL_TO_ID["zam"]).astype(int)
        yi_tr = (y_tr == LABEL_TO_ID["indirim"]).astype(int)
        yz_te = (y_te == LABEL_TO_ID["zam"]).astype(int)
        yi_te = (y_te == LABEL_TO_ID["indirim"]).astype(int)

        if is_lpg:
            lg_z = make_lpg_lgbm()
            lg_z.fit(X_tr, yz_tr)
            pz = lg_z.predict_proba(X_te)[:, 1]

            if yi_tr.sum() >= 3:
                lg_i = make_lpg_lgbm()
                lg_i.fit(X_tr, yi_tr)
                pi = lg_i.predict_proba(X_te)[:, 1]
            else:
                pi = np.zeros(len(X_te))
        else:
            lr_z, lg_z = make_logreg(), make_lgbm()
            lr_z.fit(X_tr, yz_tr)
            lg_z.fit(X_tr, yz_tr)
            pz = (
                ENSEMBLE_LR_WEIGHT * lr_z.predict_proba(X_te)[:, 1]
                + ENSEMBLE_LG_WEIGHT * lg_z.predict_proba(X_te)[:, 1]
            )

            lr_i, lg_i = make_logreg(), make_lgbm()
            lr_i.fit(X_tr, yi_tr)
            lg_i.fit(X_tr, yi_tr)
            pi = (
                ENSEMBLE_LR_WEIGHT * lr_i.predict_proba(X_te)[:, 1]
                + ENSEMBLE_LG_WEIGHT * lg_i.predict_proba(X_te)[:, 1]
            )

        if yz_te.sum() > 0:
            fold_auc_z.append(float(roc_auc_score(yz_te, pz)))
        if yi_te.sum() > 0:
            fold_auc_i.append(float(roc_auc_score(yi_te, pi)))

        fold_slice = train_df.iloc[te_idx].copy()
        fold_slice["fold"] = fold_num
        fold_slice["y_true"] = y_te
        fold_slice["p_zam"] = pz
        fold_slice["p_ind"] = pi
        fold_slice["gap_val"] = cost_gap[te_idx]
        records.append(fold_slice)

    oos_df = pd.concat(records, ignore_index=True)

    oos_df["pred_high"] = apply_gated_threshold(
        oos_df["p_zam"].values,
        oos_df["p_ind"].values,
        oos_df["gap_val"].values,
        cfg["high_threshold"],
        cfg["min_gap_gate"],
    )
    oos_df["pred_watch"] = apply_gated_threshold(
        oos_df["p_zam"].values,
        oos_df["p_ind"].values,
        oos_df["gap_val"].values,
        cfg["watch_threshold"],
        cfg["min_gap_gate"],
    )

    auc_z_pooled = float(roc_auc_score((oos_df["y_true"] == 2).astype(int), oos_df["p_zam"]))
    auc_i_pooled = float(roc_auc_score((oos_df["y_true"] == 0).astype(int), oos_df["p_ind"]))
    auc_z_fold = float(np.mean(fold_auc_z))
    auc_i_fold = float(np.mean(fold_auc_i))

    metrics = {
        "fuel_type": fuel_type,
        "test_days": int(len(oos_df)),
        "date_range": f"{oos_df['date'].min().date()} -> {oos_df['date'].max().date()}",
        "naive_accuracy_pct": round(float(np.mean(oos_df["y_true"] == 1)) * 100, 2),
        "fold_mean_auc_zam": round(auc_z_fold, 4),
        "fold_mean_auc_indirim": round(auc_i_fold, 4),
        "fold_mean_auc_avg": round((auc_z_fold + auc_i_fold) / 2, 4),
        "pooled_auc_zam": round(auc_z_pooled, 4),
        "pooled_auc_indirim": round(auc_i_pooled, 4),
        "tiers": {},
    }

    for tier_key, pred_col, tau in [
        ("high_confidence", "pred_high", cfg["high_threshold"]),
        ("monitoring_plus", "pred_watch", cfg["watch_threshold"]),
    ]:
        y_t = oos_df["y_true"].values
        y_p = oos_df[pred_col].values
        cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])

        # Satirlar: gercek [0:indirim, 1:sabit, 2:zam], Sutunlar: tahmin [0, 1, 2]
        actual_ind, actual_sab, actual_zam = int(cm[0].sum()), int(cm[1].sum()), int(cm[2].sum())
        pred_ind, pred_sab, pred_zam = int(cm[:, 0].sum()), int(cm[:, 1].sum()), int(cm[:, 2].sum())

        tp_zam = int(cm[2, 2])
        fn_zam = actual_zam - tp_zam
        fp_zam = pred_zam - tp_zam

        tp_ind = int(cm[0, 0])
        fn_ind = actual_ind - tp_ind
        fp_ind = pred_ind - tp_ind

        total_alarms = pred_zam + pred_ind
        correct_alarms = tp_zam + tp_ind
        wrong_direction = int(cm[2, 0] + cm[0, 2])
        false_alarms_on_sabit = int(cm[1, 2] + cm[1, 0])

        metrics["tiers"][tier_key] = {
            "threshold": tau,
            "accuracy_pct": round(float(accuracy_score(y_t, y_p)) * 100, 2),
            "confusion_matrix_ind_sab_zam": cm.tolist(),
            "zam": {
                "actual": actual_zam,
                "predicted": pred_zam,
                "true_positive": tp_zam,
                "false_positive": fp_zam,
                "false_negative": fn_zam,
                "precision_pct": round((tp_zam / pred_zam * 100) if pred_zam else 0.0, 1),
                "recall_pct": round((tp_zam / actual_zam * 100) if actual_zam else 0.0, 1),
            },
            "indirim": {
                "actual": actual_ind,
                "predicted": pred_ind,
                "true_positive": tp_ind,
                "false_positive": fp_ind,
                "false_negative": fn_ind,
                "precision_pct": round((tp_ind / pred_ind * 100) if pred_ind else 0.0, 1),
                "recall_pct": round((tp_ind / actual_ind * 100) if actual_ind else 0.0, 1),
            },
            "all_alarms": {
                "total_alarms": total_alarms,
                "correct_alarms": correct_alarms,
                "false_alarms_on_sabit": false_alarms_on_sabit,
                "wrong_direction_alarms": wrong_direction,
                "alarm_precision_pct": round(
                    (correct_alarms / total_alarms * 100) if total_alarms else 0.0, 1
                ),
            },
        }

    return {"oos_df": oos_df, "metrics": metrics}


def plot_eda_lag_and_sonatrach(raw_bm: pd.DataFrame, raw_lpg: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Benzin & Motorin gecikme (lag) korelasyonu (olay gunlerinde)
    lags = list(range(1, 11))
    bm_corrs = {"Benzin (RBOB_TRY)": [], "Motorin (ULSD_TRY)": []}

    for fuel, prod_col, label in [
        ("benzin", "rbob_usd", "Benzin (RBOB_TRY)"),
        ("motorin", "ulsd_usd", "Motorin (ULSD_TRY)"),
    ]:
        sub = raw_bm[raw_bm["fuel_type"] == fuel].sort_values("date").copy()
        sub["price_pct"] = sub["price_try"].pct_change() * 100
        sub["prod_try"] = sub[prod_col] * sub["usd_try"]
        sub["prod_5d"] = sub["prod_try"].pct_change(5) * 100
        ev = sub[(sub["price_pct"].abs() >= 1.0) & (sub["price_pct"].abs() < 12.0)]
        for lag in lags:
            shifted = sub["prod_5d"].shift(lag)
            bm_corrs[label].append(float(ev["price_pct"].corr(shifted.loc[ev.index])))

    ax = axes[0]
    ax.plot(lags, bm_corrs["Benzin (RBOB_TRY)"], marker="o", linewidth=2.2, color="#1f77b4", label="Benzin (RBOB×Kur)")
    ax.plot(lags, bm_corrs["Motorin (ULSD_TRY)"], marker="s", linewidth=2.2, color="#d95f02", label="Motorin (ULSD×Kur)")
    ax.axvspan(1.7, 3.3, color="#2ca02c", alpha=0.12, label="Zirve gecikme (2-3 gün)")
    ax.set_title("Benzin & Motorin: Piyasa Gecikme Etkisi", fontsize=11, fontweight="bold")
    ax.set_xlabel("Gecikme (Gün)")
    ax.set_ylabel("Fiyat Değişimi Korelasyonu (r)")
    ax.set_xticks(lags)
    ax.legend(fontsize=8.5, frameon=False)

    # Panel 2: LPG pencere korelasyonu (2G -> 30G)
    lpg = raw_lpg[raw_lpg["date"] >= pd.Timestamp("2022-01-01")].sort_values("date").copy()
    lpg["price_pct"] = lpg["price_try"].pct_change() * 100
    ev_lpg = lpg[(lpg["price_pct"].abs() >= 1.0) & (lpg["price_pct"] < 12.0)]
    windows = [2, 5, 10, 20, 30]
    brent_c, usd_c = [], []
    for w in windows:
        brent_c.append(float(ev_lpg["price_pct"].corr((lpg["brent_usd"].pct_change(w).shift(2) * 100).loc[ev_lpg.index])))
        usd_c.append(float(ev_lpg["price_pct"].corr((lpg["usd_try"].pct_change(w).shift(2) * 100).loc[ev_lpg.index])))

    ax = axes[1]
    x = np.arange(len(windows))
    width = 0.36
    ax.bar(x - width / 2, brent_c, width, color="#2b5c8f", label="Brent (USD)")
    ax.bar(x + width / 2, usd_c, width, color="#e07a5f", label="USD/TRY")
    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_title("LPG: Kısa vs Aylık Pencere Korelasyonu", fontsize=11, fontweight="bold")
    ax.set_xlabel("Piyasa Değişim Penceresi")
    ax.set_ylabel("Korelasyon (r)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}G" for w in windows])
    ax.legend(fontsize=8.5, frameon=False)

    # Panel 3: LPG ayin gunu yigilma (Sonatrach etkisi)
    ev_all_lpg = lpg[lpg["price_pct"].abs() >= 1.0].copy()
    ev_all_lpg["dom"] = ev_all_lpg["date"].dt.day
    bins = [0, 5, 10, 20, 31]
    labels = ["1-5\n(Ay Başı)", "6-10", "11-20", "21-31\n(Ay Sonu)"]
    counts = pd.cut(ev_all_lpg["dom"], bins=bins, labels=labels).value_counts().reindex(labels, fill_value=0)
    pcts = counts / max(counts.sum(), 1) * 100

    ax = axes[2]
    colors = ["#c0392b", "#7f8c8d", "#95a5a6", "#7f8c8d"]
    bars = ax.bar(labels, pcts.values, color=colors, width=0.58)
    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"%{pct:.1f}\n({cnt} olay)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(pcts.values) + 15)
    ax.set_title("LPG Değişimlerinin Ay İçi Dağılımı", fontsize=11, fontweight="bold")
    ax.set_ylabel("Olay Payı (%)")

    fig.suptitle("Zamgo Analiz Bulguları: Gecikme Yapısı ve LPG Sonatrach Döngüsü", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(results: dict, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    palette = {"benzin": "#1f77b4", "motorin": "#d95f02", "lpg": "#2ca02c"}
    titles = {"benzin": "Benzin", "motorin": "Motorin", "lpg": "LPG"}

    for ax, target_id, prob_col, title in [
        (axes[0], 2, "p_zam", "ZAM Tahmini — Out-of-Sample ROC"),
        (axes[1], 0, "p_ind", "İNDİRİM Tahmini — Out-of-Sample ROC"),
    ]:
        for fuel in ("benzin", "motorin", "lpg"):
            df_oos = results[fuel]["oos_df"]
            y_bin = (df_oos["y_true"].values == target_id).astype(int)
            probs = df_oos[prob_col].values
            fpr, tpr, _ = roc_curve(y_bin, probs)
            auc_val = roc_auc_score(y_bin, probs)
            ax.plot(fpr, tpr, linewidth=2.2, color=palette[fuel], label=f"{titles[fuel]} (AUC = {auc_val:.3f})")

        ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1.2, label="Rastgele (0.500)")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Yanlış Pozitif Oranı (FPR)")
        ax.set_ylabel("Doğru Pozitif Oranı (TPR)")
        ax.legend(loc="lower right", fontsize=9, frameon=True)

    fig.suptitle("3 Yakıtlı (Benzin, Motorin, LPG) Modeller — Dışsal (TimeSeriesSplit) ROC Performansı", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results: dict, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    class_names = ["İndirim", "Sabit", "Zam"]
    fuel_names = {"benzin": "BENZİN", "motorin": "MOTORİN", "lpg": "LPG"}
    tier_meta = [
        ("high_confidence", "Kademe 1: Yüksek Güven (Push)"),
        ("monitoring_plus", "Kademe 2: İzlemede+ (Uyg. İçi)"),
    ]

    for row_idx, (tier_key, tier_title) in enumerate(tier_meta):
        for col_idx, fuel in enumerate(("benzin", "motorin", "lpg")):
            ax = axes[row_idx, col_idx]
            tinfo = results[fuel]["metrics"]["tiers"][tier_key]
            cm = np.array(tinfo["confusion_matrix_ind_sab_zam"])
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, np.maximum(row_sums, 1))

            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_xticks(range(3))
            ax.set_yticks(range(3))
            ax.set_xticklabels(class_names, fontsize=9)
            ax.set_yticklabels(class_names, fontsize=9)
            ax.grid(False)

            for i in range(3):
                for j in range(3):
                    val = cm[i, j]
                    pct = cm_norm[i, j] * 100
                    txt_color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
                    ax.text(j, i, f"{val}\n(%{pct:.0f})", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

            ap = tinfo["all_alarms"]["alarm_precision_pct"]
            acnt = tinfo["all_alarms"]["total_alarms"]
            ax.set_title(
                f"{fuel_names[fuel]} — Eşik {tinfo['threshold']:.2f}\nAlarm İsabeti: %{ap:.1f} ({acnt} alarm)",
                fontsize=10,
                fontweight="bold",
            )
            if col_idx == 0:
                ax.set_ylabel(f"{tier_title}\n\nGerçek Sınıf", fontsize=9.5, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=9.5)

    fig.suptitle("Geçmiş Testi (Out-of-Sample) Karmaşıklık Matrisleri (Satırlar: Gerçek, Sütunlar: Tahmin)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_oos_timeline(results: dict, out_path: Path):
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.5), sharex=False)
    fuel_labels = {"benzin": "Benzin (TL/L)", "motorin": "Motorin (TL/L)", "lpg": "LPG / Otogaz (TL/L)"}

    for ax, fuel in zip(axes, ("benzin", "motorin", "lpg")):
        oos = results[fuel]["oos_df"]
        last_fold = oos[oos["fold"] == oos["fold"].max()].copy()

        ax.plot(last_fold["date"], last_fold["price_try"], color="#2c3e50", linewidth=2.0, label="Pompa Fiyatı (TL)")

        # Gercek piyasa degisim gunleri (OTV soku haric)
        real_zam = last_fold[(last_fold["daily_event"] == "zam") & (~last_fold["is_tax_shock"])]
        real_ind = last_fold[(last_fold["daily_event"] == "indirim") & (~last_fold["is_tax_shock"])]
        ax.scatter(real_zam["date"], real_zam["price_try"], color="#e74c3c", s=34, alpha=0.55, zorder=3, label="Gerçek Zam Günü")
        ax.scatter(real_ind["date"], real_ind["price_try"], color="#27ae60", s=34, alpha=0.55, zorder=3, label="Gerçek İndirim Günü")

        # Modelin Yuksek Guven (Kademe 1) onceden urettigi alarmlar
        pred_zam = last_fold[last_fold["pred_high"] == 2]
        pred_ind = last_fold[last_fold["pred_high"] == 0]
        if not pred_zam.empty:
            ax.scatter(
                pred_zam["date"],
                pred_zam["price_try"] * 1.015,
                marker="^",
                color="#b00020",
                edgecolor="white",
                linewidth=0.6,
                s=95,
                zorder=5,
                label="Model Alarmı: ZAM (Yüksek Güven)",
            )
        if not pred_ind.empty:
            ax.scatter(
                pred_ind["date"],
                pred_ind["price_try"] * 0.985,
                marker="v",
                color="#0b6623",
                edgecolor="white",
                linewidth=0.6,
                s=95,
                zorder=5,
                label="Model Alarmı: İNDİRİM (Yüksek Güven)",
            )

        d_start = last_fold["date"].min().date()
        d_end = last_fold["date"].max().date()
        ax.set_title(f"{fuel_labels[fuel]} — Son Test Dilimi ({d_start} → {d_end}, Modelin Görmediği Dönem)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("TL / Litre")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=True)

    fig.suptitle("Zamgo Out-of-Sample Canlı Senaryo Doğrulaması (Son Test Dilimi)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_console_report(results: dict):
    print("=" * 88)
    print("ZAMGO GERCEK OUT-OF-SAMPLE GECMIS TESTI (TimeSeriesSplit, 5 Fold, gap=4)")
    print("=" * 88)

    for fuel in ("benzin", "motorin", "lpg"):
        m = results[fuel]["metrics"]
        print(
            f"\n[{fuel.upper()}] Test Araligi: {m['date_range']} ({m['test_days']} is gunu) | "
            f"Naive: %{m['naive_accuracy_pct']:.1f} | "
            f"Fold Ort AUC: {m['fold_mean_auc_avg']:.4f} "
            f"(Zam: {m['fold_mean_auc_zam']:.4f}, Ind: {m['fold_mean_auc_indirim']:.4f})"
        )
        print("-" * 88)

        for tier_key, tier_name in [
            ("high_confidence", "Kademe 1 - Yuksek Guven (Push)"),
            ("monitoring_plus", "Kademe 2 - Izlemede+   (Uyg. Ici)"),
        ]:
            t = m["tiers"][tier_key]
            z = t["zam"]
            ind = t["indirim"]
            al = t["all_alarms"]
            print(
                f"  {tier_name} (Esik: {t['threshold']:.2f}) | Genel Dogruluk: %{t['accuracy_pct']:.1f} | "
                f"Toplam Alarm: {al['total_alarms']} (Dogru: {al['correct_alarms']}, "
                f"Sabite Yanlis: {al['false_alarms_on_sabit']}, Ters Yon: {al['wrong_direction_alarms']}, "
                f"Isabet: %{al['alarm_precision_pct']:.1f})"
            )
            print(
                f"    - ZAM     | Gercek: {z['actual']:>3} | Tahmin: {z['predicted']:>3} | "
                f"Dogru (TP): {z['true_positive']:>3} | Yanlis Alarm (FP): {z['false_positive']:>3} | "
                f"Kacirilan (FN): {z['false_negative']:>3} | Isabet: %{z['precision_pct']:>5.1f} | Yakalama: %{z['recall_pct']:>5.1f}"
            )
            print(
                f"    - INDIRIM | Gercek: {ind['actual']:>3} | Tahmin: {ind['predicted']:>3} | "
                f"Dogru (TP): {ind['true_positive']:>3} | Yanlis Alarm (FP): {ind['false_positive']:>3} | "
                f"Kacirilan (FN): {ind['false_negative']:>3} | Isabet: %{ind['precision_pct']:>5.1f} | Yakalama: %{ind['recall_pct']:>5.1f}"
            )


def run():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_bm = load_raw_merged(start_date="2022-01-01")
    datasets = build_cross_fuel_datasets(raw_bm, min_pct=1.0, horizon_days=3, weekdays_only=True)

    raw_lpg = load_lpg_merged(start_date="2022-01-01")
    datasets["lpg"] = build_lpg_dataset(
        raw_lpg, start_date="2022-01-01", min_pct=1.0, horizon_days=3, weekdays_only=True
    )

    results = {fuel: run_oos_backtest(datasets[fuel], fuel) for fuel in ("benzin", "motorin", "lpg")}
    print_console_report(results)

    summary_path = REPORTS_DIR / "backtest_summary.json"
    summary_payload = {fuel: results[fuel]["metrics"] for fuel in ("benzin", "motorin", "lpg")}
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_eda_lag_and_sonatrach(raw_bm, raw_lpg, FIGURES_DIR / "01_eda_lag_and_sonatrach.png")
    plot_roc_curves(results, FIGURES_DIR / "02_roc_curves.png")
    plot_confusion_matrices(results, FIGURES_DIR / "03_confusion_matrices.png")
    plot_oos_timeline(results, FIGURES_DIR / "04_out_of_sample_timeline.png")

    print("\n" + "=" * 88)
    print(f"JSON ozet kaydedildi -> {summary_path}")
    print(f"4 grafik kaydedildi  -> {FIGURES_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    run()