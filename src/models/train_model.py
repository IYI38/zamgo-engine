from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.models.features import (
    FEATURE_COLS,
    LABEL_TO_ID,
    LPG_FEATURES,
    build_cross_fuel_datasets,
    build_lpg_dataset,
    load_lpg_merged,
    load_raw_merged,
)

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
ENSEMBLE_LR_WEIGHT = 0.55
ENSEMBLE_LG_WEIGHT = 0.45

TIER_CONFIG = {
    "benzin": {"high_threshold": 0.65, "watch_threshold": 0.45, "min_gap_gate": 2.0},
    "motorin": {"high_threshold": 0.65, "watch_threshold": 0.45, "min_gap_gate": 2.0},
    "lpg": {"high_threshold": 0.30, "watch_threshold": 0.22, "min_gap_gate": 2.0},
}


def make_logreg() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.12, max_iter=1000, random_state=42)),
        ]
    )


def make_lgbm() -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=90,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.5,
        reg_lambda=5.0,
        random_state=42,
        verbose=-1,
    )


def make_lpg_lgbm() -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=70,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=6,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        verbose=-1,
    )


def apply_gated_threshold(
    p_zam: np.ndarray,
    p_ind: np.ndarray,
    cost_gap: np.ndarray,
    tau: float,
    gap_gate: float,
) -> np.ndarray:
    preds = np.full(len(p_zam), LABEL_TO_ID["sabit"], dtype=int)
    zam_ok = (p_zam >= tau) & (p_zam >= p_ind) & (cost_gap >= gap_gate)
    ind_ok = (p_ind >= tau) & (p_ind > p_zam) & (cost_gap <= -gap_gate)
    preds[zam_ok] = LABEL_TO_ID["zam"]
    preds[ind_ok] = LABEL_TO_ID["indirim"]
    return preds


def evaluate_and_train(ds: pd.DataFrame, fuel_type: str):
    train_df = ds.dropna(subset=FEATURE_COLS + ["target"]).reset_index(drop=True)
    X = train_df[FEATURE_COLS]
    y = train_df["target"].map(LABEL_TO_ID).astype(int).values
    cost_gap = train_df["cost_gap_10d"].values
    naive_acc = float(np.mean(y == LABEL_TO_ID["sabit"]))

    cfg = TIER_CONFIG[fuel_type]
    tscv = TimeSeriesSplit(n_splits=5, gap=4)
    y_true_all, pz_all, pi_all, gap_all = [], [], [], []
    auc_z, auc_i = [], []

    for tr_idx, te_idx in tscv.split(X):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        yz_tr = (y_tr == LABEL_TO_ID["zam"]).astype(int)
        yi_tr = (y_tr == LABEL_TO_ID["indirim"]).astype(int)
        yz_te = (y_te == LABEL_TO_ID["zam"]).astype(int)
        yi_te = (y_te == LABEL_TO_ID["indirim"]).astype(int)

        lr_z, lg_z = make_logreg(), make_lgbm()
        lr_z.fit(X_tr, yz_tr)
        lg_z.fit(X_tr, yz_tr)
        pz = ENSEMBLE_LR_WEIGHT * lr_z.predict_proba(X_te)[:, 1] + ENSEMBLE_LG_WEIGHT * lg_z.predict_proba(X_te)[:, 1]

        lr_i, lg_i = make_logreg(), make_lgbm()
        lr_i.fit(X_tr, yi_tr)
        lg_i.fit(X_tr, yi_tr)
        pi = ENSEMBLE_LR_WEIGHT * lr_i.predict_proba(X_te)[:, 1] + ENSEMBLE_LG_WEIGHT * lg_i.predict_proba(X_te)[:, 1]

        if yz_te.sum() > 0:
            auc_z.append(roc_auc_score(yz_te, pz))
        if yi_te.sum() > 0:
            auc_i.append(roc_auc_score(yi_te, pi))

        y_true_all.extend(y_te)
        pz_all.extend(pz)
        pi_all.extend(pi)
        gap_all.extend(cost_gap[te_idx])

    y_true_arr = np.array(y_true_all)
    pz_arr, pi_arr, gap_arr = np.array(pz_all), np.array(pi_all), np.array(gap_all)
    auc_avg = float((np.mean(auc_z) + np.mean(auc_i)) / 2)

    print("=" * 78)
    print(
        f"ENSEMBLE EGITIMI: {fuel_type.upper()} "
        f"(Is gunu: {len(train_df)} | Naive: %{naive_acc*100:.1f} | Ort AUC: {auc_avg:.4f})"
    )
    print("=" * 78)

    for label, tau in [
        ("Kademe 1 - Yuksek Guven (Push)", cfg["high_threshold"]),
        ("Kademe 2 - Izlemede+   (Uyg. Ici)", cfg["watch_threshold"]),
    ]:
        preds = apply_gated_threshold(pz_arr, pi_arr, gap_arr, tau, cfg["min_gap_gate"])
        acc = accuracy_score(y_true_arr, preds)
        mask = preds != LABEL_TO_ID["sabit"]
        cnt = int(mask.sum())
        prec = float(np.mean(preds[mask] == y_true_arr[mask])) * 100 if cnt > 0 else 0.0
        print(
            f"  {label:<34} | Esik: {tau:.2f} | "
            f"Dogruluk: %{acc*100:>5.1f} | Alarm Isabeti: %{prec:>5.1f} ({cnt} alarm)"
        )

    yz_full = (y == LABEL_TO_ID["zam"]).astype(int)
    yi_full = (y == LABEL_TO_ID["indirim"]).astype(int)

    lr_zam, lg_zam = make_logreg(), make_lgbm()
    lr_zam.fit(X, yz_full)
    lg_zam.fit(X, yz_full)

    lr_ind, lg_ind = make_logreg(), make_lgbm()
    lr_ind.fit(X, yi_full)
    lg_ind.fit(X, yi_full)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / f"model_{fuel_type}.joblib"
    joblib.dump(
        {
            "lr_zam": lr_zam,
            "lg_zam": lg_zam,
            "lr_ind": lr_ind,
            "lg_ind": lg_ind,
            "lr_weight": ENSEMBLE_LR_WEIGHT,
            "lg_weight": ENSEMBLE_LG_WEIGHT,
            "high_threshold": cfg["high_threshold"],
            "watch_threshold": cfg["watch_threshold"],
            "min_gap_gate": cfg["min_gap_gate"],
            "gap_col": "cost_gap_10d",
            "driver_col": "cum_prod_try_pct",
            "feature_cols": FEATURE_COLS,
            "fuel_type": fuel_type,
            "model_version": "ensemble_costgap",
            "auc_avg": round(auc_avg, 4),
            "trained_until": str(train_df["date"].max().date()),
        },
        model_path,
    )
    print(f"  Kaydedildi -> {model_path}\n")


def evaluate_and_train_lpg(ds: pd.DataFrame):
    train_df = ds.dropna(subset=LPG_FEATURES + ["target"]).reset_index(drop=True)
    X = train_df[LPG_FEATURES]
    y = train_df["target"].map(LABEL_TO_ID).astype(int).values
    cost_gap = train_df["lpg_cost_gap_30d"].values
    naive_acc = float(np.mean(y == LABEL_TO_ID["sabit"]))

    cfg = TIER_CONFIG["lpg"]
    tscv = TimeSeriesSplit(n_splits=5, gap=4)
    y_true_all, pz_all, pi_all, gap_all = [], [], [], []
    auc_z, auc_i = [], []

    for tr_idx, te_idx in tscv.split(X):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        yz_tr = (y_tr == LABEL_TO_ID["zam"]).astype(int)
        yi_tr = (y_tr == LABEL_TO_ID["indirim"]).astype(int)
        yz_te = (y_te == LABEL_TO_ID["zam"]).astype(int)
        yi_te = (y_te == LABEL_TO_ID["indirim"]).astype(int)

        lg_z = make_lpg_lgbm()
        lg_z.fit(X_tr, yz_tr)
        pz = lg_z.predict_proba(X_te)[:, 1]

        if yi_tr.sum() >= 3:
            lg_i = make_lpg_lgbm()
            lg_i.fit(X_tr, yi_tr)
            pi = lg_i.predict_proba(X_te)[:, 1]
        else:
            pi = np.zeros(len(X_te))

        if yz_te.sum() > 0:
            auc_z.append(roc_auc_score(yz_te, pz))
        if yi_te.sum() > 0:
            auc_i.append(roc_auc_score(yi_te, pi))

        y_true_all.extend(y_te)
        pz_all.extend(pz)
        pi_all.extend(pi)
        gap_all.extend(cost_gap[te_idx])

    y_true_arr = np.array(y_true_all)
    pz_arr, pi_arr, gap_arr = np.array(pz_all), np.array(pi_all), np.array(gap_all)
    auc_avg = float((np.mean(auc_z) + np.mean(auc_i)) / 2)

    print("=" * 78)
    print(
        f"LGBM EGITIMI: LPG "
        f"(Is gunu: {len(train_df)} | Naive: %{naive_acc*100:.1f} | "
        f"Ort AUC: {auc_avg:.4f} [Zam: {np.mean(auc_z):.4f}, Ind: {np.mean(auc_i):.4f}])"
    )
    print("=" * 78)

    for label, tau in [
        ("Kademe 1 - Yuksek Guven (Push)", cfg["high_threshold"]),
        ("Kademe 2 - Izlemede+   (Uyg. Ici)", cfg["watch_threshold"]),
    ]:
        preds = apply_gated_threshold(pz_arr, pi_arr, gap_arr, tau, cfg["min_gap_gate"])
        acc = accuracy_score(y_true_arr, preds)
        mask = preds != LABEL_TO_ID["sabit"]
        cnt = int(mask.sum())
        prec = float(np.mean(preds[mask] == y_true_arr[mask])) * 100 if cnt > 0 else 0.0
        print(
            f"  {label:<34} | Esik: {tau:.2f} | "
            f"Dogruluk: %{acc*100:>5.1f} | Alarm Isabeti: %{prec:>5.1f} ({cnt} alarm)"
        )

    lg_zam = make_lpg_lgbm()
    lg_zam.fit(X, (y == LABEL_TO_ID["zam"]).astype(int))

    lg_ind = make_lpg_lgbm()
    lg_ind.fit(X, (y == LABEL_TO_ID["indirim"]).astype(int))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "model_lpg.joblib"
    joblib.dump(
        {
            "lr_zam": None,
            "lg_zam": lg_zam,
            "lr_ind": None,
            "lg_ind": lg_ind,
            "lr_weight": 0.0,
            "lg_weight": 1.0,
            "high_threshold": cfg["high_threshold"],
            "watch_threshold": cfg["watch_threshold"],
            "min_gap_gate": cfg["min_gap_gate"],
            "gap_col": "lpg_cost_gap_30d",
            "driver_col": "cum_brent_usd_pct",
            "feature_cols": LPG_FEATURES,
            "fuel_type": "lpg",
            "model_version": "lgbm_sonatrach",
            "auc_avg": round(auc_avg, 4),
            "trained_until": str(train_df["date"].max().date()),
        },
        model_path,
    )
    print(f"  Kaydedildi -> {model_path}\n")


def run():
    df = load_raw_merged(start_date="2022-01-01")
    datasets = build_cross_fuel_datasets(df, min_pct=1.0, horizon_days=3, weekdays_only=True)
    for fuel in ("benzin", "motorin"):
        evaluate_and_train(datasets[fuel], fuel)

    lpg_raw = load_lpg_merged(start_date="2022-01-01")
    lpg_ds = build_lpg_dataset(lpg_raw, start_date="2022-01-01", min_pct=1.0, horizon_days=3, weekdays_only=True)
    evaluate_and_train_lpg(lpg_ds)


if __name__ == "__main__":
    run()