import argparse
import subprocess
import sys
from datetime import datetime


def run_step(name: str, module_args: list[str]) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{ts}] >>> ADIM BASLIYOR: {name}")
    cmd = [sys.executable, "-m", *module_args]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Adim basarisiz oldu ({name}) | Cikis kodu: {result.returncode}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] <<< TAMAMLANDI: {name}")


def main():
    parser = argparse.ArgumentParser(description="Zamgo gunluk veri ve tahmin pipeline'i")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Tahmin oncesinde 3 yakit modelini guncel veriyle yeniden egitir.",
    )
    parser.add_argument(
        "--recent-days",
        type=int,
        default=15,
        help="Opet ve Aygaz icin geriye donuk kontrol edilecek gun sayisi.",
    )
    args = parser.parse_args()

    started = datetime.now()
    print("=" * 78)
    print(f"ZAMGO GUNLUK PIPELINE BASLATILDI | {started.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)

    steps = [
        ("Piyasa Verileri (BZ=F, TRY=X, RB=F, HO=F)", ["src.collectors.market_data"]),
        ("Opet Benzin & Motorin Fiyatlari", ["src.collectors.fuel_prices", "--recent", str(args.recent_days)]),
        ("Aygaz LPG Fiyatlari", ["src.collectors.lpg_prices", "--recent", str(max(args.recent_days, 30))]),
    ]

    if args.retrain:
        steps.append(("Model Yeniden Egitimi (3 Yakit)", ["src.models.train_model"]))

    steps.append(("Gunluk Tahmin Uretimi (3 Yakit)", ["src.models.predict"]))

    for step_name, module_args in steps:
        run_step(step_name, module_args)

    elapsed = (datetime.now() - started).total_seconds()
    print("\n" + "=" * 78)
    print(f"TUM PIPELINE BASARIYLA TAMAMLANDI ({elapsed:.1f} sn)")
    print("=" * 78)


if __name__ == "__main__":
    main()