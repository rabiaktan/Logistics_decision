"""
N=30 senaryosu için çoklu-koşum deney scripti.

Kullanım:
    python run_experiment.py --pop 200 --gens 120 --seeds 30 --out results_n30_full.csv
    (makaledeki Tablo 5/6 ile birebir aynı ölçek -- büyük bir makinede/uzun sürede çalıştırın)

    python run_experiment.py --pop 30 --gens 20 --seeds 3 --out results_demo.csv
    (hızlı gösterim / doğrulama amaçlı küçük ölçek)

Her (algoritma, seed) koşumunun ürettiği TÜM çözümleri satır satır CSV'ye yazar;
'run_id' sütunu hangi bağımsız koşuma ait olduğunu gösterir -- bu, istatistiksel
testlerde (Kruskal-Wallis/Wilcoxon) koşumlar arası bağımsız gözlem birimini
doğru kurmak için gerekli.
"""
import argparse
import time
import pandas as pd
import json

from core import IRPData
from optimizer import compare_algorithms

ALGOS = ["Random", "NSGA-II", "SPEA2", "NSGA-III", "MOEA/D"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="veri setleri/literatürde var olan veri setleri/"
                     "test_sample_data-30 müşterili test verisi")
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--out", default="results_n30_full.csv")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--routing", choices=["nn", "cw2opt"], default="nn",
                    help="Rota kurma yontemi: nn (eski Nearest-Neighbor, varsayilan) "
                         "veya cw2opt (Clarke-Wright savings + 2-opt).")
    args = ap.parse_args()

    customers = pd.read_csv(f"{args.dataset}/customers.csv")
    fleet = pd.read_csv(f"{args.dataset}/fleet.csv")
    params = json.load(open(f"{args.dataset}/params.json", encoding="utf-8"))

    irp = IRPData(
        depot=(params.get("depot", {}).get("x", 0.0), params.get("depot", {}).get("y", 0.0)),
        customers=customers,
        fleet=fleet,
        periods=params["periods"],
        holding_cost_per_unit_per_period=params["holding_cost_per_unit_per_period"],
        emission_factor_g_per_km=params["emission_factor_g_per_km"],
        routing_method=args.routing,
    )
    print(f"[routing = {args.routing}]")

    all_rows = []
    for run_id in range(args.seed_start, args.seed_start + args.seeds):
        t0 = time.perf_counter()
        df = compare_algorithms(irp, ALGOS, pop=args.pop, gens=args.gens, seed=run_id)
        df["run_id"] = run_id
        all_rows.append(df)
        dt = time.perf_counter() - t0
        print(f"[run_id={run_id}] {len(df)} çözüm, {dt:.1f} sn")
        # Her koşumdan sonra diske yaz (kesinti olursa veri kaybolmasın)
        mode = "a" if (args.append or run_id > args.seed_start) else "w"
        header = not (args.append or run_id > args.seed_start) or (mode == "w" and run_id == args.seed_start)
        df.to_csv(args.out, mode=mode, header=(run_id == args.seed_start and not args.append), index=False)

    print(f"Tamamlandı. Toplam {sum(len(d) for d in all_rows)} satır -> {args.out}")


if __name__ == "__main__":
    main()
