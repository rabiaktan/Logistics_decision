"""
Hakem 2'nin duyarlilik analizi talebi icin deney scripti.

NE YAPIYOR?
    Makalenin ana varsayimlarindan ikisini gevsetir:
      1) Tekduze depolama maliyeti -> depoya uzakliga gore heterojen
         (yakin musteriler %30 daha pahali, uzak musteriler %30 daha ucuz
         depolama -- "kentsel kira farki" varsayimini somutlastirir).
      2) Yukten bagimsiz emisyon -> yuk oranina gore olcekli emisyon
         (bos araç ~%70, tam yuklu araç ~%130 emisyon -- agir ticari
         araçlarda sik bildirilen ampirik aralik).

    Bu iki degisiklik DISINDA hicbir sey (veri seti, algoritma parametreleri,
    filo, talep) degismiyor -- boylece "algoritma siralamasi bu varsayimlara
    ne kadar duyarli" sorusuna temiz bir kontrollu deney cevap verir.

    Baseline (mevcut results_n30_full.csv) bu script ile YENIDEN
    calistirilmiyor -- zaten elinizde var, kod da degismedi, tekrar
    calistirmaya gerek yok. Sadece BU duyarlilik varyanti calistirilir.

KULLANIM:
    python run_sensitivity_experiment.py --seeds 30 --out results_n30_sensitivity.csv

    Once kucuk bir seed sayisiyla (ornegin 3) deneyip sureyi olcmenizi,
    sonra tam 30'a cikarmanizi oneririm -- ana deneyle ayni sure mertebesindedir.
"""
import argparse
import json
import numpy as np
import pandas as pd

from core import IRPData
from optimizer import compare_algorithms

ALGOS = ["Random", "NSGA-II", "SPEA2", "NSGA-III", "MOEA/D"]


def build_sensitivity_irp(dataset_path):
    customers = pd.read_csv(f"{dataset_path}/customers.csv")
    fleet = pd.read_csv(f"{dataset_path}/fleet.csv")
    params = json.load(open(f"{dataset_path}/params.json", encoding="utf-8"))

    # 1) Heterojen depolama maliyeti: depoya uzakliga gore 3 tercile
    dist_from_depot = np.hypot(customers["x"], customers["y"])
    terciles = np.quantile(dist_from_depot, [1 / 3, 2 / 3])
    multiplier = np.select(
        [dist_from_depot <= terciles[0], dist_from_depot <= terciles[1]],
        [1.3, 1.0], default=0.7,
    )
    holding_cost_vec = multiplier * params["holding_cost_per_unit_per_period"]

    irp = IRPData(
        depot=(0, 0), customers=customers, fleet=fleet, periods=params["periods"],
        holding_cost_per_unit_per_period=params["holding_cost_per_unit_per_period"],
        emission_factor_g_per_km=params["emission_factor_g_per_km"],
        holding_cost_vec=holding_cost_vec,
        load_dependent_emission=True,
    )
    mult_info = {"near_depot (x1.3)": 1.3 * params["holding_cost_per_unit_per_period"],
                 "mid_depot (x1.0)": 1.0 * params["holding_cost_per_unit_per_period"],
                 "far_depot (x0.7)": 0.7 * params["holding_cost_per_unit_per_period"]}
    return irp, mult_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="veri setleri/literatürde var olan veri setleri/"
                     "test_sample_data-30 müşterili test verisi")
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--out", default="results_n30_sensitivity.csv")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    irp, mult_info = build_sensitivity_irp(args.dataset)
    print("Heterojen holding-cost carpanlari (yakin/orta/uzak):", mult_info)
    print("Yuk-bagimli emisyon: ACIK")
    print()

    for run_id in range(args.seed_start, args.seed_start + args.seeds):
        df = compare_algorithms(irp, ALGOS, pop=args.pop, gens=args.gens, seed=run_id)
        df["run_id"] = run_id
        print(f"[run_id={run_id}] {len(df)} cozum tamamlandi")
        first_write = (run_id == args.seed_start) and not args.append
        df.to_csv(args.out, mode=("w" if first_write else "a"),
                  header=first_write, index=False)

    print(f"Tamamlandi -> {args.out}")


if __name__ == "__main__":
    main()
