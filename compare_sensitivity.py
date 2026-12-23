"""
Duyarlilik deneyinin sonuclarini mevcut temel (baseline) sonuclarla karsilastirir.

KULLANIM:
    python compare_sensitivity.py --baseline results_n30_full.csv --sensitivity results_n30_sensitivity.csv
"""
import argparse
import pandas as pd
import numpy as np
from scipy.stats import kruskal, mannwhitneyu
from itertools import combinations


def best_per_run(df):
    return df.groupby(["algo", "run_id"]).agg(
        transport_cost=("transport_cost", "min"),
        inventory_cost=("inventory_cost", "min"),
        co2_kg=("co2_kg", "min"),
    ).reset_index()


def summarize(df, label):
    b = best_per_run(df)
    summ = b.groupby("algo")[["transport_cost", "inventory_cost", "co2_kg"]].agg(["mean", "std"])
    print(f"\n=== {label}: Tablo 6 (Yontem B) ===")
    print(summ.round(2))
    ranking = {
        "transport_cost": b.groupby("algo")["transport_cost"].mean().sort_values().index.tolist(),
        "inventory_cost": b.groupby("algo")["inventory_cost"].mean().sort_values().index.tolist(),
        "co2_kg": b.groupby("algo")["co2_kg"].mean().sort_values().index.tolist(),
    }
    print(f"\nSiralama (en iyiden en kotuye), {label}:")
    for obj, order in ranking.items():
        print(f"  {obj}: {' < '.join(order)}")
    return b, ranking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results_n30_full.csv")
    ap.add_argument("--sensitivity", default="results_n30_sensitivity.csv")
    args = ap.parse_args()

    df_base = pd.read_csv(args.baseline)
    df_sens = pd.read_csv(args.sensitivity)

    b_base, rank_base = summarize(df_base, "TEMEL (mevcut varsayımlar)")
    b_sens, rank_sens = summarize(df_sens, "DUYARLILIK (heterojen holding cost + yuk-bagimli emisyon)")

    print("\n" + "=" * 70)
    print("SIRALAMA DEGISTI Mİ?")
    print("=" * 70)
    for obj in ["transport_cost", "inventory_cost", "co2_kg"]:
        same = rank_base[obj] == rank_sens[obj]
        print(f"{obj}: {'DEGISMEDI' if same else 'DEGISTI'}")
        if not same:
            print(f"    Temel     : {' < '.join(rank_base[obj])}")
            print(f"    Duyarlilik: {' < '.join(rank_sens[obj])}")

    # NSGA-II hala en iyi mi?
    print("\n" + "=" * 70)
    print("NSGA-II HALA EN IYI Mİ? (Yontem B, ortalama deger)")
    print("=" * 70)
    for obj in ["transport_cost", "inventory_cost", "co2_kg"]:
        means_sens = b_sens.groupby("algo")[obj].mean()
        best_algo = means_sens.idxmin()
        print(f"{obj}: en iyi = {best_algo} (NSGA-II mi? {'EVET' if best_algo == 'NSGA-II' else 'HAYIR -> ' + best_algo})")

    # NSGA-II vs SPEA2 anlamlilik duyarlilik varyantinda da korunuyor mu?
    print("\n" + "=" * 70)
    print("NSGA-II vs SPEA2 (duyarlilik varyantinda Mann-Whitney)")
    print("=" * 70)
    for obj in ["transport_cost", "inventory_cost", "co2_kg"]:
        x = b_sens.loc[b_sens["algo"] == "NSGA-II", obj].to_numpy()
        y = b_sens.loc[b_sens["algo"] == "SPEA2", obj].to_numpy()
        if len(x) > 1 and len(y) > 1:
            _, p = mannwhitneyu(x, y, alternative="two-sided")
            print(f"  {obj}: p = {p:.4f} ({'anlamli degil (n.s.)' if p >= 0.005 else 'anlamli'})")


if __name__ == "__main__":
    main()
