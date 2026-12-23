"""
Sekil 2 (yakinsama egrileri) icin jenerasyon-bazli veriyi toplar ve grafigi cizer.

NEDEN AYRI BIR SCRIPT?
    run_experiment.py yalnizca SON populasyonu kaydediyor; NSGA-II, NSGA-III,
    SPEA2 ve MOEA/D icin jenerasyon-bazli gecmis yok. Bu script pymoo'nun
    Callback mekanizmasiyla her jenerasyondaki en iyi tasima maliyetini kaydeder.
    (Random Search zaten jenerasyon bazli calistigi icin dogrudan hesaplanir.)

KULLANIM:
    python collect_convergence.py                      # 3 seed, Pop=200, Gen=120 (N=30)
    python collect_convergence.py --seeds 1            # tek temsili kosum (daha hizli)
    python collect_convergence.py --dataset "..." --seeds 3

SURE UYARISI:
    N=30, Pop=200, Gen=120 icin tek seed yaklasik 40-45 dakika surer
    (5 algoritma toplami). 3 seed ~2-2.5 saat.

CIKTI:
    convergence_data.csv  -> ham veri (algo, seed, gen, best_transport)
    figures/Figure2.png   -> yayina hazir grafik (300 dpi)
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import IRPData, evaluate_solution
from optimizer import _pymoo_problem

from pymoo.core.callback import Callback
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.algorithms.moo.moead import MOEAD

COLORS = {
    "NSGA-II": "#1f77b4", "NSGA-III": "#2ca02c", "SPEA2": "#d62728",
    "MOEA/D": "#9467bd", "Random": "#ff7f0e",
}
ALGO_ORDER = ["Random", "MOEA/D", "NSGA-III", "SPEA2", "NSGA-II"]


class BestTransportCallback(Callback):
    """Her jenerasyonda populasyondaki en dusuk tasima maliyetini kaydeder."""
    def __init__(self):
        super().__init__()
        self.gens = []
        self.best = []

    def notify(self, algorithm):
        F = algorithm.pop.get("F")
        if F is not None and len(F) > 0:
            self.gens.append(int(algorithm.n_gen))
            self.best.append(float(F[:, 0].min()))   # 0. sutun = transport_cost


def load_irp(dataset_path):
    customers = pd.read_csv(f"{dataset_path}/customers.csv")
    fleet = pd.read_csv(f"{dataset_path}/fleet.csv")
    params = json.load(open(f"{dataset_path}/params.json", encoding="utf-8"))
    return IRPData(
        depot=(0, 0), customers=customers, fleet=fleet, periods=params["periods"],
        holding_cost_per_unit_per_period=params["holding_cost_per_unit_per_period"],
        emission_factor_g_per_km=params["emission_factor_g_per_km"],
    )


def build_algorithm(name, pop, seed):
    common = dict(
        pop_size=pop, sampling=IntegerRandomSampling(),
        eliminate_duplicates=True,
    )
    if name == "NSGA-II":
        return NSGA2(**common,
                     crossover=SBX(prob=1.0, eta=15, vtype=float, repair=RoundingRepair()),
                     mutation=PM(eta=20, vtype=float, repair=RoundingRepair()))
    if name == "SPEA2":
        return SPEA2(**common,
                     crossover=SBX(prob=1.0, eta=15, vtype=float, repair=RoundingRepair()),
                     mutation=PM(eta=20, vtype=float, repair=RoundingRepair()))
    if name == "NSGA-III":
        ref = get_reference_directions("das-dennis", 3, n_partitions=12)
        return NSGA3(**common, ref_dirs=ref,
                     crossover=SBX(prob=1.0, eta=20, vtype=float, repair=RoundingRepair()),
                     mutation=PM(eta=25, vtype=float, repair=RoundingRepair()))
    if name == "MOEA/D":
        ref = get_reference_directions("das-dennis", 3, n_partitions=12, seed=seed)
        return MOEAD(ref_dirs=ref, n_neighbors=15,
                     sampling=IntegerRandomSampling(),
                     crossover=SBX(prob=1.0, eta=20, vtype=float, repair=RoundingRepair()),
                     mutation=PM(eta=25, vtype=float, repair=RoundingRepair()))
    raise ValueError(name)


def random_convergence(irp, pop, gens, seed):
    """Random Search icin jenerasyon bazli 'simdiye kadarki en iyi' egrisi."""
    rng = np.random.default_rng(seed)
    size = irp.customers.shape[0]
    best_so_far, curve = np.inf, []
    for g in range(gens):
        popX = rng.integers(1, irp.periods + 1, size=(pop, size))
        for i in range(pop):
            tc, _, _, _ = evaluate_solution(irp, popX[i])
            best_so_far = min(best_so_far, tc)
        curve.append(best_so_far)
    return list(range(1, gens + 1)), curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="veri setleri/literatürde var olan veri setleri/"
                                          "test_sample_data-30 müşterili test verisi")
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="convergence_data.csv")
    args = ap.parse_args()

    irp = load_irp(args.dataset)
    rows = []

    for seed in range(args.seeds):
        for name in ["NSGA-II", "SPEA2", "NSGA-III", "MOEA/D"]:
            print(f"[seed={seed}] {name} calisiyor...", flush=True)
            problem = _pymoo_problem(irp)
            cb = BestTransportCallback()
            minimize(problem, build_algorithm(name, args.pop, seed),
                     get_termination("n_gen", args.gens),
                     seed=seed, callback=cb, verbose=False)
            # her jenerasyonda 'simdiye kadarki en iyi' (monoton azalan) egri
            running = np.minimum.accumulate(cb.best)
            for g, v in zip(cb.gens, running):
                rows.append({"algo": name, "seed": seed, "gen": g, "best_transport": v})

        print(f"[seed={seed}] Random calisiyor...", flush=True)
        gs, curve = random_convergence(irp, args.pop, args.gens, seed)
        for g, v in zip(gs, curve):
            rows.append({"algo": "Random", "seed": seed, "gen": g, "best_transport": v})

        pd.DataFrame(rows).to_csv(args.out, index=False)   # her seed sonrasi kaydet
        print(f"[seed={seed}] tamamlandi, {args.out} guncellendi.", flush=True)

    df = pd.DataFrame(rows)
    plot(df)


def plot(df):
    os.makedirs("figures", exist_ok=True)
    mean_curve = df.groupby(["algo", "gen"])["best_transport"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for name in ALGO_ORDER:
        sub = mean_curve[mean_curve["algo"] == name]
        if sub.empty:
            continue
        ax.plot(sub["gen"], sub["best_transport"], lw=1.6, color=COLORS[name], label=name)
        ax.annotate(f"{sub['best_transport'].iloc[-1]:.1f}",
                    xy=(sub["gen"].iloc[-1], sub["best_transport"].iloc[-1]),
                    xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=COLORS[name], va="center")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Best-so-far Transportation Cost")
    ax.legend(frameon=False, title="Algorithm", title_fontsize=8)
    ax.grid(ls=":", alpha=0.4)
    fig.savefig("figures/Figure2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figures/Figure2.png kaydedildi.")


if __name__ == "__main__":
    main()
