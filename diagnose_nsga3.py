"""
NSGA-III'ün neden az sayida benzersiz (non-dominated) cozum urettigini
teshis eden script.

KULLANIM:
    python diagnose_nsga3.py

Bu script 4 ayri test yapar ve her birinin ne anlama geldigini ekrana yazar.
core.py ve optimizer.py'nin klasörler kök dosyada olmalı
"""
import pandas as pd
import numpy as np
from core import IRPData
from optimizer import _pymoo_problem
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair

# ---- Ayarlar: kendi veri setinizin yoluna gore duzenleyin ----
DATASET = ("veri setleri/literatürde var olan veri setleri/"
           "veri_seti_N100")
SEED = 0


def load_irp(dataset_path):
    customers = pd.read_csv(f"{dataset_path}/customers.csv")
    fleet = pd.read_csv(f"{dataset_path}/fleet.csv")
    import json
    params = json.load(open(f"{dataset_path}/params.json", encoding="utf-8"))
    return IRPData(
        depot=(0, 0), customers=customers, fleet=fleet,
        periods=params["periods"],
        holding_cost_per_unit_per_period=params["holding_cost_per_unit_per_period"],
        emission_factor_g_per_km=params["emission_factor_g_per_km"],
    )


def run_nsga3(irp, pop, gens, n_partitions, eta_crossover, eta_mutation, seed=SEED):
    problem = _pymoo_problem(irp)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=n_partitions)
    algo = NSGA3(
        pop_size=pop, ref_dirs=ref_dirs, sampling=IntegerRandomSampling(),
        crossover=SBX(prob=1.0, eta=eta_crossover, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=eta_mutation, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
    res = minimize(problem, algo, get_termination("n_gen", gens), seed=seed, verbose=False)
    return res, len(ref_dirs)


def main():
    print("Veri seti yukleniyor:", DATASET)
    irp = load_irp(DATASET)

    # ---- TEST 1: Final populasyonun TAMAMI cesitli mi, yoksa sadece "non-dominated" kume mi kucuk? ----
    print("\n=== TEST 1: Populasyon cesitliligi vs 'non-dominated' kume buyuklugu ===")
    res, n_ref = run_nsga3(irp, pop=100, gens=15, n_partitions=12, eta_crossover=20, eta_mutation=25)
    pop_X = res.pop.get("X")
    pop_F = res.pop.get("F")
    print(f"Referans yon sayisi: {n_ref}")
    print(f"Final populasyon boyutu: {pop_X.shape[0]}")
    print(f"Final populasyonda BENZERSIZ cozum (X) sayisi: {len(np.unique(pop_X, axis=0))}  <- yuksekse arama calisiyor demektir")
    print(f"pymoo'nun 'non-dominated' olarak dondurdugu (res.X) sayi: {res.X.shape[0]}  <- bu, gercekten Pareto-optimal olan alt kume")
    print("YORUM: Eger ilk sayi yuksek ama ikinci sayi dusukse, algoritma cesitlilik uretiyor")
    print("       ama bu cesitli bireylerin cogu BIRBIRINE GORE domine ediliyor demektir.")

    # ---- TEST 2: Mutasyon/caprazlama parametreleri (eta) etkisi ----
    print("\n=== TEST 2: Farkli eta (mutasyon/caprazlama siddeti) degerleriyle karsilastirma ===")
    for eta_c, eta_m, label in [(20, 25, "orijinal (NSGA-III icin kullanilan)"),
                                  (15, 20, "NSGA-II ile ayni (daha az muhafazakar)")]:
        res, _ = run_nsga3(irp, pop=100, gens=15, n_partitions=12, eta_crossover=eta_c, eta_mutation=eta_m)
        print(f"  eta=({eta_c},{eta_m}) [{label}] -> non-dominated sayisi: {res.X.shape[0]}")

    # ---- TEST 3: Referans yon sayisinin etkisi ----
    print("\n=== TEST 3: Referans yon sayisi (n_partitions) degistikce non-dominated sayisi ===")
    for n_part in [6, 8, 12]:
        res, n_ref = run_nsga3(irp, pop=100, gens=15, n_partitions=n_part, eta_crossover=20, eta_mutation=25)
        print(f"  n_partitions={n_part} ({n_ref} referans yonu) -> non-dominated sayisi: {res.X.shape[0]}")
    print("YORUM: Sayi referans yonu sayisiyla ORANTILI degisiyorsa, NSGA-III 'her yon icin ~1 temsilci'")
    print("       hedefine gore calisiyor demektir -- bu TASARIM GEREGI, hata degil.")

    # ---- TEST 4: Jenerasyon sayisi arttikca hedefe (ref_dirs sayisina) yaklasiyor mu? ----
    print("\n=== TEST 4: Jenerasyon sayisi arttikca non-dominated sayisi hedefe yaklasiyor mu ===")
    for gens in [15, 40]:
        res, n_ref = run_nsga3(irp, pop=100, gens=gens, n_partitions=8, eta_crossover=20, eta_mutation=25)
        print(f"  gens={gens} (hedef={n_ref}) -> non-dominated sayisi: {res.X.shape[0]}")
    print("YORUM: Sayi hedefe (n_ref) yavas yaklasiyor ama gens=120'de bile ~13-15'te")
    print("       plato yapiyorsa (ana deneyde gordugumuz gibi), bu discrete/tamsayi karar")
    print("       uzayinin dogal bir sinirlamasi -- kolay bir parametre duzeltmesiyle cozulmuyor.")

   
if __name__ == "__main__":
    main()
