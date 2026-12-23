import numpy as np
import pandas as pd
import time
from core import IRPData, evaluate_solution

# REMOVED THIS LINE TO FIX CIRCULAR IMPORT:
# from optimizer import compare_algorithms, pareto_mask, summary_table

def random_search(irpdata: IRPData, pop: int, gens: int, seed: int):
    rng = np.random.default_rng(seed)
    size = irpdata.customers.shape[0]
    records = []
    t0 = time.perf_counter()
    for g in range(gens):
        popX = rng.integers(1, irpdata.periods+1, size=(pop, size))
        for i in range(pop):
            freq = popX[i]
            tc, ic, co2, km = evaluate_solution(irpdata, freq)
            records.append({"algo": "Random", "gen": g, "idx": i,
                            "transport_cost": tc, "inventory_cost": ic, "co2_kg": co2, "km": km,
                            "freq": freq.tolist()})
    dur = time.perf_counter() - t0
    df = pd.DataFrame(records)
    df["runtime_sec"] = dur
    return df

def _has_pymoo():
    try:
        import pymoo  # noqa: F401
        return True
    except Exception:
        return False

def _pymoo_problem(irpdata: IRPData):
    if not _has_pymoo():
        return None
    
    from pymoo.core.problem import Problem
    
    class IRPFrequencyProblem(Problem):
        def __init__(self, irpdata: IRPData):
            n_var = irpdata.customers.shape[0]
            xl = np.ones(n_var, dtype=int)
            xu = np.ones(n_var, dtype=int) * irpdata.periods
            super().__init__(n_var=n_var, n_obj=3, n_constr=0, xl=xl, xu=xu, 
                           elementwise_evaluation=False, vtype=int)
            self.irpdata = irpdata
        
        def _evaluate(self, x, out, *args, **kwargs):
            n_pop = x.shape[0]
            objectives = np.zeros((n_pop, 3))
            
            for i in range(n_pop):
                tc, ic, co2, _ = evaluate_solution(self.irpdata, x[i].astype(int))
                objectives[i] = [tc, ic, co2]
            
            out["F"] = objectives
    
    return IRPFrequencyProblem(irpdata)

def _eval_set(irpdata, X, algo_name, gens):
    rows = []
    for x in X:
        tc, ic, co2, km = evaluate_solution(irpdata, x.astype(int))
        rows.append({"algo": algo_name, "gen": gens, "idx": 0,
                     "transport_cost": tc, "inventory_cost": ic, "co2_kg": co2, "km": km,
                     "freq": x.astype(int).tolist()})
    return pd.DataFrame(rows)

def nsga2(irpdata: IRPData, pop: int, gens: int, seed: int):
    if not _has_pymoo():
        return pd.DataFrame()
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    
    problem = _pymoo_problem(irpdata)
    algorithm = NSGA2(
        pop_size=pop,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=1.0, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True
    )
    t0 = time.perf_counter()
    res = minimize(problem, algorithm, get_termination("n_gen", gens), seed=seed, verbose=False)
    dur = time.perf_counter() - t0
    X = getattr(res, "X", np.empty((0, problem.n_var), dtype=int))
    df = _eval_set(irpdata, X, "NSGA-II", gens)
    df["runtime_sec"] = dur
    return df

def spea2(irpdata: IRPData, pop: int, gens: int, seed: int):
    if not _has_pymoo():
        return pd.DataFrame()
    from pymoo.algorithms.moo.spea2 import SPEA2
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    
    problem = _pymoo_problem(irpdata)
    algorithm = SPEA2(
        pop_size=pop,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=1.0, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True
    )
    t0 = time.perf_counter()
    res = minimize(problem, algorithm, get_termination("n_gen", gens), seed=seed, verbose=False)
    dur = time.perf_counter() - t0
    X = getattr(res, "X", np.empty((0, problem.n_var), dtype=int))
    df = _eval_set(irpdata, X, "SPEA2", gens)
    df["runtime_sec"] = dur
    return df

def nsga3(irpdata: IRPData, pop: int, gens: int, seed: int):
    if not _has_pymoo():
        return pd.DataFrame()
    from pymoo.util.ref_dirs import get_reference_directions
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    
    problem = _pymoo_problem(irpdata)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
    algorithm = NSGA3(
        pop_size=pop,
        ref_dirs=ref_dirs,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=1.0, eta=20, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=25, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True
    )
    t0 = time.perf_counter()
    res = minimize(problem, algorithm, get_termination("n_gen", gens), seed=seed, verbose=False)
    dur = time.perf_counter() - t0
    X = getattr(res, "X", np.empty((0, problem.n_var), dtype=int))
    df = _eval_set(irpdata, X, "NSGA-III", gens)
    df["runtime_sec"] = dur
    return df

def moead(irpdata: IRPData, pop: int, gens: int, seed: int):
    if not _has_pymoo():
        return pd.DataFrame()
    from pymoo.util.ref_dirs import get_reference_directions
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.decomposition.pbi import PBI
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    
    problem = _pymoo_problem(irpdata)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12, seed=seed)
    algorithm = MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=15,
        decomposition=PBI(),
        prob_neighbor_mating=0.7,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=1.0, eta=20, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=25, vtype=float, repair=RoundingRepair())
    )
    t0 = time.perf_counter()
    res = minimize(problem, algorithm, get_termination("n_gen", gens), seed=seed, verbose=False)
    dur = time.perf_counter() - t0
    X = getattr(res, "X", np.empty((0, problem.n_var), dtype=int))
    df = _eval_set(irpdata, X, "MOEA/D", gens)
    df["runtime_sec"] = dur
    return df

def vrp_baseline(irpdata: IRPData):
    """
    VRP Baseline: All customers visited every period
    This represents the traditional approach without inventory optimization
    """
    n_customers = irpdata.customers.shape[0]
    # Frequency = periods means visit every period
    freq = np.ones(n_customers, dtype=int) * irpdata.periods
    tc, ic, co2, km = evaluate_solution(irpdata, freq)
    
    df = pd.DataFrame([{
        "algo": "VRP-Baseline",
        "gen": 0,
        "idx": 0,
        "transport_cost": tc,
        "inventory_cost": ic,
        "co2_kg": co2,
        "km": km,
        "freq": freq.tolist()
    }])
    df["runtime_sec"] = 0.0
    return df

def hypervolume(df: pd.DataFrame, ref_point=None):
    try:
        from pymoo.indicators.hv import HV
    except Exception:
        return None
    if df.empty:
        return None
    F = df[["transport_cost","inventory_cost","co2_kg"]].to_numpy(float)
    # ref_point MUTLAKA tüm algoritmalar arasında paylaşılan/ortak bir nokta olmalı;
    # aksi halde her algoritmanın HV'si farklı bir ölçekte hesaplanır ve karşılaştırılamaz.
    if ref_point is None:
        ref_point = F.max(axis=0) * 1.1
    hv = HV(ref_point=ref_point)
    try:
        return float(hv(F))
    except Exception:
        return None

def igd_to_ref(df: pd.DataFrame, refF: np.ndarray):
    try:
        from pymoo.indicators.igd import IGD
    except Exception:
        return None
    if df.empty or refF is None or refF.size == 0:
        return None
    F = df[["transport_cost","inventory_cost","co2_kg"]].to_numpy(float)
    try:
        return float(IGD(refF)(F))
    except Exception:
        return None

def compare_algorithms(irpdata: IRPData, algos, pop, gens, seed):
    results = []
    for a in algos:
        if a == "Random":
            df = random_search(irpdata, pop, gens, seed)
        elif a == "NSGA-II":
            df = nsga2(irpdata, pop, gens, seed)
        elif a == "SPEA2":
            df = spea2(irpdata, pop, gens, seed)
        elif a == "NSGA-III":
            df = nsga3(irpdata, pop, gens, seed)
        elif a == "MOEA/D":
            df = moead(irpdata, pop, gens, seed)
        elif a == "VRP-Baseline":
            df = vrp_baseline(irpdata)
        else:
            df = pd.DataFrame()
        if not df.empty:
            df["algo"] = a
        results.append(df)
    out = pd.concat([d for d in results if not d.empty], ignore_index=True) if results else pd.DataFrame()
    return out

def pareto_mask(df):
    A = df[["transport_cost","inventory_cost","co2_kg"]].to_numpy(float)
    keep = np.ones(A.shape[0], dtype=bool)
    for i, a in enumerate(A):
        if keep[i]:
            keep[keep] = np.any(A[keep] < a, axis=1) | np.all(A[keep] == a, axis=1)
            keep[i] = True
    return keep

def summary_table(df_all):
    if df_all.empty:
        return pd.DataFrame()
    # Global Pareto as reference
    mask = pareto_mask(df_all)
    pareto_all = df_all.loc[mask]
    refF = pareto_all[["transport_cost","inventory_cost","co2_kg"]].to_numpy(float)

    # HV için TÜM algoritmalar arasında PAYLAŞILAN tek bir referans noktası
    # (aksi halde her algoritmanın HV'si farklı bir ölçekte hesaplanır ve
    # "NSGA-II'nin HV'si SPEA2'den yüksek" gibi karşılaştırmalar anlamsız olur).
    shared_ref = df_all[["transport_cost","inventory_cost","co2_kg"]].to_numpy(float).max(axis=0) * 1.1

    rows = []
    for algo, sdf in df_all.groupby("algo"):
        if sdf.empty:
            continue
        hv = hypervolume(sdf, ref_point=shared_ref)
        igd = igd_to_ref(sdf, refF)
        rows.append({
            "algo": algo,
            "n_solutions": int(sdf.shape[0]),
            "n_on_global_pareto": int((pareto_all["algo"]==algo).sum()),
            "hv (↑ better, shared ref)": hv,
            "igd to global pareto (↓ better)": igd,
            "min_transport": float(sdf["transport_cost"].min()),
            "min_inventory": float(sdf["inventory_cost"].min()),
            "min_co2": float(sdf["co2_kg"].min()),
            "avg_transport": float(sdf["transport_cost"].mean()),
            "avg_inventory": float(sdf["inventory_cost"].mean()),
            "avg_co2": float(sdf["co2_kg"].mean()),
            "std_transport": float(sdf["transport_cost"].std(ddof=0)),
            "std_inventory": float(sdf["inventory_cost"].std(ddof=0)),
            "std_co2": float(sdf["co2_kg"].std(ddof=0)),
            "runtime_sec (approx)": float(sdf["runtime_sec"].max() if "runtime_sec" in sdf else np.nan)
        })
    return pd.DataFrame(rows).sort_values("algo")


def statistical_tests(df_all, objectives=("transport_cost", "inventory_cost", "co2_kg"), alpha=0.05):
    """Makalenin Bölüm 4.3 / Tablo 7'sindeki metodolojiyi uygular:
    - Her amaç fonksiyonu için Kruskal-Wallis testi (algoritmalar arasında genel fark var mı?)
    - Anlamlıysa, ikili Wilcoxon rank-sum testleri + Bonferroni düzeltmesi + etki büyüklüğü (r)

    ÖNEMLİ KISIT: Bu fonksiyon df_all içindeki HER ALGORİTMA için mevcut olan
    gözlem grubunu (ör. bir popülasyondaki bireyler ya da birden fazla bağımsız
    koşumun sonuçları) karşılaştırır. Makaledeki gibi "30 bağımsız koşum" temelli
    bir teste dönüştürmek için compare_algorithms'ı 30 farklı random_seed ile
    çağırıp her algoritmanın HER KOŞUMDAN TEK BİR ÖZET DEĞERİNİ (ör. o koşumun
    en iyi/ortalama çözümü) bu fonksiyona vermeniz gerekir; aksi halde aynı
    koşumun popülasyon içi bireyleri bağımsız gözlem değil, birbirine bağımlı
    (correlated) örnekler olur ve p-değerleri iyimser (yanıltıcı düşük) çıkabilir.
    """
    from scipy.stats import kruskal, mannwhitneyu
    from itertools import combinations

    algos = sorted(df_all["algo"].unique())
    kw_rows = []
    pairwise_rows = []

    for obj in objectives:
        groups = {a: df_all.loc[df_all["algo"] == a, obj].to_numpy(float) for a in algos}
        groups = {a: g for a, g in groups.items() if len(g) > 0}
        valid_algos = [a for a in algos if a in groups and len(groups[a]) > 1]

        if len(valid_algos) < 2:
            kw_rows.append({"objective": obj, "H": None, "df": None, "p_value": None,
                             "note": "Karşılaştırma için en az 2 algoritmada >1 gözlem gerekli"})
            continue

        H, p = kruskal(*[groups[a] for a in valid_algos])
        kw_rows.append({"objective": obj, "H": float(H), "df": len(valid_algos) - 1, "p_value": float(p)})

        if p >= alpha:
            continue  # Kruskal-Wallis anlamlı değilse ikili testlere geçilmez

        pairs = list(combinations(valid_algos, 2))
        bonferroni_alpha = alpha / len(pairs)
        for a1, a2 in pairs:
            x, y = groups[a1], groups[a2]
            try:
                U, p_pair = mannwhitneyu(x, y, alternative="two-sided")
            except ValueError:
                continue
            n1, n2 = len(x), len(y)
            # Wilcoxon rank-sum / Mann-Whitney U'dan Z ve etki büyüklüğü r = Z / sqrt(N)
            mu_U = n1 * n2 / 2
            sigma_U = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
            z = (U - mu_U) / sigma_U if sigma_U > 0 else 0.0
            r = abs(z) / np.sqrt(n1 + n2)
            pairwise_rows.append({
                "objective": obj, "pair": f"{a1} vs {a2}",
                "p_value": float(p_pair),
                "p_bonferroni_threshold": float(bonferroni_alpha),
                "significant_after_bonferroni": bool(p_pair < bonferroni_alpha),
                "effect_size_r": float(r),
            })

    return pd.DataFrame(kw_rows), pd.DataFrame(pairwise_rows)