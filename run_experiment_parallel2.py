"""
run_experiment.py'nin PARALEL surumu.

Fark: 30 (ya da kac tane istiyorsaniz) bagimsiz seed'i SIRAYLA degil, ayni anda
birden fazla CPU cekirdeginde kosar. Sonuclar bilimsel olarak run_experiment.py
ile BIREBIR AYNIDIR (ayni core.py, ayni compare_algorithms, ayni seed'ler) --
sadece calisma suresi cekirdek sayinizla orantili kisalir.

Kullanim (run_experiment.py ile ayni parametreler + --workers):
    python run_experiment_parallel.py --routing cw2opt --pop 200 --gens 120 \
        --seeds 30 --out results_n30_cw2opt.csv --workers 8

--workers verilmezse, mevcut CPU cekirdegi sayisi kadar (os.cpu_count()) kullanilir.
Colab'da tipik olarak 2 (ucretsiz) ile 8+ (Colab Pro / yuksek RAM) cekirdek olur;
"Ortam turu" -> "Degistir" -> ekstra RAM/CPU secenegiyle kontrol edin
(Calisma Zamani > Calisma zamani turunu degistir).
"""
import argparse
import time
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from core import IRPData
from optimizer import compare_algorithms

ALGOS = ["Random", "NSGA-II", "SPEA2", "NSGA-III", "MOEA/D"]


def _run_one_seed(dataset, routing, pop, gens, run_id):
    """Tek bir seed'i kosan izole fonksiyon -- her worker process kendi
    IRPData/pymoo nesnelerini burada, kendi belleginde olusturur."""
    customers = pd.read_csv(f"{dataset}/customers.csv")
    fleet = pd.read_csv(f"{dataset}/fleet.csv")
    params = json.load(open(f"{dataset}/params.json", encoding="utf-8"))
    irp = IRPData(
        depot=(params.get("depot", {}).get("x", 0.0), params.get("depot", {}).get("y", 0.0)),
        customers=customers,
        fleet=fleet,
        periods=params["periods"],
        holding_cost_per_unit_per_period=params["holding_cost_per_unit_per_period"],
        emission_factor_g_per_km=params["emission_factor_g_per_km"],
        routing_method=routing,
    )
    t0 = time.perf_counter()
    df = compare_algorithms(irp, ALGOS, pop=pop, gens=gens, seed=run_id)
    df["run_id"] = run_id
    dt = time.perf_counter() - t0
    return run_id, df, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="veri setleri/literatürde var olan veri setleri/"
                     "test_sample_data-30 müşterili test verisi")
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--out", default="results_n30_full.csv")
    ap.add_argument("--routing", choices=["nn", "cw2opt"], default="nn")
    ap.add_argument("--workers", type=int, default=0,
                    help="Paralel process sayisi (0 = os.cpu_count() kullan)")
    args = ap.parse_args()

    workers = args.workers or os.cpu_count() or 1
    seed_ids = list(range(args.seed_start, args.seed_start + args.seeds))
    print(f"[routing={args.routing}] {len(seed_ids)} seed, {workers} paralel worker")

    t_all = time.perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(_run_one_seed, args.dataset, args.routing, args.pop, args.gens, rid): rid
            for rid in seed_ids
        }
        for fut in as_completed(futures):
            run_id, df, dt = fut.result()
            results[run_id] = df
            print(f"[run_id={run_id}] {len(df)} cozum, {dt:.1f} sn "
                  f"({len(results)}/{len(seed_ids)} tamamlandi)")

    # Seed sirasina gore birlestirip TEK SEFERDE yaz (paralelde parca parca
    # yazmak dosyayi karistirir; bu yuzden hepsi bitince tek CSV olarak kaydediyoruz)
    ordered = [results[rid] for rid in seed_ids]
    out_df = pd.concat(ordered, ignore_index=True)
    out_df.to_csv(args.out, index=False)

    dt_all = time.perf_counter() - t_all
    print(f"Tamamlandi. Toplam {len(out_df)} satir -> {args.out}  ({dt_all/60:.1f} dk)")


if __name__ == "__main__":
    main()
