"""
run_experiment_parallel.py'nin KESINTIYE DAYANIKLI (resumable) surumu.

ONCEKI SURUMUN SORUNU: Tum sonuclari bellekte topluyor, tek CSV'yi ancak
TUM seed'ler bitince yaziyordu. Bilgisayar kapanirsa / islem yarida kesilirse,
tamamlanmis seed'lerin sonucu bile diske hic yazilmamis oluyordu -- ilerleme
tamamen kayboluyordu.

BU SURUMDE: her seed bitisinde SONUCU HEMEN diske yazariz (partial_results/
klasorune, bir seed = bir dosya). Script yeniden calistirildiginda, disk
uzerinde zaten sonucu olan seed'leri OTOMATIK ATLAR ve sadece eksik olanlari
kosar. Bilgisayar ne zaman kapanirsa kapansin, o ana kadar biten seed'ler
kaybolmaz; script'i tekrar calistirmak yeterlidir.

Kullanim (aynen ilk surum gibi):
    python run_experiment_parallel.py --routing cw2opt --pop 200 --gens 120 \
        --seeds 30 --workers 8 --out results_n100_cw2opt.csv --dataset "..."

Yarida kesilirse: AYNI KOMUTU TEKRAR CALISTIRIN. Zaten biten seed'ler
atlanir, sadece kalanlar kosulur. Hepsi bitince nihai CSV otomatik olusur.

Sadece elde var olan parca sonuclari birlestirip nihai CSV'yi gormek icin
(hicbir yeni koşum yapmadan):
    python run_experiment_parallel.py --merge-only --out results_n100_cw2opt.csv \
        --routing cw2opt --dataset "..."
"""
import argparse
import time
import json
import os
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from core import IRPData
from optimizer import compare_algorithms

ALGOS = ["Random", "NSGA-II", "SPEA2", "NSGA-III", "MOEA/D"]
PARTIAL_DIR = "partial_results"


def _tag(out_path, dataset, routing):
    """out dosyasi + dataset + routing'e ozgu, dosya adinda kullanilabilir bir etiket.
    Boylece n30/n50/n100 ya da nn/cw2opt parca dosyalari birbirine karismaz."""
    base = os.path.splitext(os.path.basename(out_path))[0]
    ds = os.path.basename(os.path.normpath(dataset)).replace(" ", "_")
    return f"{base}__{routing}__{ds}"


def _seed_path(tag, run_id):
    return os.path.join(PARTIAL_DIR, f"{tag}__seed{run_id:03d}.csv")


def _run_one_seed(dataset, routing, pop, gens, run_id, tag):
    """Tek bir seed'i kosar ve BITER BITMEZ kendi parca CSV'sine yazar.
    Boylece bu fonksiyon herhangi bir anda kesilse (islem oldurulse, guc
    kesilse) bile, o ana kadar TAMAMLANMIS seed'ler diskte kalir."""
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

    path = _seed_path(tag, run_id)
    tmp_path = path + ".tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)  # atomik: yariminda kesilirse .tmp kalir, path bozulmaz
    return run_id, len(df), dt


def _existing_seed_ids(tag):
    done = set()
    for f in glob.glob(os.path.join(PARTIAL_DIR, f"{tag}__seed*.csv")):
        try:
            rid = int(os.path.basename(f).split("__seed")[1].split(".csv")[0])
            done.add(rid)
        except (IndexError, ValueError):
            continue
    return done


def merge_partials(tag, seed_ids, out_path):
    frames = []
    missing = []
    for rid in seed_ids:
        p = _seed_path(tag, rid)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
        else:
            missing.append(rid)
    if frames:
        out_df = pd.concat(frames, ignore_index=True)
        out_df.to_csv(out_path, index=False)
        print(f"Birlestirildi: {len(frames)}/{len(seed_ids)} seed -> {out_path} "
              f"({len(out_df)} satir)")
    else:
        print("Henuz hicbir seed tamamlanmamis, birlestirilecek bir sey yok.")
    if missing:
        print(f"UYARI: {len(missing)} seed henuz eksik: {missing}")
    return len(missing) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--gens", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--out", default="results_full.csv")
    ap.add_argument("--routing", choices=["nn", "cw2opt"], default="nn")
    ap.add_argument("--workers", type=int, default=0,
                    help="Paralel process sayisi (0 = os.cpu_count() kullan)")
    ap.add_argument("--merge-only", action="store_true",
                    help="Hicbir seed kosmadan, elde olan parca dosyalari birlestirip cik")
    args = ap.parse_args()

    os.makedirs(PARTIAL_DIR, exist_ok=True)
    tag = _tag(args.out, args.dataset, args.routing)
    seed_ids = list(range(args.seed_start, args.seed_start + args.seeds))

    if args.merge_only:
        merge_partials(tag, seed_ids, args.out)
        return

    already_done = _existing_seed_ids(tag) & set(seed_ids)
    todo = [rid for rid in seed_ids if rid not in already_done]

    # --- TESHIS (debug) CIKTISI ---
    pattern = os.path.join(PARTIAL_DIR, f"{tag}__seed*.csv")
    print(f"[debug] hesaplanan tag        : {tag}")
    print(f"[debug] aranan dosya deseni   : {pattern}")
    all_files_in_dir = sorted(os.listdir(PARTIAL_DIR)) if os.path.isdir(PARTIAL_DIR) else []
    print(f"[debug] partial_results icinde toplam {len(all_files_in_dir)} dosya var (tag'e bakilmaksizin)")
    if all_files_in_dir:
        print(f"[debug] ilk 3 dosya adi ornegi:")
        for f in all_files_in_dir[:3]:
            print(f"         {f!r}")
    # --- TESHIS SONU ---

    workers = args.workers or os.cpu_count() or 1
    print(f"[routing={args.routing}] [dataset={args.dataset}]")
    print(f"Toplam seed: {len(seed_ids)}  |  Zaten tamamlanmis (diskte bulundu): "
          f"{len(already_done)}  |  Kalan: {len(todo)}  |  Worker: {workers}")

    if not todo:
        print("Kosulacak yeni seed yok, dogrudan birlestiriliyor.")
        merge_partials(tag, seed_ids, args.out)
        return

    t_all = time.perf_counter()
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(_run_one_seed, args.dataset, args.routing, args.pop, args.gens, rid, tag): rid
            for rid in todo
        }
        for fut in as_completed(futures):
            rid = futures[fut]
            try:
                run_id, n_rows, dt = fut.result()
                completed += 1
                print(f"[run_id={run_id}] {n_rows} cozum, {dt:.1f} sn "
                      f"({completed}/{len(todo)} yeni tamamlandi, diske yazildi)")
            except Exception as e:
                print(f"[run_id={rid}] HATA: {e!r}  (bu seed ATLANDI, diger seed'ler devam ediyor)")

    dt_all = time.perf_counter() - t_all
    print(f"\nBu oturumda {completed}/{len(todo)} seed tamamlandi ({dt_all/60:.1f} dk).")

    all_done = merge_partials(tag, seed_ids, args.out)
    if not all_done:
        print("Bazi seed'ler hala eksik (hata aldi ya da kesildi). "
              "AYNI KOMUTU TEKRAR CALISTIRIN -- sadece eksikler kosulacak.")


if __name__ == "__main__":
    main()
