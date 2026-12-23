"""
Routing yontemi karsilastirmasi: Nearest-Neighbor (nn) vs Clarke-Wright + 2-opt (cw2opt).

Bu script, optimize ediciye (pymoo) DOKUNMADAN, tek bir veri seti uzerinde ayni
rastgele cozum kumesini iki routing yontemiyle degerlendirir ve mesafe/maliyet/CO2
farkini raporlar. Amac, hakemin sordugu "daha iyi bir rota sezgiseli sonuclari
degistirir mi?" sorusuna hizli, savunulabilir bir on-yanit uretmek:
  - Rota mesafesindeki ortalama iyilesme (%),
  - transport_km uzerinde ESLI Wilcoxon signed-rank testi (ayni cozumler),
  - envanter maliyetinin degismedigi (routing'den bagimsiz) dogrulamasi.

NOT: Bu, algoritma SIRALAMASININ (NSGA-II en iyi mi?) degismedigini gostermez.
Onun icin optimize ediciyi iki routing altinda kosup istatistikleri yeniden
uretmelisiniz (README'ye bakin). Bu script tamamlayici bir saglik kontroludur.

Kullanim:
    python routing_ablation.py --dataset "veri setleri/.../test_sample_data-30 ..." --samples 500
"""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from core import IRPData, evaluate_solution


def make_irp(dataset, routing_method):
    customers = pd.read_csv(f"{dataset}/customers.csv")
    fleet = pd.read_csv(f"{dataset}/fleet.csv")
    params = json.load(open(f"{dataset}/params.json", encoding="utf-8"))
    depot = (params.get("depot", {}).get("x", 0.0), params.get("depot", {}).get("y", 0.0))
    irp = IRPData(
        depot=depot,
        customers=customers,
        fleet=fleet,
        periods=params["periods"],
        holding_cost_per_unit_per_period=params["holding_cost_per_unit_per_period"],
        emission_factor_g_per_km=params["emission_factor_g_per_km"],
        routing_method=routing_method,
    )
    return irp, len(customers), params["periods"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="customers.csv/fleet.csv/params.json iceren klasor")
    ap.add_argument("--samples", type=int, default=500, help="Rastgele degerlendirilecek cozum sayisi")
    ap.add_argument("--fmax", type=int, default=5, help="Frekans karar degiskeninin ust siniri (1..fmax)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    irp_nn, ncust, periods = make_irp(args.dataset, "nn")
    irp_cw, _, _ = make_irp(args.dataset, "cw2opt")

    rng = np.random.default_rng(args.seed)
    km_nn, km_cw = [], []
    cost_nn, cost_cw = [], []
    co2_nn, co2_cw = [], []
    inv_gap = 0.0

    for _ in range(args.samples):
        fv = rng.integers(1, args.fmax + 1, ncust)
        tc_n, inv_n, co_n, kmn = evaluate_solution(irp_nn, fv)
        tc_c, inv_c, co_c, kmc = evaluate_solution(irp_cw, fv)
        km_nn.append(kmn); km_cw.append(kmc)
        cost_nn.append(tc_n); cost_cw.append(tc_c)
        co2_nn.append(co_n); co2_cw.append(co_c)
        inv_gap = max(inv_gap, abs(inv_n - inv_c))

    km_nn, km_cw = np.array(km_nn), np.array(km_cw)
    cost_nn, cost_cw = np.array(cost_nn), np.array(cost_cw)
    co2_nn, co2_cw = np.array(co2_nn), np.array(co2_cw)

    def summarize(name, a, b, unit=""):
        imp = 100.0 * (a - b) / a
        # Esli Wilcoxon: ayni cozumler iki yontemle degerlendirildi
        try:
            stat, p = wilcoxon(a, b)
            ptxt = f"p = {p:.2e}"
        except ValueError:
            ptxt = "p = n/a (tum farklar sifir)"
        print(f"\n{name}")
        print(f"  NN     : ortalama {a.mean():.2f}{unit}  (medyan {np.median(a):.2f})")
        print(f"  CW+2opt: ortalama {b.mean():.2f}{unit}  (medyan {np.median(b):.2f})")
        print(f"  Iyilesme: ortalama {imp.mean():.1f}%  (medyan {np.median(imp):.1f}%), "
              f"maks {imp.max():.1f}%, min {imp.min():.1f}%")
        print(f"  Esli Wilcoxon (NN>CW+2opt?): {ptxt}")

    print("=" * 68)
    print(f"Veri seti : {args.dataset}")
    print(f"Musteri={ncust}, donem={periods}, ornek cozum={args.samples}, frekans 1..{args.fmax}")
    print("=" * 68)
    summarize("Toplam rota mesafesi (transport_km)", km_nn, km_cw, " km")
    summarize("Ulastirma maliyeti (transport_cost)", cost_nn, cost_cw)
    summarize("CO2 (kg)", co2_nn, co2_cw)
    print(f"\nEnvanter maliyetinde en buyuk fark (routing'den bagimsiz olmali): {inv_gap:.3e}")
    print("=> ~0 ise routing degisikligi yalnizca mesafe-turevli amaclari etkiliyor demektir.")


if __name__ == "__main__":
    main()
