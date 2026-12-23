"""
Makalenin Sekil 1, 3, 4 ve 5'ini mevcut sonuc CSV'lerinden yeniden uretir.

KULLANIM:
    python make_figures.py

GEREKSINIM:
    results_n30_full.csv, results_n50_full.csv, results_n100_full.csv
    dosyalari bu script ile ayni klasorde olmali.

CIKTI:
    figures/ klasorunde Figure1.png, Figure3.png, Figure4.png, Figure5.png
    (300 dpi, MDPI'ye gonderilebilir kalitede)

NOT: Sekil 2 (yakinsama egrisi) bu scriptle URETILEMEZ -- mevcut CSV'lerde
     jenerasyon-bazli gecmis yok. Onun icin ayri collect_convergence.py
     scriptini kullanin.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------- Ayarlar ----------------
FILES = {
    "N=30": "results_n30_full.csv",
    "N=50": "results_n50_full.csv",
    "N=100": "results_n100_full.csv",
}
OBJ = ["transport_cost", "inventory_cost", "co2_kg"]
USECOLS = ["algo", "run_id"] + OBJ          # 'freq' sutununu okumuyoruz (bellek icin)
ALGO_ORDER = ["NSGA-II", "NSGA-III", "SPEA2", "MOEA/D", "Random"]
COLORS = {
    "NSGA-II": "#1f77b4", "NSGA-III": "#2ca02c", "SPEA2": "#d62728",
    "MOEA/D": "#9467bd", "Random": "#ff7f0e",
}
OUTDIR = "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def load(path):
    print(f"  okunuyor: {path}")
    return pd.read_csv(path, usecols=USECOLS)


def pareto_mask(F):
    """F: (n,3) minimize edilecek amac matrisi. Domine edilmeyenler icin True dondurur.
    Aday kumesini adim adim kucullten standart yontem -- Pareto cephesi kucukse cok hizli."""
    n = F.shape[0]
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_eff[i]:
            continue
        # i tarafindan domine edilenleri aday kumesinden cikar
        is_eff[is_eff] = (np.any(F[is_eff] < F[i], axis=1)
                          | np.all(F[is_eff] == F[i], axis=1))
        is_eff[i] = True
    return is_eff


# ==================================================================
# SEKIL 1 -- Uretilen cozum sayisi vs kuresel Pareto cephesindeki sayi
# ==================================================================
def figure1(data):
    print("Sekil 1 hazirlaniyor...")
    df = data["N=30"]
    n_runs = df["run_id"].nunique()

    returned, on_front = [], []
    # Kuresel Pareto cephesi: Random haric (720k satir, O(n^2) olur) -- once
    # her algoritmanin kendi cozumlerini ornekleyip birlestirerek hesapliyoruz
    pool = []
    for a in ALGO_ORDER:
        sub = df.loc[df["algo"] == a, OBJ].to_numpy(float)
        if len(sub) > 20000:  # Random icin ornekleme
            idx = np.random.default_rng(0).choice(len(sub), 20000, replace=False)
            sub = sub[idx]
        pool.append((a, sub))
    allF = np.vstack([s for _, s in pool])
    labels = np.concatenate([[a] * len(s) for a, s in pool])
    gmask = pareto_mask(allF)

    for a in ALGO_ORDER:
        returned.append(len(df[df["algo"] == a]) / n_runs)
        on_front.append(int(((labels == a) & gmask).sum()))

    x = np.arange(len(ALGO_ORDER))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    b1 = ax.bar(x - w/2, returned, w, label="Solutions returned per run", color="#f0a30a")
    b2 = ax.bar(x + w/2, np.maximum(on_front, 0.5), w,
                label="Solutions on global Pareto front", color="#4da6ff")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(ALGO_ORDER)
    ax.set_ylabel("Count (log scale)"); ax.set_xlabel("Algorithm")
    ax.legend(frameon=False, loc="upper right")
    for rect, val in zip(b1, returned):
        ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()*1.1,
                f"{val:.0f}", ha="center", fontsize=7)
    for rect, val in zip(b2, on_front):
        ax.text(rect.get_x()+rect.get_width()/2, max(rect.get_height()*1.1, 0.6),
                f"{val:d}", ha="center", fontsize=7)
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.savefig(f"{OUTDIR}/Figure1.png"); plt.close(fig)
    print(f"    kaydedildi (N=30; kosum basina cozum: {dict(zip(ALGO_ORDER, np.round(returned,1)))})")


# ==================================================================
# SEKIL 3 -- 3B Pareto cepheleri (N=30 / 50 / 100)
# ==================================================================
def figure3(data):
    print("Sekil 3 hazirlaniyor...")
    algos = ["NSGA-II", "NSGA-III", "SPEA2", "MOEA/D"]  # orijinal sekilde Random yok
    fig = plt.figure(figsize=(7.2, 2.7))
    for k, size in enumerate(["N=30", "N=50", "N=100"]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        df = data[size]
        for a in algos:
            F = df.loc[df["algo"] == a, OBJ].to_numpy(float)
            if len(F) == 0:
                continue
            m = pareto_mask(F)
            P = F[m]
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=6, alpha=0.75,
                       color=COLORS[a], label=a, depthshade=False)
        ax.set_xlabel("Transport. Cost", labelpad=-4)
        ax.set_ylabel("Inventory Cost", labelpad=-4)
        ax.set_zlabel("CO$_2$ (kg)", labelpad=-4)
        ax.tick_params(labelsize=5, pad=-2)
        ax.set_title(f"({'abc'[k]}) {size}", fontsize=9)
        ax.view_init(elev=20, azim=-60)
    handles, labels_ = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.savefig(f"{OUTDIR}/Figure3.png"); plt.close(fig)
    print("    kaydedildi")


# ==================================================================
# SEKIL 4 -- N=100 icin 30 kosum uzerinde amac degerlerinin dagilimi
# ==================================================================
def figure4(data):
    print("Sekil 4 hazirlaniyor...")
    df = data["N=100"]
    # Her kosumda bulunan EN IYI cozum (Tablo 6 ile ayni tanim)
    best = df.groupby(["algo", "run_id"])[OBJ].min().reset_index()
    titles = ["Transportation Cost (N=100)", "Inventory Cost (N=100)", "CO$_2$ Emissions (N=100)"]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6))
    for ax, obj, title in zip(axes, OBJ, titles):
        vals = [best.loc[best["algo"] == a, obj].to_numpy() for a in ALGO_ORDER]
        bp = ax.boxplot(vals, labels=ALGO_ORDER, patch_artist=True, widths=0.55,
                        medianprops=dict(color="#e07b00", lw=1.3),
                        flierprops=dict(marker="o", ms=2.5, alpha=0.6))
        for patch, a in zip(bp["boxes"], ALGO_ORDER):
            patch.set_facecolor(COLORS[a]); patch.set_alpha(0.35)
        ax.set_title(title, fontsize=8.5)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/Figure4.png"); plt.close(fig)
    print("    kaydedildi")


# ==================================================================
# SEKIL 5 -- Tasima maliyeti ile CO2 arasindaki korelasyon
# ==================================================================
def figure5(data):
    print("Sekil 5 hazirlaniyor...")
    df = data["N=30"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for a in ALGO_ORDER:
        sub = df.loc[df["algo"] == a, ["transport_cost", "co2_kg"]].to_numpy(float)
        if len(sub) > 3000:  # gorsel netlik icin ornekleme
            sub = sub[rng.choice(len(sub), 3000, replace=False)]
        ax.scatter(sub[:, 0], sub[:, 1], s=5, alpha=0.45, color=COLORS[a], label=a,
                   edgecolors="none")
    x = df["transport_cost"].to_numpy(float)
    y = df["co2_kg"].to_numpy(float)
    r = np.corrcoef(x, y)[0, 1]
    b, a0 = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, b * xs + a0, color="#e07b00", lw=1.4, label="Least-squares fit")
    ax.set_xlabel("Transport Cost"); ax.set_ylabel("CO$_2$ (kg)")
    ax.legend(frameon=False, markerscale=2.5, loc="upper left")
    ax.text(0.97, 0.05, f"$r$ = {r:.3f}", transform=ax.transAxes,
            ha="right", fontsize=10, bbox=dict(fc="white", ec="0.7", alpha=0.9))
    ax.grid(ls=":", alpha=0.4)
    fig.savefig(f"{OUTDIR}/Figure5.png"); plt.close(fig)
    print(f"    kaydedildi (r = {r:.4f})")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print("Veri yukleniyor (dosyalar buyuk, birkac dakika surebilir)...")
    data = {k: load(v) for k, v in FILES.items()}
    print()
    figure1(data)
    figure3(data)
    figure4(data)
    figure5(data)
    print(f"\nTamamlandi. Sekiller '{OUTDIR}/' klasorunde.")
    print("Sekil 2 icin collect_convergence.py scriptini calistirin.")


if __name__ == "__main__":
    main()
