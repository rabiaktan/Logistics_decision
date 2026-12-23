"""
Var olan, elinizde zaten bulunan birlesik bir sonuc CSV'sini (ornegin sizde
mevcut 24-seed'lik results_n30_cw2opt.csv), run_experiment_parallel.py'nin
bekledigi "partial_results/" formatina boler.

NEDEN BU SCRIPT VAR: Once bu dosyalari bir zip icinde gonderip Windows'ta
acmanizi istemistim, ama Windows'un yerlesik "Tumunu Ayikla" ozelligi bazi
zip'lerdeki Turkce (ü, ş) karakterleri yanlis kod sayfasiyla yorumlayip dosya
adlarini bozdu (ornegin "müşterili" -> "m├╝┼şterili"). Bu script, aynı isi
DOGRUDAN SIZIN BILGISAYARINIZDA, Python ile yaptigi icin bu sorunu tamamen
ortadan kaldirir -- zip'e, Windows Explorer'a hic ihtiyac yok.

Kullanim: elinizdeki mevcut (tamamlanmis kismini iceren) CSV'yi kaynak olarak
verin; --out, --dataset, --routing PARAMETRELERI run_experiment_parallel.py'de
KULLANACAGINIZ komuttakiyle BIREBIR AYNI olmali (aksi halde 'tag' uyusmaz ve
yine tanilmaz):

    python prime_partial_results.py --source-csv results_n30_cw2opt.csv ^
        --out results_n30_cw2opt.csv --routing cw2opt ^
        --dataset "veri setleri\\literatürde var olan veri setleri\\test_sample_data-30 müşterili test verisi"

Calistirdiktan sonra ayni ana komutu (run_experiment_parallel.py ...) calistirin;
artik "Zaten tamamlanmis" sayisi kaynak CSV'deki seed sayisina esit cikmali.
"""
import argparse
import os
import pandas as pd


def _tag(out_path, dataset, routing):
    base = os.path.splitext(os.path.basename(out_path))[0]
    ds = os.path.basename(os.path.normpath(dataset)).replace(" ", "_")
    return f"{base}__{routing}__{ds}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-csv", required=True,
                    help="Halihazirda elinizde olan, kismen/tamamen dolu birlesik sonuc CSV'si")
    ap.add_argument("--out", required=True,
                    help="run_experiment_parallel.py'de kullanacaginiz --out ile AYNI deger")
    ap.add_argument("--dataset", required=True,
                    help="run_experiment_parallel.py'de kullanacaginiz --dataset ile AYNI deger")
    ap.add_argument("--routing", required=True, choices=["nn", "cw2opt"])
    args = ap.parse_args()

    os.makedirs("partial_results", exist_ok=True)
    tag = _tag(args.out, args.dataset, args.routing)
    print(f"Hesaplanan tag: {tag}")

    df = pd.read_csv(args.source_csv)
    if "run_id" not in df.columns:
        raise SystemExit("HATA: kaynak CSV'de 'run_id' sutunu yok, bu dosya seed bazinda bolunemez.")

    n = 0
    for rid, sub in df.groupby("run_id"):
        path = os.path.join("partial_results", f"{tag}__seed{int(rid):03d}.csv")
        sub.to_csv(path, index=False)
        n += 1

    print(f"Tamamlandi: {n} seed, partial_results/ klasorune yazildi.")
    print("Simdi ayni parametrelerle run_experiment_parallel.py'yi calistirabilirsiniz; "
          f"'Zaten tamamlanmis' sayisi {n} olarak gorunmeli.")


if __name__ == "__main__":
    main()
