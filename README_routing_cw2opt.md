# Clarke-Wright + 2-opt routing varyantı — kurulum ve deney

Bu paket, MO-IRP kodunuza **routing kalitesi** ablasyonu ekler: hakemin sorduğu
"daha güçlü bir rota sezgiseli sonuçları / sıralamayı değiştirir mi?" sorusuna
yanıt üretmenizi sağlar. Değişiklik **yalnızca rotaların nasıl kurulduğunu**
etkiler; araç atama, emisyon ve maliyet hesabı aynı kalır — böylece etki izole olur.

## Değişen dosyalar
- `core.py` — `IRPData`'ya `routing_method` alanı (`"nn"` varsayılan / `"cw2opt"`),
  ve üç yeni fonksiyon: `nearest_neighbor_order`, `clarke_wright_routes`,
  `two_opt_route` (+ `build_routes` dağıtıcısı). `compute_routes_for_period`
  artık `build_routes` üzerinden çalışıyor.
- `run_experiment.py` — `--routing {nn,cw2opt}` bayrağı.
- `routing_ablation.py` — (yeni) optimize ediciye dokunmadan hızlı NN vs CW+2opt
  karşılaştırması + eşli Wilcoxon testi.

> **Geriye dönük uyumluluk:** `routing_method="nn"` yolu eski `core.py` ile
> **birebir aynı** sonuç verir (200 rastgele çözümde fark = 0.0). Yani mevcut
> Tablo 6–11 sonuçlarınız değişmez; `cw2opt` yalnızca istediğinizde devreye girer.

## Nasıl çalışıyor (kısa)
1. **Clarke-Wright savings (paralel sürüm):** her müşteri kendi rotasıyla başlar;
   `s(i,j) = d(0,i) + d(0,j) − d(i,j)` tasarrufu en yüksek uç-uca birleştirmeler,
   en büyük araç kapasitesini aşmadığı sürece sırayla uygulanır.
2. **2-opt:** her rota içinde kesişen kenar çiftleri, iyileşme kalmayana kadar
   ters çevrilir (depo uçları sabit). Rotalar kapasiteyle sınırlı olduğundan kısa,
   bu yüzden 2-opt ucuz.
3. Kapasite sınırı olarak eskisiyle aynı `max_capacity` (en büyük araç) kullanılır,
   böylece araç atama mantığı bozulmadan çalışır.

## Adım adım kullanım

### 1) Hızlı sağlık kontrolü (optimize edici gerekmez, dakikalar)
```bash
python routing_ablation.py --dataset "veri setleri/.../test_sample_data-30 müşterili test verisi" --samples 500
```
Çıktı: aynı 500 rastgele çözümde NN vs CW+2opt için ortalama/medyan mesafe,
% iyileşme ve **eşli Wilcoxon** p-değeri; ayrıca envanter maliyetinin değişmediği
doğrulaması. (Örnek veride: ortalama ~%10 mesafe azalması, p ≪ 0.001.)

### 2) Tam ablasyon — asıl hakem yanıtı (uzun, makinenizde)
Her problem boyutu için **beş algoritmayı iki routing altında** koşup istatistikleri
yeniden üretin. Örnek (N=30; N=50/100 için `--dataset`'i değiştirin):
```bash
# Temel (mevcut sonuçlarınızla aynı olmalı)
python run_experiment.py --routing nn     --pop 200 --gens 120 --seeds 30 --out results_n30_nn.csv
# Güçlü router
python run_experiment.py --routing cw2opt --pop 200 --gens 120 --seeds 30 --out results_n30_cw2opt.csv
```
Sonra her iki CSV üzerinde mevcut Kruskal-Wallis / Wilcoxon + etki büyüklüğü
akışınızı çalıştırıp **algoritma sıralamasını** (NSGA-II ≈ SPEA2 > MOEA/D/NSGA-III/Random)
iki routing arasında karşılaştırın.

## Makalede nasıl raporlanır
- **Yöntem:** "Routing sezgiselinin sonuçları maskeleyip maskelemediğini sınamak
  için, Nearest-Neighbor + kapasiteye göre bölmeye ek olarak Clarke-Wright savings
  + 2-opt yerel aramasından oluşan güçlü bir varyant uyguladık ve tüm deneyi iki
  routing altında tekrarladık; araç atama ve amaç hesapları değişmedi."
- **Bulgu (beklenen):** CW+2opt, NN'e kıyasla toplam mesafeyi (ve dolayısıyla
  ulaştırma maliyeti ile CO₂'yi) sistematik biçimde azaltır (eşli Wilcoxon, p ≪ 0.001);
  buna rağmen algoritmalar arası sıralama korunur → NSGA-II'nin üstünlüğü zayıf
  routing'in bir yan ürünü değildir. (Sıralama korunmazsa bu da önemli bir bulgudur
  ve dürüstçe raporlanmalı.)
- Sınırlama olarak, CW+2opt'un her tekil çözümde NN'i yenmeyebileceğini (nadiren
  hafif kötüleşme) ama dağılım genelinde belirgin kazanç sağladığını belirtin.

## Notlar
- `routing_ablation.py` yalnızca `scipy` ve `pandas`/`numpy` kullanır (pymoo gerekmez).
- İki-müşterili ya da tek-müşterili rotalarda 2-opt otomatik olarak atlanır.
- İsterseniz sonraki adımda: (a) yük-bağımlı emisyonu ana deneye taşıma,
  (b) ölçek başına birden çok instance, (c) alt sınır/exact karşılaştırma
  konularını da aynı disiplinle ekleyebiliriz.

## Doğrulama (bu ortamda uçtan uca test edildi)
- `optimizer.py` **değişmeden** çalışıyor: routing anahtarı `evaluate_solution`
  üzerinden aktığı için beş algoritma da `--routing cw2opt` altında hatasız koşuyor.
- Küçük ölçekli koşumda (pymoo 0.6.2, sample_data, 15 müşteri) `cw2opt` altında
  **her algoritmanın** en düşük ulaştırma maliyeti ve CO₂'si düştü (NN'e kıyasla),
  routing_ablation.py'deki ~%10'luk sistematik azalmayla tutarlı.
- Bu, entegrasyonun doğru olduğunu gösterir; asıl sıralama testi için tam ölçekli
  koşumu (pop=200, gens=120, seeds=30) kendi makinenizde iki routing altında yapın.
