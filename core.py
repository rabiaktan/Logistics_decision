import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class IRPData:
    depot: tuple
    customers: pd.DataFrame
    fleet: pd.DataFrame
    periods: int
    holding_cost_per_unit_per_period: float
    emission_factor_g_per_km: float
    cost_per_km_default: float = 1.0
    # --- Hakem 2'nin duyarlılık analizi talebi için eklenen, isteğe bağlı alanlar ---
    # holding_cost_vec: None ise eski davranış (tekdüze h) korunur; verilirse
    # her müşteri kendi holding_cost_vec[i] değerini kullanır (heterojen senaryo).
    holding_cost_vec: np.ndarray = None
    # load_dependent_emission: False ise eski davranış (sabit emisyon faktörü) korunur;
    # True ise emisyon, aracın kapasitesine göre yük oranıyla ölçeklenir.
    load_dependent_emission: bool = False
    # routing_method: "nn" (varsayilan, eski Nearest-Neighbor + split davranisi,
    # geriye donuk uyumluluk icin) ya da "cw2opt" (Clarke-Wright savings + 2-opt).
    # Sadece rotalarin nasil KURULDUGUNU degistirir; arac atama/emisyon/maliyet
    # hesabi aynidir -- bu da routing kalitesinin etkisini izole eder.
    routing_method: str = "nn"

def euclidean(a, b):
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def distance_matrix(coords):
    n = len(coords)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = euclidean(coords[i], coords[j])
            D[i, j] = D[j, i] = d
    return D

def split_routes(capacity, demands, order):
    tours, current, load = [], [0], 0.0
    for node in order:
        dem = float(demands.get(node, 0.0))
        if load + dem > capacity and len(current) > 1:
            current.append(0)
            tours.append(current)
            current, load = [0], 0.0
        current.append(node)
        load += dem
    current.append(0)
    tours.append(current)
    return tours

def tour_length(tour, D):
    return sum(D[tour[k], tour[k+1]] for k in range(len(tour)-1))

# ---------------------------------------------------------------------------
# Rota kurma yontemleri
# Dugum indeksleri: 0 = depo, 1..n = o donemde ziyaret edilen musteriler.
# ---------------------------------------------------------------------------

def nearest_neighbor_order(D, n, start=1):
    """Eski davranisin birebir ayni cikarilmis hali: 'start' dugumunden basla,
    her adimda en yakin ziyaret edilmemis musteriye git. Tek bir dev tur uretir;
    kapasiteye gore bolme isini cagiran taraf split_routes ile yapar."""
    remaining = set(range(1, n + 1))
    order = [start]
    remaining.discard(start)
    while remaining:
        last = order[-1]
        nxt = min(remaining, key=lambda j: D[last, j])
        order.append(nxt)
        remaining.remove(nxt)
    return order

def two_opt_route(route, D, max_passes=30):
    """Tek bir rota [0, c1, ..., ck, 0] uzerinde 2-opt yerel aramasi.
    Depo uc noktalari sabit tutulur; iyilesme kalmayana (ya da max_passes'a)
    kadar kesisen kenar ciftlerini ters cevirir. Rotalar kapasite ile sinirli
    oldugundan kisa olur, dolayisiyla O(k^2) tarama ucuzdur."""
    if len(route) <= 4:  # [0, c, 0] ya da daha kisa -> iyilestirilecek bir sey yok
        return route
    best = route[:]
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(1, len(best) - 2):
            a, b = best[i - 1], best[i]
            for k in range(i + 1, len(best) - 1):
                c, d = best[k], best[k + 1]
                # Mevcut kenarlar (a,b)+(c,d) yerine (a,c)+(b,d): [i..k] segmentini ters cevir
                delta = (D[a, c] + D[b, d]) - (D[a, b] + D[c, d])
                if delta < -1e-9:
                    best[i:k + 1] = best[i:k + 1][::-1]
                    improved = True
                    b = best[i]  # i konumundaki dugum degisti, guncelle
    return best

def clarke_wright_routes(D, dem_map, capacity):
    """Clarke-Wright tasarruf (savings) algoritmasi -- paralel surum.
    Her musteri kendi rotasiyla baslar; tasarrufu en yuksek uc-uca birlestirmeleri
    kapasiteyi asmadigi surece uygular. Her biri depodan cikip depoya donen,
    kapasite-uygun rotalar listesi dondurur ([0, ..., 0] bicimli)."""
    nodes = list(dem_map.keys())
    routes = {i: [i] for i in nodes}          # rota_id -> sirali musteri listesi (depo haric)
    route_of = {i: i for i in nodes}          # musteri -> rota_id
    load = {i: float(dem_map[i]) for i in nodes}

    savings = []
    for a_idx in range(len(nodes)):
        for b_idx in range(a_idx + 1, len(nodes)):
            i, j = nodes[a_idx], nodes[b_idx]
            s = D[0, i] + D[0, j] - D[i, j]
            if s > 0:
                savings.append((s, i, j))
    # Buyukten kucuge; esitlikte deterministik olsun diye (i, j) ile ikincil sirala
    savings.sort(key=lambda t: (t[0], -t[1], -t[2]), reverse=True)

    for s, i, j in savings:
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        Ri, Rj = routes[ri], routes[rj]
        # i, Ri'nin bir ucunda; j, Rj'nin bir ucunda olmali (ic dugumler birlesemez)
        if i not in (Ri[0], Ri[-1]) or j not in (Rj[0], Rj[-1]):
            continue
        if load[ri] + load[rj] > capacity + 1e-9:
            continue
        # i, Ri'nin sonunda; j, Rj'nin basinda olacak sekilde yonlendir -> kenar (i, j)
        if Ri[0] == i:
            Ri = Ri[::-1]
        if Rj[-1] == j:
            Rj = Rj[::-1]
        routes[ri] = Ri + Rj
        load[ri] += load[rj]
        for c in Rj:
            route_of[c] = ri
        del routes[rj]

    return [[0] + r + [0] for r in routes.values()]

def build_routes(irpdata, D, dem_map, n, max_capacity):
    """routing_method'a gore o donemin rotalarini uretir."""
    method = getattr(irpdata, "routing_method", "nn")
    if method == "cw2opt":
        routes = clarke_wright_routes(D, dem_map, max_capacity)
        return [two_opt_route(r, D) for r in routes]
    # varsayilan: eski Nearest-Neighbor + kapasiteye gore bolme
    order = nearest_neighbor_order(D, n, start=1)
    return split_routes(max_capacity, dem_map, order)

def choose_vehicle(fleet_df, load):
    """Yükü taşıyabilen araç tipleri arasından en ucuz (cost_per_km) olanı seçer.
    Hiçbiri yeterli kapasiteye sahip değilse (olmaması gerekir, çünkü rotalar
    zaten en büyük araç kapasitesine göre bölünüyor), en büyük kapasiteli aracı
    döndürür."""
    feasible = fleet_df[fleet_df["capacity"] >= load]
    if feasible.empty:
        return fleet_df.loc[fleet_df["capacity"].idxmax()]
    return feasible.loc[feasible["cost_per_km"].idxmin()]

def compute_routes_for_period(irpdata, visit_customers, period_demands):
    coords = [(irpdata.depot[0], irpdata.depot[1])] + list(zip(visit_customers["x"], visit_customers["y"]))
    D = distance_matrix(coords)
    n = len(visit_customers)
    if n == 0:
        return 0.0, 0.0, 0.0
    dem_map = {i: period_demands[visit_customers.iloc[i-1]["customer_id"]] for i in range(1, n+1)}

    has_fleet = not irpdata.fleet.empty
    has_emission_col = has_fleet and "emission_g_per_km" in irpdata.fleet.columns
    max_capacity = float(irpdata.fleet["capacity"].max()) if has_fleet else 9999.0

    transport_cost = 0.0
    co2_kg = 0.0
    dist_total = 0.0
    for tour in build_routes(irpdata, D, dem_map, n, max_capacity):
        dist = tour_length(tour, D)
        load = sum(dem_map.get(node, 0.0) for node in tour if node != 0)
        if has_fleet:
            vehicle = choose_vehicle(irpdata.fleet, load)
            cost_per_km = float(vehicle["cost_per_km"])
            base_emission = float(vehicle["emission_g_per_km"]) if has_emission_col else irpdata.emission_factor_g_per_km
            vehicle_capacity = float(vehicle["capacity"])
        else:
            cost_per_km = irpdata.cost_per_km_default
            base_emission = irpdata.emission_factor_g_per_km
            vehicle_capacity = max_capacity
        if irpdata.load_dependent_emission and vehicle_capacity > 0:
            # Bos araç emisyonun ~%70'ini, tam yuklu araç ~%130'unu tuketir
            # (ağır ticari araçlarda ampirik olarak sık bildirilen aralık).
            load_fraction = min(1.0, load / vehicle_capacity)
            emission = base_emission * (0.7 + 0.6 * load_fraction)
        else:
            emission = base_emission
        transport_cost += dist * cost_per_km
        co2_kg += dist * emission / 1000.0
        dist_total += dist
    return transport_cost, co2_kg, dist_total

def inventory_simulate(customers_df, periods, freq_vec, holding_cost_vec=None):
    demand_cols = [c for c in customers_df.columns if c.startswith("d")]
    demand = customers_df[demand_cols].to_numpy(float)
    delivered = np.zeros_like(demand)
    total_weighted_inventory = 0.0   # eski (tekdüze h) davranış icin
    weighted_cost_heterogeneous = 0.0  # yeni (heterojen h) davranış icin

    # freq_vec'i 1D array olarak garantiye alalım
    freq_vec = np.asarray(freq_vec).flatten()

    for i in range(customers_df.shape[0]):
        # freq_vec[i] değerini güvenli bir şekilde integer'a çevirelim
        freq_val = freq_vec[i]
        if isinstance(freq_val, np.ndarray):
            freq_val = freq_val.item()  # numpy array ise scalar'a çevir
        f = max(1, int(freq_val))

        cycle = max(1, periods // f)
        t = 0
        customer_weighted_inv = 0.0
        while t < periods:
            w = min(cycle, periods - t)  # bu partinin kapsadığı dönem sayısı
            q = demand[i, t:t + w].sum()
            delivered[i, t] = q
            # Zamanla ağırlıklandırılmış envanter: parti büyüklüğü/2 seviyesi,
            # bir sonraki teslimata kadar (w dönem) elde tutulur.
            batch_contrib = (q / 2.0) * w
            total_weighted_inventory += batch_contrib
            customer_weighted_inv += batch_contrib
            t += w
        if holding_cost_vec is not None:
            weighted_cost_heterogeneous += customer_weighted_inv * float(holding_cost_vec[i])

    avg_inventory = total_weighted_inventory / periods
    if holding_cost_vec is not None:
        # Bu durumda çağıran taraf (evaluate_solution) sonucu doğrudan maliyet
        # olarak kullanır; avg_inventory yine bilgi amaçlı döndürülür.
        return delivered, avg_inventory, weighted_cost_heterogeneous / periods
    return delivered, avg_inventory

def evaluate_solution(irpdata, freq_vec):
    if irpdata.holding_cost_vec is not None:
        delivered, _, inventory_cost = inventory_simulate(
            irpdata.customers, irpdata.periods, freq_vec, holding_cost_vec=irpdata.holding_cost_vec)
    else:
        delivered, avg_inv = inventory_simulate(irpdata.customers, irpdata.periods, freq_vec)
        inventory_cost = avg_inv * irpdata.holding_cost_per_unit_per_period
    transport_cost = 0.0
    co2_kg = 0.0
    transport_km = 0.0
    customers_df = irpdata.customers.copy()
    for t in range(irpdata.periods):
        deliver_mask = delivered[:, t] > 0
        visit_df = customers_df.loc[deliver_mask].reset_index(drop=True)
        sel_idx = np.where(deliver_mask)[0]
        period_demands = { customers_df.iloc[i]["customer_id"]: float(delivered[i, t]) for i in sel_idx }
        p_cost, p_co2, p_km = compute_routes_for_period(irpdata, visit_df, period_demands)
        transport_cost += p_cost
        co2_kg += p_co2
        transport_km += p_km
    return transport_cost, inventory_cost, co2_kg, transport_km