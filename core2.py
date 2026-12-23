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
    remaining = set(range(1, n+1))
    order = [1]
    remaining.remove(1)
    while remaining:
        last = order[-1]
        nxt = min(remaining, key=lambda j: D[last, j])
        order.append(nxt)
        remaining.remove(nxt)
    dem_map = {i: period_demands[visit_customers.iloc[i-1]["customer_id"]] for i in range(1, n+1)}

    has_fleet = not irpdata.fleet.empty
    has_emission_col = has_fleet and "emission_g_per_km" in irpdata.fleet.columns
    max_capacity = float(irpdata.fleet["capacity"].max()) if has_fleet else 9999.0

    transport_cost = 0.0
    co2_kg = 0.0
    dist_total = 0.0
    for tour in split_routes(max_capacity, dem_map, order):
        dist = tour_length(tour, D)
        load = sum(dem_map.get(node, 0.0) for node in tour if node != 0)
        if has_fleet:
            vehicle = choose_vehicle(irpdata.fleet, load)
            cost_per_km = float(vehicle["cost_per_km"])
            emission = float(vehicle["emission_g_per_km"]) if has_emission_col else irpdata.emission_factor_g_per_km
        else:
            cost_per_km = irpdata.cost_per_km_default
            emission = irpdata.emission_factor_g_per_km
        transport_cost += dist * cost_per_km
        co2_kg += dist * emission / 1000.0
        dist_total += dist
    return transport_cost, co2_kg, dist_total

def inventory_simulate(customers_df, periods, freq_vec):
    demand_cols = [c for c in customers_df.columns if c.startswith("d")]
    demand = customers_df[demand_cols].to_numpy(float)
    delivered = np.zeros_like(demand)
    total_weighted_inventory = 0.0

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
        while t < periods:
            w = min(cycle, periods - t)  # bu partinin kapsadığı dönem sayısı
            q = demand[i, t:t + w].sum()
            delivered[i, t] = q
            # Zamanla ağırlıklandırılmış envanter: parti büyüklüğü/2 seviyesi,
            # bir sonraki teslimata kadar (w dönem) elde tutulur.
            total_weighted_inventory += (q / 2.0) * w
            t += w

    avg_inventory = total_weighted_inventory / periods
    return delivered, avg_inventory

def evaluate_solution(irpdata, freq_vec):
    delivered, avg_inv = inventory_simulate(irpdata.customers, irpdata.periods, freq_vec)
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
    inventory_cost = avg_inv * irpdata.holding_cost_per_unit_per_period
    return transport_cost, inventory_cost, co2_kg, transport_km