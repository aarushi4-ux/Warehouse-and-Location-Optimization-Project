"""
data_preparation.py
Extracts and aggregates real customer demand and geolocation coordinates from the Olist dataset,
and constructs the candidate warehouse hubs, capacities, fixed opening costs, and transportation
cost matrix for the Capacitated Facility Location & Distribution Problem (CFLP).
"""

import os
import zipfile
import numpy as np
import pandas as pd


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in kilometers between arrays of lat/lon coordinates."""
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def load_olist_data(zip_path: str = "olist.zip", extract_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load customers, geolocation, and orders CSVs from olist.zip or an extracted directory."""
    csv_dir = os.path.join(extract_dir, "olist")
    if not os.path.exists(os.path.join(csv_dir, "olist_orders_dataset.csv")):
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
        elif os.path.exists("olist/olist_orders_dataset.csv"):
            csv_dir = "olist"
        else:
            raise FileNotFoundError(
                f"Could not find '{zip_path}' or extracted 'olist/' directory."
            )

    customers = pd.read_csv(os.path.join(csv_dir, "olist_customers_dataset.csv"))
    geo = pd.read_csv(os.path.join(csv_dir, "olist_geolocation_dataset.csv"))
    orders = pd.read_csv(os.path.join(csv_dir, "olist_orders_dataset.csv"))
    return customers, geo, orders


def build_optimization_inputs(
    zip_path: str = "olist.zip",
    top_n_states: int = 12,
    cost_per_km_per_order: float = 0.015,
    base_handling_cost: float = 4.50,
    output_dir: str = "outputs",
) -> dict:
    """
    Aggregate delivered order demand across the top N Brazilian states (covering >93% of Olist volume),
    define 5 strategic candidate regional distribution centers, and compute distances & shipping costs.
    """
    os.makedirs(output_dir, exist_ok=True)
    customers, geo, orders = load_olist_data(zip_path=zip_path)

    # Filter to completed deliveries only
    delivered = orders[orders["order_status"] == "delivered"].merge(
        customers, on="customer_id", how="inner"
    )

    # Deduplicate geolocation by zip code prefix using mean coordinates
    geo_zip = geo.groupby("geolocation_zip_code_prefix", as_index=False)[
        ["geolocation_lat", "geolocation_lng"]
    ].mean()

    delivered_geo = delivered.merge(
        geo_zip,
        left_on="customer_zip_code_prefix",
        right_on="geolocation_zip_code_prefix",
        how="inner",
    )

    # Aggregate regional customer demand zones (top N states by order volume)
    demand_df = (
        delivered_geo.groupby("customer_state", as_index=False)
        .agg(
            demand_orders=("order_id", "count"),
            lat=("geolocation_lat", "mean"),
            lng=("geolocation_lng", "mean"),
        )
        .sort_values("demand_orders", ascending=False)
        .head(top_n_states)
        .reset_index(drop=True)
    )
    demand_df.rename(columns={"customer_state": "region_code"}, inplace=True)

    # Define 5 candidate regional fulfillment warehouses (coordinates derived from major city hubs in Olist)
    hub_specs = [
        {"warehouse_id": "WH_SP", "name": "Sao Paulo Hub (SP)", "state": "SP", "capacity": 48000, "fixed_cost": 165000.0},
        {"warehouse_id": "WH_RJ", "name": "Rio de Janeiro Hub (RJ)", "state": "RJ", "capacity": 28000, "fixed_cost": 125000.0},
        {"warehouse_id": "WH_MG", "name": "Belo Horizonte Hub (MG)", "state": "MG", "capacity": 26000, "fixed_cost": 110000.0},
        {"warehouse_id": "WH_PR", "name": "Curitiba South Hub (PR)", "state": "PR", "capacity": 24000, "fixed_cost": 100000.0},
        {"warehouse_id": "WH_BA", "name": "Salvador Northeast Hub (BA)", "state": "BA", "capacity": 18000, "fixed_cost": 90000.0},
    ]
    warehouses_df = pd.DataFrame(hub_specs)

    # Compute exact hub coordinates from Olist geolocation data for each hub state
    state_coords = (
        geo.groupby("geolocation_state", as_index=False)[["geolocation_lat", "geolocation_lng"]]
        .mean()
        .rename(columns={"geolocation_state": "state", "geolocation_lat": "lat", "geolocation_lng": "lng"})
    )
    warehouses_df = warehouses_df.merge(state_coords, on="state", how="left")

    # Compute distance matrix D (m warehouses x n customer regions) in km
    m = len(warehouses_df)
    n = len(demand_df)
    dist_matrix = np.zeros((m, n), dtype=float)
    for i in range(m):
        dist_matrix[i, :] = haversine_km(
            warehouses_df.loc[i, "lat"],
            warehouses_df.loc[i, "lng"],
            demand_df["lat"].values,
            demand_df["lng"].values,
        )

    # Unit transportation + handling cost matrix c_ij ($ per order shipped from warehouse i to region j)
    cost_matrix = np.round(base_handling_cost + cost_per_km_per_order * dist_matrix, 4)

    dist_df = pd.DataFrame(dist_matrix, index=warehouses_df["warehouse_id"], columns=demand_df["region_code"])
    cost_df = pd.DataFrame(cost_matrix, index=warehouses_df["warehouse_id"], columns=demand_df["region_code"])

    # Export clean processed CSV inputs
    warehouses_df.to_csv(os.path.join(output_dir, "warehouses.csv"), index=False)
    demand_df.to_csv(os.path.join(output_dir, "customer_demand.csv"), index=False)
    dist_df.to_csv(os.path.join(output_dir, "distance_matrix_km.csv"))
    cost_df.to_csv(os.path.join(output_dir, "unit_shipping_cost_matrix.csv"))

    return {
        "warehouses": warehouses_df,
        "demand": demand_df,
        "dist_matrix": dist_matrix,
        "cost_matrix": cost_matrix,
        "total_delivered_orders": int(len(delivered_geo)),
        "covered_orders": int(demand_df["demand_orders"].sum()),
    }


if __name__ == "__main__":
    data = build_optimization_inputs()
    print(f"Prepared CFLP inputs: {len(data['warehouses'])} warehouses, {len(data['demand'])} customer regions.")
    print(f"Covered demand: {data['covered_orders']:,} / {data['total_delivered_orders']:,} delivered orders.")
