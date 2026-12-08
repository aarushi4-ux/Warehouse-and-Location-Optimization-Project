"""
baselines_and_sensitivity.py
Implements:
  1. Non-optimal heuristic / baseline comparisons (Requirement #12):
     - Baseline A: All-Open Proximity Assignment (open all 5 warehouses; assign each state to nearest warehouse if capacity allows, else overflow).
     - Baseline B: Single Central Mega-Hub / Greedy High-Capacity Heuristic (open minimum warehouses by largest capacity without joint cost optimization).
  2. What-If / Sensitivity Analysis (Requirement #10):
     - Scenario 1: Fuel / Transportation Cost Surge (+20%, +40%, +60%)
     - Scenario 2: Warehouse Capacity Contraction (-15%, -25%)
     - Scenario 3: Demand Surge (+15%, +30% peak season)
"""

import numpy as np
import pandas as pd
from milp_model import solve_warehouse_milp


def evaluate_all_open_nearest_heuristic(
    warehouses_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    cost_matrix: np.ndarray,
) -> dict:
    """
    Non-optimal Baseline A: Open all 5 warehouses and greedily assign each region's demand
    (sorted largest-first) to the cheapest available warehouse with remaining capacity.
    """
    m = len(warehouses_df)
    n = len(demand_df)
    rem_cap = warehouses_df["capacity"].values.astype(float).copy()
    fixed_costs = warehouses_df["fixed_cost"].values.astype(float)
    x_heur = np.zeros((m, n), dtype=float)

    # Sort customer regions descending by demand
    region_order = np.argsort(-demand_df["demand_orders"].values)
    for j in region_order:
        rem_demand = float(demand_df.loc[j, "demand_orders"])
        # Sort warehouses ascending by unit cost to region j
        wh_order = np.argsort(cost_matrix[:, j])
        for i in wh_order:
            if rem_demand <= 1e-6:
                break
            alloc = min(rem_demand, rem_cap[i])
            x_heur[i, j] = alloc
            rem_cap[i] -= alloc
            rem_demand -= alloc

    y_heur = np.ones(m, dtype=int)  # All warehouses kept open
    fixed_total = float(np.sum(fixed_costs * y_heur))
    trans_total = float(np.sum(cost_matrix * x_heur))
    total_cost = fixed_total + trans_total

    return {
        "strategy": "Baseline A: All-Open Greedy Nearest Assignment",
        "num_open": int(np.sum(y_heur)),
        "open_warehouses": warehouses_df["warehouse_id"].tolist(),
        "total_fixed_cost": round(fixed_total, 2),
        "total_transport_cost": round(trans_total, 2),
        "total_cost": round(total_cost, 2),
        "shipping_plan": pd.DataFrame(
            x_heur, index=warehouses_df["warehouse_id"], columns=demand_df["region_code"]
        ),
    }


def evaluate_min_hub_greedy_heuristic(
    warehouses_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    cost_matrix: np.ndarray,
) -> dict:
    """
    Non-optimal Baseline B: Open only the 3 largest-capacity warehouses (SP, RJ, MG)
    without considering geographic dispersion (ignoring South PR and Northeast BA).
    """
    forced_indices = [0, 1, 2]  # SP, RJ, MG only
    m = len(warehouses_df)
    n = len(demand_df)
    rem_cap = np.zeros(m, dtype=float)
    for idx in forced_indices:
        rem_cap[idx] = float(warehouses_df.loc[idx, "capacity"])

    x_heur = np.zeros((m, n), dtype=float)
    region_order = np.argsort(-demand_df["demand_orders"].values)
    for j in region_order:
        rem_demand = float(demand_df.loc[j, "demand_orders"])
        wh_order = sorted(forced_indices, key=lambda i: cost_matrix[i, j])
        for i in wh_order:
            if rem_demand <= 1e-6:
                break
            alloc = min(rem_demand, rem_cap[i])
            x_heur[i, j] = alloc
            rem_cap[i] -= alloc
            rem_demand -= alloc

    y_heur = np.array([1 if i in forced_indices else 0 for i in range(m)], dtype=int)
    fixed_total = float(np.sum(warehouses_df["fixed_cost"].values * y_heur))
    trans_total = float(np.sum(cost_matrix * x_heur))
    total_cost = fixed_total + trans_total

    return {
        "strategy": "Baseline B: Southeast-Only 3-Hub Heuristic (SP, RJ, MG)",
        "num_open": int(np.sum(y_heur)),
        "open_warehouses": [warehouses_df.loc[i, "warehouse_id"] for i in forced_indices],
        "total_fixed_cost": round(fixed_total, 2),
        "total_transport_cost": round(trans_total, 2),
        "total_cost": round(total_cost, 2),
        "shipping_plan": pd.DataFrame(
            x_heur, index=warehouses_df["warehouse_id"], columns=demand_df["region_code"]
        ),
    }


def run_sensitivity_analysis(
    warehouses_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    cost_matrix: np.ndarray,
) -> pd.DataFrame:
    """
    Run systematic What-If / Sensitivity scenarios across transport cost spikes,
    fixed facility cost changes, capacity tightening, and peak demand surges.
    """
    scenarios = [
        {"scenario": "Base Case (Optimal MILP)", "trans_mult": 1.00, "fixed_mult": 1.00, "cap_mult": 1.00, "demand_mult": 1.00},
        {"scenario": "What-If 1A: Transport Cost +25% (Fuel Surge)", "trans_mult": 1.25, "fixed_mult": 1.00, "cap_mult": 1.00, "demand_mult": 1.00},
        {"scenario": "What-If 1B: Transport Cost +50% (Severe Freight Spike)", "trans_mult": 1.50, "fixed_mult": 1.00, "cap_mult": 1.00, "demand_mult": 1.00},
        {"scenario": "What-If 2: Fixed Lease Cost +30%", "trans_mult": 1.00, "fixed_mult": 1.30, "cap_mult": 1.00, "demand_mult": 1.00},
        {"scenario": "What-If 3: Warehouse Capacity -20%", "trans_mult": 1.00, "fixed_mult": 1.00, "cap_mult": 0.80, "demand_mult": 1.00},
        {"scenario": "What-If 4: Peak Season Demand +20%", "trans_mult": 1.00, "fixed_mult": 1.00, "cap_mult": 1.00, "demand_mult": 1.20},
    ]

    records = []
    base_cost = None
    for sc in scenarios:
        mod_demand = demand_df.copy()
        mod_demand["demand_orders"] = np.round(mod_demand["demand_orders"] * sc["demand_mult"])
        res = solve_warehouse_milp(
            warehouses_df=warehouses_df,
            demand_df=mod_demand,
            cost_matrix=cost_matrix,
            capacity_multiplier=sc["cap_mult"],
            fixed_cost_multiplier=sc["fixed_mult"],
            transport_cost_multiplier=sc["trans_mult"],
        )
        if res["success"]:
            if base_cost is None:
                base_cost = res["total_cost"]
            pct_change = ((res["total_cost"] - base_cost) / base_cost) * 100.0
            records.append({
                "scenario": sc["scenario"],
                "open_warehouses": ", ".join(res["open_warehouses"]),
                "num_open": res["num_open"],
                "fixed_cost": res["total_fixed_cost"],
                "transport_cost": res["total_transport_cost"],
                "total_cost": res["total_cost"],
                "cost_change_vs_base_pct": round(pct_change, 2),
            })
        else:
            records.append({
                "scenario": sc["scenario"],
                "open_warehouses": "INFEASIBLE",
                "num_open": 0,
                "fixed_cost": np.nan,
                "transport_cost": np.nan,
                "total_cost": np.nan,
                "cost_change_vs_base_pct": np.nan,
            })

    return pd.DataFrame(records)
