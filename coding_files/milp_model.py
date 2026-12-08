"""
milp_model.py
Formulates and solves the Capacitated Facility Location and Distribution Problem (CFLP)
as a Mixed-Integer Linear Program (MILP) using SciPy's HiGHS solver (scipy.optimize.milp).

Decision Variables:
  - x_{i,j} >= 0 : Continuous quantity of orders shipped from warehouse i to customer region j
  - y_i in {0,1} : Binary decision variable (1 if warehouse i is opened, 0 otherwise)

Objective:
  Minimize Z = sum_i (F_i * y_i) + sum_i sum_j (c_{i,j} * x_{i,j})

Subject to:
  1. Demand Satisfaction:  sum_i x_{i,j} == D_j                  for all customer regions j
  2. Capacity & Linking:   sum_j x_{i,j} - K_i * y_i <= 0        for all warehouses i
  3. Non-negativity:       x_{i,j} >= 0                          for all i, j
  4. Binary Integrality:   y_i in {0, 1}                         for all i
"""

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds


def solve_warehouse_milp(
    warehouses_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    cost_matrix: np.ndarray,
    capacity_multiplier: float = 1.0,
    fixed_cost_multiplier: float = 1.0,
    transport_cost_multiplier: float = 1.0,
    forced_open_indices: list[int] | None = None,
) -> dict:
    """
    Solve the Capacitated Facility Location & Distribution MILP.
    Returns status, total cost, fixed cost, transport cost, open warehouses, and shipping matrix.
    """
    m = len(warehouses_df)
    n = len(demand_df)
    num_x = m * n
    num_vars = num_x + m

    capacities = warehouses_df["capacity"].values.astype(float) * capacity_multiplier
    fixed_costs = warehouses_df["fixed_cost"].values.astype(float) * fixed_cost_multiplier
    demands = demand_df["demand_orders"].values.astype(float)
    unit_costs = cost_matrix.astype(float) * transport_cost_multiplier

    # Objective vector c: [c_00, c_01, ..., c_{m-1,n-1}, F_0, ..., F_{m-1}]
    c_obj = np.concatenate([unit_costs.flatten(), fixed_costs])

    # Integrality: 0 = continuous (x_ij), 1 = integer/binary (y_i)
    integrality = np.zeros(num_vars, dtype=int)
    integrality[num_x:] = 1

    # Variable bounds: x_ij in [0, inf), y_i in [0, 1]
    lb = np.zeros(num_vars, dtype=float)
    ub = np.full(num_vars, np.inf, dtype=float)
    ub[num_x:] = 1.0

    if forced_open_indices is not None:
        for idx in forced_open_indices:
            lb[num_x + idx] = 1.0
            ub[num_x + idx] = 1.0

    bounds = Bounds(lb=lb, ub=ub)

    # Constraint Group 1: Demand satisfaction (n equality constraints)
    # sum_i x_{i,j} == D_j
    A_demand = np.zeros((n, num_vars), dtype=float)
    for j in range(n):
        for i in range(m):
            A_demand[j, i * n + j] = 1.0
    demand_constraint = LinearConstraint(A_demand, lb=demands, ub=demands)

    # Constraint Group 2: Capacity & Binary Linking (m inequality constraints)
    # sum_j x_{i,j} - K_i * y_i <= 0
    A_cap = np.zeros((m, num_vars), dtype=float)
    for i in range(m):
        for j in range(n):
            A_cap[i, i * n + j] = 1.0
        A_cap[i, num_x + i] = -capacities[i]
    cap_constraint = LinearConstraint(A_cap, lb=-np.inf, ub=0.0)

    result = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=[demand_constraint, cap_constraint],
    )

    if not result.success:
        return {
            "success": False,
            "status": result.status,
            "message": result.message,
        }

    x_sol = np.round(result.x[:num_x].reshape((m, n)), 2)
    y_sol = np.round(result.x[num_x:]).astype(int)

    total_fixed_cost = float(np.sum(fixed_costs * y_sol))
    total_transport_cost = float(np.sum(unit_costs * x_sol))
    total_cost = total_fixed_cost + total_transport_cost

    shipping_df = pd.DataFrame(
        x_sol,
        index=warehouses_df["warehouse_id"],
        columns=demand_df["region_code"],
    )

    summary_rows = []
    for i in range(m):
        shipped = float(np.sum(x_sol[i, :]))
        cap = float(capacities[i])
        util = (shipped / cap * 100.0) if (y_sol[i] == 1 and cap > 0) else 0.0
        summary_rows.append({
            "warehouse_id": warehouses_df.loc[i, "warehouse_id"],
            "name": warehouses_df.loc[i, "name"],
            "is_open": int(y_sol[i]),
            "capacity": cap,
            "orders_shipped": shipped,
            "utilization_pct": round(util, 2),
            "fixed_cost": float(fixed_costs[i] * y_sol[i]),
            "transport_cost": float(np.sum(unit_costs[i, :] * x_sol[i, :])),
        })

    warehouse_summary_df = pd.DataFrame(summary_rows)

    return {
        "success": True,
        "status": result.status,
        "message": result.message,
        "total_cost": round(total_cost, 2),
        "total_fixed_cost": round(total_fixed_cost, 2),
        "total_transport_cost": round(total_transport_cost, 2),
        "open_warehouses": warehouse_summary_df[warehouse_summary_df["is_open"] == 1]["warehouse_id"].tolist(),
        "num_open": int(np.sum(y_sol)),
        "warehouse_summary": warehouse_summary_df,
        "shipping_plan": shipping_df,
        "x_matrix": x_sol,
        "y_vector": y_sol,
    }
