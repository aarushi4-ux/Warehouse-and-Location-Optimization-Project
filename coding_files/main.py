"""
main.py
End-to-end execution entry point for the Warehouse Location and Distribution Optimization Project.
Runs data preparation, solves the MILP model, evaluates non-optimal baselines, runs what-if
sensitivity analyses, exports all tables, and generates presentation charts.
"""

import os
import json
import pandas as pd
from data_preparation import build_optimization_inputs
from milp_model import solve_warehouse_milp
from baselines_and_sensitivity import (
    evaluate_all_open_nearest_heuristic,
    evaluate_min_hub_greedy_heuristic,
    run_sensitivity_analysis,
)
from visualizations import generate_all_charts


def main():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 72)
    print("WAREHOUSE LOCATION & DISTRIBUTION OPTIMIZATION (MILP - OLIST DATASET)")
    print("=" * 72)

    # Step 1: Data Preparation
    data = build_optimization_inputs(zip_path="olist.zip", output_dir=output_dir)
    warehouses_df = data["warehouses"]
    demand_df = data["demand"]
    cost_matrix = data["cost_matrix"]

    print(f"\n[1] Data Prepared: {len(warehouses_df)} Candidate Warehouses, {len(demand_df)} Customer Regions")
    print(f"    Total Delivered Orders in Dataset: {data['total_delivered_orders']:,}")
    print(f"    Orders Covered in Top 12 States:   {data['covered_orders']:,} ({data['covered_orders']/data['total_delivered_orders']*100:.2f}%)")

    # Step 2: Solve Optimal MILP Model
    optimal_res = solve_warehouse_milp(warehouses_df, demand_df, cost_matrix)
    if not optimal_res["success"]:
        raise RuntimeError(f"Optimization failed: {optimal_res['message']}")

    print("\n[2] Optimal MILP Solution Found:")
    print(f"    Open Warehouses ({optimal_res['num_open']}/5): {', '.join(optimal_res['open_warehouses'])}")
    print(f"    Total Fixed Facility Cost:   ${optimal_res['total_fixed_cost']:,.2f}")
    print(f"    Total Transportation Cost:   ${optimal_res['total_transport_cost']:,.2f}")
    print(f"    Optimal Total Network Cost:  ${optimal_res['total_cost']:,.2f}")

    optimal_res["warehouse_summary"].to_csv(os.path.join(output_dir, "optimal_warehouse_summary.csv"), index=False)
    optimal_res["shipping_plan"].to_csv(os.path.join(output_dir, "optimal_shipping_plan.csv"))

    # Step 3: Compare with Non-Optimal / Alternative Baselines
    base_a = evaluate_all_open_nearest_heuristic(warehouses_df, demand_df, cost_matrix)
    base_b = evaluate_min_hub_greedy_heuristic(warehouses_df, demand_df, cost_matrix)

    comparison_rows = [
        {
            "strategy": "Optimal MILP Solution",
            "num_open": optimal_res["num_open"],
            "open_warehouses": ", ".join(optimal_res["open_warehouses"]),
            "total_fixed_cost": optimal_res["total_fixed_cost"],
            "total_transport_cost": optimal_res["total_transport_cost"],
            "total_cost": optimal_res["total_cost"],
            "savings_vs_baseline_usd": 0.0,
            "savings_pct": 0.0,
        },
        {
            "strategy": base_a["strategy"],
            "num_open": base_a["num_open"],
            "open_warehouses": ", ".join(base_a["open_warehouses"]),
            "total_fixed_cost": base_a["total_fixed_cost"],
            "total_transport_cost": base_a["total_transport_cost"],
            "total_cost": base_a["total_cost"],
            "savings_vs_baseline_usd": round(base_a["total_cost"] - optimal_res["total_cost"], 2),
            "savings_pct": round((base_a["total_cost"] - optimal_res["total_cost"]) / base_a["total_cost"] * 100.0, 2),
        },
        {
            "strategy": base_b["strategy"],
            "num_open": base_b["num_open"],
            "open_warehouses": ", ".join(base_b["open_warehouses"]),
            "total_fixed_cost": base_b["total_fixed_cost"],
            "total_transport_cost": base_b["total_transport_cost"],
            "total_cost": base_b["total_cost"],
            "savings_vs_baseline_usd": round(base_b["total_cost"] - optimal_res["total_cost"], 2),
            "savings_pct": round((base_b["total_cost"] - optimal_res["total_cost"]) / base_b["total_cost"] * 100.0, 2),
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(os.path.join(output_dir, "baseline_comparison.csv"), index=False)

    print("\n[3] Comparison with Non-Optimal Baselines:")
    print(comparison_df[["strategy", "num_open", "total_cost", "savings_vs_baseline_usd", "savings_pct"]].to_string(index=False))

    # Step 4: What-If / Sensitivity Analysis
    sensitivity_df = run_sensitivity_analysis(warehouses_df, demand_df, cost_matrix)
    sensitivity_df.to_csv(os.path.join(output_dir, "sensitivity_analysis.csv"), index=False)

    print("\n[4] What-If / Sensitivity Analysis:")
    print(sensitivity_df.to_string(index=False))

    # Step 5: Generate Visualizations
    charts = generate_all_charts(
        warehouses_df=warehouses_df,
        demand_df=demand_df,
        optimal_res=optimal_res,
        comparison_df=comparison_df,
        sensitivity_df=sensitivity_df,
        output_dir=output_dir,
    )
    print(f"\n[5] Generated {len(charts)} high-resolution charts in '{output_dir}/'.")

    # Save structured JSON summary for reporting
    summary_payload = {
        "total_delivered_orders": data["total_delivered_orders"],
        "covered_orders": data["covered_orders"],
        "optimal_total_cost": optimal_res["total_cost"],
        "optimal_fixed_cost": optimal_res["total_fixed_cost"],
        "optimal_transport_cost": optimal_res["total_transport_cost"],
        "open_warehouses": optimal_res["open_warehouses"],
        "warehouse_summary": optimal_res["warehouse_summary"].to_dict(orient="records"),
        "shipping_plan": optimal_res["shipping_plan"].to_dict(),
        "baseline_comparison": comparison_rows,
        "sensitivity_analysis": sensitivity_df.to_dict(orient="records"),
    }
    with open(os.path.join(output_dir, "results_summary.json"), "w") as f:
        json.dump(summary_payload, f, indent=2)


if __name__ == "__main__":
    main()
