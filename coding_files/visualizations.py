"""
visualizations.py
Generates publication-grade charts for the project presentation and technical report:
  1. network_allocation_map.png: Geographic map of candidate warehouses, open vs. closed hubs, and optimal customer flows.
  2. cost_comparison_baselines.png: Cost breakdown (Fixed vs. Transport) comparing Optimal MILP against Non-Optimal Baselines.
  3. sensitivity_analysis_chart.png: Total cost and network structure across What-If scenarios.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_all_charts(
    warehouses_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    optimal_res: dict,
    comparison_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    output_dir: str = "outputs",
) -> list[str]:
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []

    # Chart 1: Geographic Network Flow Map
    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    x_mat = optimal_res["x_matrix"]
    y_vec = optimal_res["y_vector"]

    # Plot shipping flow lines scaled by volume
    max_flow = np.max(x_mat) if np.max(x_mat) > 0 else 1.0
    for i, wh in warehouses_df.iterrows():
        if y_vec[i] == 1:
            for j, reg in demand_df.iterrows():
                flow = x_mat[i, j]
                if flow > 0:
                    lw = 0.8 + 4.5 * (flow / max_flow)
                    ax.plot(
                        [wh["lng"], reg["lng"]],
                        [wh["lat"], reg["lat"]],
                        color="#2b5c8f",
                        alpha=0.45,
                        linewidth=lw,
                        zorder=1,
                    )

    # Plot customer demand nodes
    sizes = 80 + 700 * (demand_df["demand_orders"] / demand_df["demand_orders"].max())
    ax.scatter(
        demand_df["lng"],
        demand_df["lat"],
        s=sizes,
        color="#4a90e2",
        edgecolors="#1b3b5c",
        linewidth=1.2,
        alpha=0.85,
        label="Customer Demand Region (sized by orders)",
        zorder=2,
    )
    for _, reg in demand_df.iterrows():
        ax.annotate(
            f"{reg['region_code']} ({int(reg['demand_orders']):,})",
            (reg["lng"], reg["lat"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
            fontweight="bold",
            color="#1b3b5c",
        )

    # Plot open vs closed candidate warehouses
    open_wh = warehouses_df[y_vec == 1]
    closed_wh = warehouses_df[y_vec == 0]

    if len(open_wh) > 0:
        ax.scatter(
            open_wh["lng"],
            open_wh["lat"],
            marker="^",
            s=260,
            color="#d9534f",
            edgecolors="black",
            linewidth=1.3,
            label="Open Warehouse (y_i = 1)",
            zorder=4,
        )
        for _, wh in open_wh.iterrows():
            ax.annotate(
                wh["warehouse_id"],
                (wh["lng"], wh["lat"]),
                textcoords="offset points",
                xytext=(-14, -15),
                fontsize=9,
                fontweight="bold",
                color="#9e1c18",
            )

    if len(closed_wh) > 0:
        ax.scatter(
            closed_wh["lng"],
            closed_wh["lat"],
            marker="X",
            s=180,
            color="#7f8c8d",
            edgecolors="black",
            linewidth=1.1,
            label="Closed Candidate Warehouse (y_i = 0)",
            zorder=3,
        )
        for _, wh in closed_wh.iterrows():
            ax.annotate(
                f"{wh['warehouse_id']} (Closed)",
                (wh["lng"], wh["lat"]),
                textcoords="offset points",
                xytext=(-14, -15),
                fontsize=8.5,
                color="#555555",
            )

    ax.set_title("Optimal Warehouse Location & Distribution Network (Olist Dataset)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude", fontsize=10)
    ax.set_ylabel("Latitude", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    p1 = os.path.join(output_dir, "network_allocation_map.png")
    plt.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # Chart 2: Optimal MILP vs Non-Optimal Baselines
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    labels = [s.replace(": ", ":\n") for s in comparison_df["strategy"]]
    fixed_vals = comparison_df["total_fixed_cost"].values / 1000.0
    trans_vals = comparison_df["total_transport_cost"].values / 1000.0
    x_pos = np.arange(len(labels))

    b1 = ax.bar(x_pos, fixed_vals, width=0.5, label="Fixed Facility Cost ($k)", color="#2c3e50")
    b2 = ax.bar(x_pos, trans_vals, width=0.5, bottom=fixed_vals, label="Transportation & Handling Cost ($k)", color="#18bc9c")

    for idx in range(len(x_pos)):
        tot = fixed_vals[idx] + trans_vals[idx]
        ax.text(
            x_pos[idx],
            tot + 12,
            f"${tot:,.1f}k\n({int(comparison_df.loc[idx, 'num_open'])} hubs)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Total Network Cost ($ Thousands)", fontsize=10.5)
    ax.set_title("Optimal MILP vs. Non-Optimal Heuristic Baselines", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, max(fixed_vals + trans_vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9.5)
    plt.tight_layout()
    p2 = os.path.join(output_dir, "cost_comparison_baselines.png")
    plt.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    # Chart 3: What-If / Sensitivity Analysis
    valid_sens = sensitivity_df.dropna(subset=["total_cost"]).copy()
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    y_pos = np.arange(len(valid_sens))
    f_vals = valid_sens["fixed_cost"].values / 1000.0
    t_vals = valid_sens["transport_cost"].values / 1000.0

    ax.barh(y_pos, f_vals, height=0.55, label="Fixed Facility Cost ($k)", color="#34495e")
    ax.barh(y_pos, t_vals, height=0.55, left=f_vals, label="Transportation Cost ($k)", color="#e67e22")

    for idx in range(len(y_pos)):
        tot = f_vals[idx] + t_vals[idx]
        hubs = valid_sens.iloc[idx]["open_warehouses"]
        ax.text(
            tot + 10,
            y_pos[idx],
            f"${tot:,.1f}k [{hubs}]",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(valid_sens["scenario"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Total Network Cost ($ Thousands)", fontsize=10.5)
    ax.set_title("What-If Sensitivity Analysis: Cost & Warehouse Opening Decisions", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlim(0, max(f_vals + t_vals) * 1.32)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9.5)
    plt.tight_layout()
    p3 = os.path.join(output_dir, "sensitivity_analysis_chart.png")
    plt.savefig(p3)
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths
