# Warehouse Location and Distribution Optimization (MILP)

## Overview
This project formulates and solves the **Capacitated Facility Location and Distribution Problem (CFLP)** using real Brazilian e-commerce order and geolocation data from the **Olist** dataset (`olist.zip`). It extends the standard transportation problem by introducing binary facility opening decision variables ($y_i \in \{0,1\}$), turning the model into a Mixed-Integer Linear Program (MILP) solved via SciPy's HiGHS branch-and-bound solver.

## Project Structure
```text
warehouse_optimization_project/
├── requirements.txt                  # Python dependencies
├── README.md                         # Setup and execution guide
├── coding_files/
│   ├── data_preparation.py           # Cleans Olist CSVs, computes Haversine distances & unit costs
│   ├── milp_model.py                 # Formulates & solves the MILP (decision vars, objective, constraints)
│   ├── baselines_and_sensitivity.py  # Evaluates non-optimal heuristics & runs 6 what-if scenarios
│   ├── visualizations.py             # Generates geographic flow maps & cost comparison charts
│   └── main.py                       # End-to-end execution script exporting all deliverables
└── outputs/                          # Generated CSV tables, JSON summary, and PNG charts
```

## How to Run
1. Place `olist.zip` in the project root directory (`warehouse_optimization_project/`).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the complete pipeline:
   ```bash
   python src/main.py
   ```
