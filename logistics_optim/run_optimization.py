"""
Copper Concentrate Logistics Optimization

Linear programming model for routing copper concentrate from mines
to ports to smelters, minimizing total transport + processing cost
subject to capacity constraints.

This is what Enterprise Products, Kinder Morgan, and mining company
logistics teams actually solve daily.

Usage:
    cd energy/logistics_optim
    python run_optimization.py
"""
import sys, os, time
from datetime import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(BASE, "data", "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# ── Network Definition ──────────────────────────────────────────────────────
# Mines (supply nodes) — annual concentrate capacity in kt Cu-equivalent
MINES = {
    "Escondida (Chile)": {"capacity_kt": 1200, "region": "South America"},
    "Grasberg (Indonesia)": {"capacity_kt": 800, "region": "Asia-Pacific"},
    "Cerro Verde (Peru)": {"capacity_kt": 500, "region": "South America"},
    "Kamoa-Kakula (DRC)": {"capacity_kt": 400, "region": "Africa"},
    "Oyu Tolgoi (Mongolia)": {"capacity_kt": 200, "region": "Asia-Pacific"},
    "Morenci (USA)": {"capacity_kt": 220, "region": "North America"},
}

# Ports (transshipment nodes) — throughput capacity in kt/year
PORTS = {
    "Antofagasta (Chile)": {"capacity_kt": 2000, "region": "South America"},
    "Callao (Peru)": {"capacity_kt": 800, "region": "South America"},
    "Port Hedland (Australia)": {"capacity_kt": 500, "region": "Asia-Pacific"},
    "Durban (South Africa)": {"capacity_kt": 600, "region": "Africa"},
    "New Orleans (USA)": {"capacity_kt": 400, "region": "North America"},
}

# Smelters (demand nodes) — annual refined capacity in kt
SMELTERS = {
    "Tongling (China)": {"capacity_kt": 1500, "demand_kt": 1400},
    "Saganoseki (Japan)": {"capacity_kt": 450, "demand_kt": 420},
    "Gresik (Indonesia)": {"capacity_kt": 300, "demand_kt": 280},
    "Hamburg (Germany)": {"capacity_kt": 400, "demand_kt": 380},
    "Chuquicamata (Chile)": {"capacity_kt": 350, "demand_kt": 330},
}

# Transport costs ($/tonne concentrate, approximate)
# Mine -> Port
MINE_TO_PORT_COST = {
    ("Escondida (Chile)", "Antofagasta (Chile)"): 15,
    ("Cerro Verde (Peru)", "Callao (Peru)"): 25,
    ("Cerro Verde (Peru)", "Antofagasta (Chile)"): 45,
    ("Grasberg (Indonesia)", "Port Hedland (Australia)"): 35,
    ("Kamoa-Kakula (DRC)", "Durban (South Africa)"): 60,
    ("Oyu Tolgoi (Mongolia)", "Port Hedland (Australia)"): 80,
    ("Morenci (USA)", "New Orleans (USA)"): 40,
    ("Morenci (USA)", "Antofagasta (Chile)"): 90,
}

# Port -> Smelter (ocean freight + handling)
PORT_TO_SMELTER_COST = {
    ("Antofagasta (Chile)", "Tongling (China)"): 45,
    ("Antofagasta (Chile)", "Saganoseki (Japan)"): 40,
    ("Antofagasta (Chile)", "Hamburg (Germany)"): 35,
    ("Antofagasta (Chile)", "Chuquicamata (Chile)"): 10,
    ("Callao (Peru)", "Tongling (China)"): 50,
    ("Callao (Peru)", "Hamburg (Germany)"): 38,
    ("Callao (Peru)", "Saganoseki (Japan)"): 42,
    ("Port Hedland (Australia)", "Tongling (China)"): 20,
    ("Port Hedland (Australia)", "Saganoseki (Japan)"): 18,
    ("Port Hedland (Australia)", "Gresik (Indonesia)"): 15,
    ("Durban (South Africa)", "Tongling (China)"): 55,
    ("Durban (South Africa)", "Hamburg (Germany)"): 30,
    ("Durban (South Africa)", "Gresik (Indonesia)"): 40,
    ("New Orleans (USA)", "Hamburg (Germany)"): 32,
    ("New Orleans (USA)", "Tongling (China)"): 65,
}


@dataclass
class OptimizationResult:
    status: str
    total_cost: float
    flows_mine_port: pd.DataFrame
    flows_port_smelter: pd.DataFrame
    mine_utilization: pd.DataFrame
    port_throughput: pd.DataFrame
    smelter_fill: pd.DataFrame
    shadow_prices: dict


def solve_logistics(
    demand_scale: float = 1.0,
) -> OptimizationResult:
    """Solve the min-cost flow problem using linear programming.

    Variables: x[i,j] = flow from node i to node j (kt/year)
    Objective: minimize sum(cost[i,j] * x[i,j])
    Constraints:
      - Mine supply: sum(x[mine, port]) <= mine_capacity
      - Port balance: sum(x[mine, port]) = sum(x[port, smelter]) (flow conservation)
      - Port capacity: sum(x[mine, port]) <= port_capacity
      - Smelter demand: sum(x[port, smelter]) >= smelter_demand (meet demand)
      - Non-negativity: x[i,j] >= 0
    """
    mines = list(MINES.keys())
    ports = list(PORTS.keys())
    smelters = list(SMELTERS.keys())

    # Enumerate all possible arcs
    arcs_mp = list(MINE_TO_PORT_COST.keys())
    arcs_ps = list(PORT_TO_SMELTER_COST.keys())
    n_mp = len(arcs_mp)
    n_ps = len(arcs_ps)
    n_vars = n_mp + n_ps

    # Cost vector
    c = np.zeros(n_vars)
    for i, (m, p) in enumerate(arcs_mp):
        c[i] = MINE_TO_PORT_COST[(m, p)]
    for i, (p, s) in enumerate(arcs_ps):
        c[n_mp + i] = PORT_TO_SMELTER_COST[(p, s)]

    # Inequality constraints: A_ub @ x <= b_ub
    A_ub_rows = []
    b_ub_vals = []

    # Mine capacity: sum of outflows <= capacity
    for mine in mines:
        row = np.zeros(n_vars)
        for i, (m, p) in enumerate(arcs_mp):
            if m == mine:
                row[i] = 1.0
        A_ub_rows.append(row)
        b_ub_vals.append(MINES[mine]["capacity_kt"])

    # Port capacity: sum of inflows <= capacity
    for port in ports:
        row = np.zeros(n_vars)
        for i, (m, p) in enumerate(arcs_mp):
            if p == port:
                row[i] = 1.0
        A_ub_rows.append(row)
        b_ub_vals.append(PORTS[port]["capacity_kt"])

    # Smelter demand: sum of inflows >= demand  (convert to <= by negating)
    for smelter in smelters:
        row = np.zeros(n_vars)
        for i, (p, s) in enumerate(arcs_ps):
            if s == smelter:
                row[n_mp + i] = -1.0
        A_ub_rows.append(row)
        b_ub_vals.append(-SMELTERS[smelter]["demand_kt"] * demand_scale)

    A_ub = np.array(A_ub_rows)
    b_ub = np.array(b_ub_vals)

    # Equality constraints: port flow balance (inflow = outflow)
    A_eq_rows = []
    b_eq_vals = []
    for port in ports:
        row = np.zeros(n_vars)
        # Inflows from mines
        for i, (m, p) in enumerate(arcs_mp):
            if p == port:
                row[i] = 1.0
        # Outflows to smelters
        for i, (p, s) in enumerate(arcs_ps):
            if p == port:
                row[n_mp + i] = -1.0
        A_eq_rows.append(row)
        b_eq_vals.append(0.0)

    A_eq = np.array(A_eq_rows) if A_eq_rows else None
    b_eq = np.array(b_eq_vals) if b_eq_vals else None

    # Bounds: all flows >= 0
    bounds = [(0, None) for _ in range(n_vars)]

    # Solve
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")

    if not result.success:
        print(f"  [WARN] Optimization failed: {result.message}")
        # Try with relaxed demand
        return solve_logistics(demand_scale=0.9)

    x = result.x
    total_cost = result.fun

    # Parse results
    flows_mp = []
    for i, (m, p) in enumerate(arcs_mp):
        if x[i] > 0.1:
            flows_mp.append({"mine": m, "port": p, "flow_kt": x[i],
                             "cost_per_t": MINE_TO_PORT_COST[(m, p)],
                             "total_cost_M": x[i] * 1000 * MINE_TO_PORT_COST[(m, p)] / 1e6})
    flows_mp_df = pd.DataFrame(flows_mp)

    flows_ps = []
    for i, (p, s) in enumerate(arcs_ps):
        if x[n_mp + i] > 0.1:
            flows_ps.append({"port": p, "smelter": s, "flow_kt": x[n_mp + i],
                             "cost_per_t": PORT_TO_SMELTER_COST[(p, s)],
                             "total_cost_M": x[n_mp + i] * 1000 * PORT_TO_SMELTER_COST[(p, s)] / 1e6})
    flows_ps_df = pd.DataFrame(flows_ps)

    # Utilization
    mine_util = []
    for mine in mines:
        used = sum(x[i] for i, (m, p) in enumerate(arcs_mp) if m == mine)
        cap = MINES[mine]["capacity_kt"]
        mine_util.append({"mine": mine, "used_kt": used, "capacity_kt": cap,
                          "utilization": used / cap if cap > 0 else 0})
    mine_util_df = pd.DataFrame(mine_util)

    port_tp = []
    for port in ports:
        used = sum(x[i] for i, (m, p) in enumerate(arcs_mp) if p == port)
        cap = PORTS[port]["capacity_kt"]
        port_tp.append({"port": port, "throughput_kt": used, "capacity_kt": cap,
                        "utilization": used / cap if cap > 0 else 0})
    port_tp_df = pd.DataFrame(port_tp)

    smelter_fill = []
    for smelter in smelters:
        received = sum(x[n_mp + i] for i, (p, s) in enumerate(arcs_ps) if s == smelter)
        demand = SMELTERS[smelter]["demand_kt"] * demand_scale
        smelter_fill.append({"smelter": smelter, "received_kt": received,
                             "demand_kt": demand,
                             "fill_rate": received / demand if demand > 0 else 0})
    smelter_fill_df = pd.DataFrame(smelter_fill)

    return OptimizationResult(
        status="optimal" if result.success else "infeasible",
        total_cost=total_cost * 1000,  # Convert to $/year
        flows_mine_port=flows_mp_df,
        flows_port_smelter=flows_ps_df,
        mine_utilization=mine_util_df,
        port_throughput=port_tp_df,
        smelter_fill=smelter_fill_df,
        shadow_prices={},
    )


def plot_network(result, save=True):
    """Visualize the logistics network with flows."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(-1, 11); ax.set_ylim(-1, 7); ax.axis("off")
    ax.set_title("Copper Concentrate Logistics Network (Optimal Flows)", fontsize=14)

    # Node positions
    mine_y = np.linspace(1, 6, len(MINES))
    port_y = np.linspace(1.5, 5.5, len(PORTS))
    smelter_y = np.linspace(1, 6, len(SMELTERS))

    mine_pos = {m: (1, mine_y[i]) for i, m in enumerate(MINES)}
    port_pos = {p: (5, port_y[i]) for i, p in enumerate(PORTS)}
    smelter_pos = {s: (9, smelter_y[i]) for i, s in enumerate(SMELTERS)}

    # Draw nodes
    for name, (x, y) in mine_pos.items():
        short = name.split("(")[0].strip()
        ax.add_patch(plt.Rectangle((x - 0.8, y - 0.3), 1.6, 0.6,
                                    facecolor="#4CAF50", edgecolor="black", alpha=0.8))
        ax.text(x, y, short, ha="center", va="center", fontsize=7, fontweight="bold")

    for name, (x, y) in port_pos.items():
        short = name.split("(")[0].strip()
        ax.add_patch(plt.Rectangle((x - 0.8, y - 0.3), 1.6, 0.6,
                                    facecolor="#2196F3", edgecolor="black", alpha=0.8))
        ax.text(x, y, short, ha="center", va="center", fontsize=7, fontweight="bold", color="white")

    for name, (x, y) in smelter_pos.items():
        short = name.split("(")[0].strip()
        ax.add_patch(plt.Rectangle((x - 0.8, y - 0.3), 1.6, 0.6,
                                    facecolor="#FF9800", edgecolor="black", alpha=0.8))
        ax.text(x, y, short, ha="center", va="center", fontsize=7, fontweight="bold")

    # Draw flows
    max_flow = max(
        result.flows_mine_port["flow_kt"].max() if not result.flows_mine_port.empty else 1,
        result.flows_port_smelter["flow_kt"].max() if not result.flows_port_smelter.empty else 1,
    )

    for _, row in result.flows_mine_port.iterrows():
        m_pos = mine_pos[row["mine"]]
        p_pos = port_pos[row["port"]]
        width = max(0.5, row["flow_kt"] / max_flow * 4)
        ax.annotate("", xy=(p_pos[0] - 0.8, p_pos[1]), xytext=(m_pos[0] + 0.8, m_pos[1]),
                    arrowprops=dict(arrowstyle="->", linewidth=width, color="#4CAF50", alpha=0.6))
        mid_x = (m_pos[0] + p_pos[0]) / 2
        mid_y = (m_pos[1] + p_pos[1]) / 2
        ax.text(mid_x, mid_y + 0.15, f"{row['flow_kt']:.0f}kt", fontsize=6,
                ha="center", color="gray")

    for _, row in result.flows_port_smelter.iterrows():
        p_pos = port_pos[row["port"]]
        s_pos = smelter_pos[row["smelter"]]
        width = max(0.5, row["flow_kt"] / max_flow * 4)
        ax.annotate("", xy=(s_pos[0] - 0.8, s_pos[1]), xytext=(p_pos[0] + 0.8, p_pos[1]),
                    arrowprops=dict(arrowstyle="->", linewidth=width, color="#2196F3", alpha=0.6))

    # Labels
    ax.text(1, 6.5, "MINES", ha="center", fontsize=11, fontweight="bold", color="#4CAF50")
    ax.text(5, 6.5, "PORTS", ha="center", fontsize=11, fontweight="bold", color="#2196F3")
    ax.text(9, 6.5, "SMELTERS", ha="center", fontsize=11, fontweight="bold", color="#FF9800")
    ax.text(5, -0.5, f"Total Cost: ${result.total_cost / 1e6:,.1f}M/year",
            ha="center", fontsize=12, fontweight="bold")

    if save:
        path = os.path.join(REPORT_DIR, "lo_network.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [plot] Saved {path}")
    return fig


def main():
    t0 = time.time()
    print("=" * 60)
    print("  COPPER CONCENTRATE LOGISTICS OPTIMIZATION")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    print(f"\n  Mines: {len(MINES)} | Ports: {len(PORTS)} | Smelters: {len(SMELTERS)}")
    print(f"  Mine-Port arcs: {len(MINE_TO_PORT_COST)}")
    print(f"  Port-Smelter arcs: {len(PORT_TO_SMELTER_COST)}")

    # Solve
    print("\n-- Solving LP --\n")
    result = solve_logistics()
    print(f"  Status: {result.status}")
    print(f"  Total transport cost: ${result.total_cost / 1e6:,.1f}M/year")

    # Flows
    print("\n-- Mine -> Port Flows --")
    if not result.flows_mine_port.empty:
        print(result.flows_mine_port.to_string(index=False, float_format="{:.0f}".format))

    print("\n-- Port -> Smelter Flows --")
    if not result.flows_port_smelter.empty:
        print(result.flows_port_smelter.to_string(index=False, float_format="{:.0f}".format))

    # Utilization
    print("\n-- Mine Utilization --")
    print(result.mine_utilization.to_string(index=False, float_format="{:.1%}".format))

    print("\n-- Port Throughput --")
    print(result.port_throughput.to_string(index=False, float_format="{:.1%}".format))

    print("\n-- Smelter Fill Rate --")
    print(result.smelter_fill.to_string(index=False, float_format="{:.1%}".format))

    # Scenario: what if a port is disrupted?
    print("\n-- Scenario: Freight Rate +50% --")
    # Modify costs and re-solve
    original_costs = PORT_TO_SMELTER_COST.copy()
    for key in PORT_TO_SMELTER_COST:
        PORT_TO_SMELTER_COST[key] = int(PORT_TO_SMELTER_COST[key] * 1.5)
    result_high = solve_logistics()
    print(f"  New total cost: ${result_high.total_cost / 1e6:,.1f}M/year "
          f"(+${(result_high.total_cost - result.total_cost) / 1e6:,.1f}M)")
    # Restore
    for key in original_costs:
        PORT_TO_SMELTER_COST[key] = original_costs[key]

    # Charts
    print("\n-- Generating Charts --")
    plot_network(result)

    # Export
    result.flows_mine_port.to_csv(os.path.join(REPORT_DIR, "lo_flows_mine_port.csv"), index=False)
    result.flows_port_smelter.to_csv(os.path.join(REPORT_DIR, "lo_flows_port_smelter.csv"), index=False)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
