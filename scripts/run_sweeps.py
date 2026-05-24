"""Extra experiments. None of these are needed for the headline result in
main.py; they probe how the two methods behave as we vary the penalty weight,
the circuit depth, the graph, and the classical optimizer.

Everything is a 5-qubit statevector, so the whole script runs in a couple of
minutes on a laptop. Outputs go under results/sweeps/.

    python scripts/run_sweeps.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.problem import EDGES, summarize_classical_baseline
from src.qaoa import run_standard_qaoa, run_xy_qaoa

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sweeps"

# Fixed 5-vertex graphs (n = 5, k = 2 throughout). No randomness.
GRAPHS = {
    "original": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (2, 3), (3, 4)],
    "cycle_c5": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)],
    "path_p5": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "star": [(0, 1), (0, 2), (0, 3), (0, 4)],
    "irregular_1": [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)],
    "irregular_2": [(0, 1), (0, 3), (1, 2), (1, 4), (2, 4), (3, 4)],
}

STD_COLOR = "#d6604d"
XY_COLOR = "#1b7837"


# --- small plotting helpers ---

def _line_plot(x, y, xlabel, ylabel, title, path, color="#1f4e79", ylim=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, y, "o-", color=color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _paired_bar(groups, std_vals, xy_vals, ylabel, title, path,
                tick_labels=None, ylim=None, fmt="{:.3f}"):
    """Two bars (standard, xy) per group."""
    x = np.arange(len(groups))
    width = 0.38
    top = ylim[1] if ylim else max(std_vals + xy_vals + [0.01])
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(groups)), 4.8))
    for offset, vals, label, color in [
        (-width / 2, std_vals, "standard", STD_COLOR),
        (width / 2, xy_vals, "xy", XY_COLOR),
    ]:
        bars = ax.bar(x + offset, vals, width, label=label, color=color,
                      edgecolor="black", linewidth=0.7)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + top * 0.01,
                    fmt.format(v), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels or [str(g) for g in groups],
                       rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _single_bar(labels, values, ylabel, title, path, color="#1f4e79", ylim=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=color, edgecolor="black", linewidth=0.8)
    top = ylim[1] if ylim else max(values + [0.01])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + top * 0.01,
                f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- A. penalty weight sweep (standard QAOA) ---

def lambda_sweep(lambdas=(1, 2, 5, 10, 20, 50), n_restarts=6):
    rows = []
    for lam in lambdas:
        r = run_standard_qaoa(EDGES, p=1, n_restarts=n_restarts, lambda_penalty=lam)
        rows.append({
            "lambda": lam,
            "feasible_probability": r["feasible_probability"],
            "energy": r["energy"],
            "most_probable_bitstring": r["most_probable_bitstring"],
            "most_probable_feasible": r["most_probable_is_feasible"],
            "approx_ratio_best_feasible": r["approx_ratio_best_feasible"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lambda_sweep.csv", index=False)
    _line_plot(df["lambda"], df["feasible_probability"],
               "penalty weight lambda", "feasible probability (wt = 2)",
               "Standard QAOA: feasibility vs penalty weight (p=1)",
               OUT / "lambda_sweep_feasibility.png", color=XY_COLOR, ylim=(0, 1.05))
    _line_plot(df["lambda"], df["energy"],
               "penalty weight lambda", "optimized energy (penalized cost)",
               "Standard QAOA: optimized energy vs penalty weight (p=1)",
               OUT / "lambda_sweep_energy.png")
    return df


# --- B. depth comparison (standard vs XY) ---

def depth_comparison(depths=(1, 2), n_restarts=6):
    rows = []
    for p in depths:
        for r in (run_standard_qaoa(EDGES, p=p, n_restarts=n_restarts),
                  run_xy_qaoa(EDGES, p=p, n_restarts=n_restarts)):
            rows.append({
                "method": r["label"], "p": p,
                "feasible_probability": r["feasible_probability"],
                "best_probability": max(r["probabilities"].values()),
                "best_feasible_bitstring": r["best_feasible_bitstring"],
                "approx_ratio_best_feasible": r["approx_ratio_best_feasible"],
                "energy": r["energy"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "depth_comparison.csv", index=False)

    ps = list(depths)
    labels = [f"p={p}" for p in ps]
    std_feas = [_pick(df, "standard", p, "feasible_probability") for p in ps]
    xy_feas = [_pick(df, "xy", p, "feasible_probability") for p in ps]
    std_best = [_pick(df, "standard", p, "best_probability") for p in ps]
    xy_best = [_pick(df, "xy", p, "best_probability") for p in ps]
    _paired_bar(ps, std_feas, xy_feas, "feasible probability (wt = 2)",
                "Feasible probability vs depth", OUT / "depth_feasibility.png",
                tick_labels=labels, ylim=(0, 1.1))
    _paired_bar(ps, std_best, xy_best, "P(most probable bitstring)",
                "Most-probable-bitstring weight vs depth",
                OUT / "depth_best_probability.png", tick_labels=labels, ylim=(0, 1.0))
    return df


def _pick(df, method, p, col):
    sel = df[(df["method"] == method) & (df["p"] == p)][col]
    return float(sel.iloc[0])


# --- C. graph comparison ---

def graph_comparison(n_restarts=6):
    rows = []
    for name, edges in GRAPHS.items():
        classical = summarize_classical_baseline(edges)
        std = run_standard_qaoa(edges, p=1, n_restarts=n_restarts)
        xy = run_xy_qaoa(edges, p=1, n_restarts=n_restarts)
        for r in (std, xy):
            rows.append({
                "graph": name, "method": r["label"], "edge_count": len(edges),
                "classical_optimum": classical["best_feasible_value"],
                "feasible_probability": r["feasible_probability"],
                "best_feasible_value": r["best_feasible_covered_edges"],
                "best_probability": max(r["probabilities"].values()),
                "approx_ratio_best_feasible": r["approx_ratio_best_feasible"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "graph_comparison.csv", index=False)

    names = list(GRAPHS)
    feas_std = [_pick_graph(df, "standard", g, "feasible_probability") for g in names]
    feas_xy = [_pick_graph(df, "xy", g, "feasible_probability") for g in names]
    val_std = [_pick_graph(df, "standard", g, "best_feasible_value") for g in names]
    val_xy = [_pick_graph(df, "xy", g, "best_feasible_value") for g in names]
    best_std = [_pick_graph(df, "standard", g, "best_probability") for g in names]
    best_xy = [_pick_graph(df, "xy", g, "best_probability") for g in names]
    _paired_bar(names, feas_std, feas_xy, "feasible probability (wt = 2)",
                "Feasible probability per graph",
                OUT / "graph_comparison_feasibility.png", ylim=(0, 1.1))
    _paired_bar(names, val_std, val_xy, "covered edges of best feasible bitstring",
                "Best feasible value per graph",
                OUT / "graph_comparison_best_value.png", fmt="{:.0f}",
                ylim=(0, max(val_std + val_xy) * 1.2 + 1))
    _paired_bar(names, best_std, best_xy, "P(most probable bitstring)",
                "Most-probable-bitstring weight per graph",
                OUT / "graph_comparison_best_probability.png", ylim=(0, 1.0))
    return df


def _pick_graph(df, method, graph, col):
    sel = df[(df["method"] == method) & (df["graph"] == graph)][col]
    v = sel.iloc[0]
    return float(v) if v is not None else 0.0


# --- D. optimizer comparison (standard QAOA) ---

def optimizer_comparison(optimizers=("COBYLA", "Nelder-Mead", "Powell"), n_restarts=6):
    rows = []
    for opt in optimizers:
        r = run_standard_qaoa(EDGES, p=1, n_restarts=n_restarts, optimizer=opt)
        rows.append({
            "optimizer": opt,
            "energy": r["energy"],
            "feasible_probability": r["feasible_probability"],
            "most_probable_bitstring": r["most_probable_bitstring"],
            "approx_ratio_best_feasible": r["approx_ratio_best_feasible"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "optimizer_comparison.csv", index=False)
    _single_bar(list(df["optimizer"]), list(df["energy"]),
                "optimized energy (penalized cost)",
                "Standard QAOA: optimizer vs final energy",
                OUT / "optimizer_comparison_energy.png")
    _single_bar(list(df["optimizer"]), list(df["feasible_probability"]),
                "feasible probability (wt = 2)",
                "Standard QAOA: optimizer vs feasibility",
                OUT / "optimizer_comparison_feasibility.png", color=XY_COLOR, ylim=(0, 1.05))
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("A. penalty weight sweep (standard QAOA)...")
    lambda_sweep()
    print("B. depth comparison (p = 1, 2)...")
    depth_comparison()
    print("C. graph comparison (6 fixed graphs)...")
    graph_comparison()
    print("D. optimizer comparison (COBYLA / Nelder-Mead / Powell)...")
    optimizer_comparison()
    print("Done. Outputs in", OUT)


if __name__ == "__main__":
    main()
