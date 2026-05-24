"""Plots for the output distributions. Bars are coloured by Hamming weight,
and the feasible weight (k = 2) is outlined so it stands out.
"""

from __future__ import annotations

from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .problem import K, N, hamming_weight

# One colour per Hamming weight; the feasible weight is the green one.
WEIGHT_COLORS = {
    0: "#762a83",
    1: "#9970ab",
    2: "#1b7837",
    3: "#f4a582",
    4: "#d6604d",
    5: "#b2182b",
}
FEASIBLE_EDGE = "#0b3d1e"


def _weight_legend(ax, k, n):
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=WEIGHT_COLORS[w],
                      edgecolor="black", linewidth=0.6,
                      label=f"weight {w}" + ("  (feasible)" if w == k else ""))
        for w in range(n + 1)
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2, framealpha=0.9)


def plot_probability_distribution(probs: Dict[str, float], title: str,
                                  filename, k: int = K, n: int = N) -> None:
    labels = sorted(probs)
    values = [probs[s] for s in labels]
    colors = [WEIGHT_COLORS.get(hamming_weight(s), "#555555") for s in labels]
    edges = [FEASIBLE_EDGE if hamming_weight(s) == k else "black" for s in labels]
    widths = [1.6 if hamming_weight(s) == k else 0.4 for s in labels]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(labels)), values, color=colors, edgecolor=edges, linewidth=widths)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8, family="monospace")
    ax.set_xlabel("bitstring  (leftmost bit = vertex 0)")
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.set_ylim(0, max(0.05, max(values) * 1.15))
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    _weight_legend(ax, k, n)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_weight_sectors(probs: Dict[str, float], title: str,
                        filename, k: int = K, n: int = N) -> None:
    sector = {w: 0.0 for w in range(n + 1)}
    for s, p in probs.items():
        sector[hamming_weight(s)] += p
    weights = list(range(n + 1))
    masses = [sector[w] for w in weights]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(weights, masses,
           color=[WEIGHT_COLORS[w] for w in weights],
           edgecolor=[FEASIBLE_EDGE if w == k else "black" for w in weights],
           linewidth=[2.2 if w == k else 0.7 for w in weights])
    for w, m in zip(weights, masses):
        ax.text(w, m + 0.02, f"{m:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(weights)
    ax.set_xlabel("Hamming weight")
    ax.set_ylabel("total probability in sector")
    ax.set_title(title)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_feasibility_comparison(p_standard: float, p_xy: float, filename) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ["Standard QAOA\n(X mixer, penalty)", "XY-QAOA\n(XY mixer, no penalty)"]
    values = [p_standard, p_xy]
    bars = ax.bar(labels, values, color=["#d6604d", "#1b7837"],
                  edgecolor="black", linewidth=1.2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03,
                f"{v * 100:.2f}%", ha="center", fontsize=13, fontweight="bold")
    ax.axhline(1.0, color=FEASIBLE_EDGE, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_ylabel("probability on the feasible subspace (wt = 2)")
    ax.set_ylim(0, 1.15)
    ax.set_title("Probability of measuring a feasible bitstring")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_side_by_side(probs_std: Dict[str, float], probs_xy: Dict[str, float],
                      filename, k: int = K, n: int = N, top: int = 12) -> None:
    """Top bitstrings of each method, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    pairs = [
        (axes[0], probs_std, "Standard QAOA - top bitstrings"),
        (axes[1], probs_xy, "XY-QAOA - top bitstrings"),
    ]
    for ax, probs, title in pairs:
        items = sorted(probs.items(), key=lambda kv: -kv[1])[:top]
        labels = [s for s, _ in items]
        values = [p for _, p in items]
        colors = [WEIGHT_COLORS.get(hamming_weight(s), "#555555") for s in labels]
        edges = [FEASIBLE_EDGE if hamming_weight(s) == k else "black" for s in labels]
        widths = [2.0 if hamming_weight(s) == k else 0.6 for s in labels]
        ax.bar(range(len(items)), values, color=colors, edgecolor=edges, linewidth=widths)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(labels, rotation=90, fontsize=8, family="monospace")
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("probability")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
