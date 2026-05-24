"""Headline comparison on the original 5-vertex graph: classical brute force,
standard QAOA (p=1) and XY-QAOA (p=1). Saves a JSON summary and the main
plots, then runs the sanity checks.

    python main.py
"""

from __future__ import annotations

import json
from pathlib import Path

from src.checks import mixer_weight_symmetry, print_checks, run_sanity_checks
from src.plots import (
    plot_feasibility_comparison, plot_probability_distribution,
    plot_side_by_side, plot_weight_sectors,
)
from src.problem import (
    EDGES, K, LAMBDA_PENALTY, N, problem_summary_text,
    summarize_classical_baseline,
)
from src.qaoa import run_standard_qaoa, run_xy_qaoa

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def _pct(p: float) -> str:
    return f"{100 * p:.2f}%"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    print(problem_summary_text())
    print()

    classical = summarize_classical_baseline()
    print(f"Classical brute force: optimum cov = {classical['best_feasible_value']} "
          f"at {classical['best_feasible_bitstrings']} "
          f"({classical['num_feasible']} feasible bitstrings of {classical['num_bitstrings']})")

    sym = mixer_weight_symmetry()
    print(f"XY mixer preserves Hamming weight: {sym['xy_preserves_weight']}   "
          f"X mixer preserves Hamming weight: {sym['x_preserves_weight']}")
    print()

    print("Running standard QAOA (p=1)...")
    std = run_standard_qaoa(p=1)
    print("Running XY-QAOA (p=1)...")
    xy = run_xy_qaoa(p=1)
    print()

    for name, r in [("Standard QAOA", std), ("XY-QAOA", xy)]:
        print(f"{name}:")
        print(f"  most probable bitstring = {r['most_probable_bitstring']} "
              f"(feasible: {r['most_probable_is_feasible']}, "
              f"cov = {r['most_probable_covered_edges']})")
        print(f"  best feasible bitstring = {r['best_feasible_bitstring']} "
              f"(cov = {r['best_feasible_covered_edges']})")
        print(f"  feasible probability    = {_pct(r['feasible_probability'])}")
        print(f"  approx ratio (feasible) = {r['approx_ratio_best_feasible']:.3f}")
        print()

    plot_probability_distribution(
        std["probabilities"], "Standard QAOA (X mixer + penalty)",
        RESULTS / "probability_standard.png")
    plot_probability_distribution(
        xy["probabilities"], "XY-QAOA (XY mixer, no penalty)",
        RESULTS / "probability_xy.png")
    plot_feasibility_comparison(
        std["feasible_probability"], xy["feasible_probability"],
        RESULTS / "feasibility_comparison.png")
    plot_weight_sectors(
        std["probabilities"], "Standard QAOA - probability per Hamming-weight sector",
        RESULTS / "weight_sectors_standard.png")
    plot_weight_sectors(
        xy["probabilities"], "XY-QAOA - probability per Hamming-weight sector",
        RESULTS / "weight_sectors_xy.png")
    plot_side_by_side(
        std["probabilities"], xy["probabilities"],
        RESULTS / "top_bitstrings_side_by_side.png")

    summary = {
        "problem": {
            "n": N, "k": K, "edges": EDGES,
            "lambda_penalty": LAMBDA_PENALTY,
            "bitstring_convention": "leftmost character = vertex 0",
        },
        "classical": classical,
        "mixer_weight_symmetry": sym,
        "standard_qaoa": std,
        "xy_qaoa": xy,
    }
    with open(RESULTS / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print("Saved to results/:")
    for name in ["results_summary.json", "probability_standard.png",
                 "probability_xy.png", "feasibility_comparison.png",
                 "weight_sectors_standard.png", "weight_sectors_xy.png",
                 "top_bitstrings_side_by_side.png"]:
        print(f"  {name}")
    print()

    print_checks(run_sanity_checks(std, xy))


if __name__ == "__main__":
    main()
