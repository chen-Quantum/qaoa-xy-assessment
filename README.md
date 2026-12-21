# QAOA and XY-QAOA for Maximum 2-Vertex-Cover

**[Project page & video](https://chengadi.science/projects/qaoa-xy-assessment/)** · **[Interactive demo](https://chengadi.science/projects/qaoa-xy-assessment/#lab)** · [Results & scope](https://chengadi.science/projects/qaoa-xy-assessment/#results)

A small Qiskit study comparing standard QAOA with a constraint-preserving
XY-mixer variant on a constrained combinatorial problem. Everything runs as
an exact 5-qubit statevector simulation; the QAOA circuits are built by hand
rather than with Qiskit's QAOA primitive.

## Problem

Maximum 2-Vertex-Cover on a fixed 5-vertex graph:

- `n = 5`, `k = 2` (pick exactly 2 vertices)
- edges: `[(0,1), (0,2), (0,3), (1,2), (1,4), (2,3), (3,4)]`
- objective: maximize the number of edges with at least one chosen endpoint
- bitstring convention: leftmost bit is vertex 0, so `01010` selects {1, 3}
- classical optimum (brute force over all 32 bitstrings): value 6, e.g. `01010`

Standard QAOA starts from `|+>^n`, uses the X mixer, and enforces `sum_i x_i = k`
with a quadratic penalty. XY-QAOA starts from the Dicke state over weight-2
bitstrings, uses the XY mixer, and needs no penalty: the mixer conserves
Hamming weight, so the state never leaves the feasible subspace.

## Install

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Headline comparison (fast, p = 1):

```
python main.py
```

Extra experiments (penalty sweep, depth, graphs, optimizers; a couple of minutes):

```
python scripts/run_sweeps.py
```

`scripts/run_all.py` is just a wrapper around `main.py`.

## Output

`main.py` writes to `results/`:

- `results_summary.json` - all numbers from the run
- `probability_standard.png`, `probability_xy.png` - output distributions
- `feasibility_comparison.png` - feasible probability, both methods
- `weight_sectors_standard.png`, `weight_sectors_xy.png` - mass per Hamming weight
- `top_bitstrings_side_by_side.png`

`scripts/run_sweeps.py` writes CSVs and plots under `results/sweeps/`.

## What to expect

Both methods find an optimal bitstring (`01010`, value 6) at p = 1. The
difference is feasibility: XY-QAOA keeps essentially all of its probability on
weight-2 bitstrings, while standard QAOA leaks some probability onto infeasible
weights because the penalty is soft. See `SUMMARY.md` for the short write-up.

## Results

The default run compares standard QAOA and XY-QAOA on the original graph.

![Standard QAOA distribution](results/probability_standard.png)

![XY-QAOA distribution](results/probability_xy.png)

![Feasible probability comparison](results/feasibility_comparison.png)

The sweep script adds small checks over the penalty weight, circuit depth,
graph instance, and optimizer.

![Feasible probability per graph](results/sweeps/graph_comparison_feasibility.png)

![Feasibility vs penalty weight](results/sweeps/lambda_sweep_feasibility.png)
