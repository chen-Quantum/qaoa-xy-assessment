# Summary

## Problem

The task asked for a constrained combinatorial optimization problem suited to
Hamming-weight-preserving mixers. I chose Maximum 2-Vertex-Cover on a fixed
5-vertex graph: select exactly `k = 2` of the `n = 5` vertices to cover as many
edges as possible. The hard constraint `sum_i x_i = k` is what makes the
XY-mixer worth comparing against the standard penalty approach.

## Model

For a bitstring `x`, the number of covered edges is

    cov(x) = sum over edges (i,j) of (x_i + x_j - x_i x_j).

QAOA minimizes, so the cost is `C(x) = -cov(x)`. Standard QAOA cannot enforce
the constraint with its mixer, so it adds a penalty `lambda (sum_i x_i - k)^2`
with `lambda = 10`. XY-QAOA uses the bare cost.

## Methods

- Standard QAOA: initial state `|+>^n`, X mixer, penalized cost.
- XY-QAOA: initial state the Dicke state `|D_5^2>` (uniform over weight-2
  bitstrings), XY mixer on the complete graph, unpenalized cost.

Both circuits are built by hand and simulated exactly with `Statevector`. The
parameters (gamma, beta) are optimized with COBYLA over a few restarts. Default
depth is `p = 1`.

The XY mixer preserves Hamming weight because it commutes with the total
excitation operator, so the state stays in the feasible `k = 2` subspace for
the whole circuit. `src/checks.py` verifies this directly: it builds the mixer
and `Z_total` as matrices and confirms `[Z_total, H_XY] = 0` while
`[Z_total, H_X] != 0`.

## Classical baseline

Brute force over all `2^5 = 32` bitstrings gives the ground truth: 10 feasible
(weight-2) bitstrings, and a feasible optimum of 6 covered edges, attained at
`01010` among others. QAOA results are reported as an approximation ratio
against this value.

## Metrics

- feasible probability: total probability on weight-2 bitstrings;
- approximation ratio: covered edges of the best feasible bitstring found,
  divided by the classical optimum;
- leakage: probability mass outside the feasible subspace.

## What the results mean

At `p = 1` both methods recover an optimal bitstring (`01010`, value 6). The
clear difference is feasibility. XY-QAOA keeps essentially all of its
probability on feasible states, so any measurement returns a valid solution.
Standard QAOA leaks some probability onto infeasible weights, because the
penalty only discourages constraint violations rather than forbidding them.
This matches the intent of the XY mixer: trade a more involved state
preparation for an exactly feasible search space.

The sweeps do not change this picture. Across all six graphs, both depths, and
every penalty weight tried, XY-QAOA stays at feasible probability 1, while
standard QAOA's feasible probability stays roughly in the 0.5-0.7 range and
shifts with the penalty weight. These are small fixed-instance checks at
n = 5, not a scaling or advantage claim.

## Limitations

- This is exact statevector simulation at `n = 5`, not a hardware run, and it
  says nothing about scaling or quantum advantage.
- The Dicke state is prepared with `initialize`; a hardware implementation
  would need an explicit preparation circuit.
- I do not claim XY-QAOA gives better objective values in general. The
  property demonstrated here is feasibility preservation, not a better optimum.
- I kept COBYLA as the default because it is derivative-free and stable enough
  for this small p = 1 / p = 2 statevector experiment; `run_sweeps.py` also
  tries Nelder-Mead and Powell for comparison.

## What I would improve next

- Replace `initialize` with an explicit Dicke-state preparation circuit and
  count its gate cost.
- Push to larger `n` and higher `p` to see where the feasibility advantage
  still helps once state preparation is no longer free.
- Add shot-based sampling and a simple noise model to check how quickly the
  feasibility guarantee degrades away from the exact-statevector setting.
