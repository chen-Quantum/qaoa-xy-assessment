"""Maximum k-Vertex-Cover on a small graph, plus the bit-level helpers the
rest of the project relies on.

Objective (maximize):
    cov(x) = number of edges with at least one selected endpoint
           = sum_{(i,j) in E} (x_i + x_j - x_i * x_j)
subject to sum_i x_i = k.

QAOA minimizes, so the cost handed to the circuits is C(x) = -cov(x). The
standard X mixer cannot enforce the constraint, so it gets a quadratic
penalty; the XY mixer keeps the state at Hamming weight k on its own and
uses the bare cost.

Bitstring convention: a length-n string with the leftmost character = vertex 0,
so "01010" selects vertices {1, 3}. Qiskit stores statevector amplitudes in
little-endian order; statevector_probabilities() converts once so nothing
else has to think about endianness.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

N = 5
K = 2

# The graph used for the headline result.
EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 4),
    (2, 3), (3, 4),
]

LAMBDA_PENALTY = 10.0


# --- bit helpers ---

def int_to_bits(index: int, n: int) -> List[int]:
    """[b_0, ..., b_{n-1}] with b_i the value of qubit i (little-endian)."""
    return [(index >> i) & 1 for i in range(n)]


def bits_to_string(bits) -> str:
    return "".join(str(b) for b in bits)


def string_to_bits(s: str) -> List[int]:
    return [int(c) for c in s]


def hamming_weight(x) -> int:
    if isinstance(x, str):
        return sum(int(c) for c in x)
    return int(sum(x))


def all_bitstrings(n: int) -> List[str]:
    return [bits_to_string(int_to_bits(i, n)) for i in range(2 ** n)]


def _as_bits(x) -> List[int]:
    return string_to_bits(x) if isinstance(x, str) else list(x)


# --- objective ---

def is_feasible(x, k: int = K) -> bool:
    return hamming_weight(x) == k


def covered_edges(x, edges=EDGES) -> int:
    bits = _as_bits(x)
    return int(sum(bits[i] + bits[j] - bits[i] * bits[j] for i, j in edges))


def cost_unpenalized(x, edges=EDGES) -> float:
    """C(x) = -cov(x). Used by XY-QAOA."""
    return -float(covered_edges(x, edges))


def cost_penalized(x, edges=EDGES, lambda_penalty: float = LAMBDA_PENALTY,
                   k: int = K) -> float:
    """C(x) = -cov(x) + lambda * (sum_i x_i - k)^2. Used by standard QAOA."""
    bits = _as_bits(x)
    return -float(covered_edges(bits, edges)) + lambda_penalty * (sum(bits) - k) ** 2


def cost_vector(edges=EDGES, penalized: bool = False,
                lambda_penalty: float = LAMBDA_PENALTY, k: int = K) -> np.ndarray:
    """Cost of every basis state, indexed in Qiskit little-endian order.

    This is the diagonal of the cost Hamiltonian and feeds the cost-phase gate.
    """
    strings = all_bitstrings(N)
    out = np.empty(2 ** N)
    for idx in range(2 ** N):
        if penalized:
            out[idx] = cost_penalized(strings[idx], edges, lambda_penalty, k)
        else:
            out[idx] = cost_unpenalized(strings[idx], edges)
    return out


def all_mixer_edges(n: int = N) -> List[Tuple[int, int]]:
    """Complete-graph (K_n) connectivity for the XY mixer."""
    return list(combinations(range(n), 2))


# --- statevector post-processing ---

def statevector_probabilities(statevector, n: int) -> Dict[str, float]:
    """Map each bitstring (vertex 0 on the left) to its probability."""
    probs = np.abs(np.asarray(statevector)) ** 2
    return {bits_to_string(int_to_bits(i, n)): float(probs[i])
            for i in range(2 ** n)}


def normalize_small_probs(probs: Dict[str, float], tol: float = 1e-12) -> Dict[str, float]:
    """Zero out numerical noise and renormalize so the values sum to 1."""
    cleaned = {s: (p if p > tol else 0.0) for s, p in probs.items()}
    total = sum(cleaned.values())
    return cleaned if total == 0 else {s: p / total for s, p in cleaned.items()}


def feasible_probability(probs: Dict[str, float], k: int = K) -> float:
    return float(sum(p for s, p in probs.items() if hamming_weight(s) == k))


def best_bitstring_from_probs(probs: Dict[str, float]) -> str:
    return max(probs.items(), key=lambda kv: kv[1])[0]


def best_feasible_bitstring_from_probs(probs: Dict[str, float],
                                       k: int = K) -> Optional[str]:
    feasible = [(s, p) for s, p in probs.items() if hamming_weight(s) == k]
    return max(feasible, key=lambda kv: kv[1])[0] if feasible else None


# --- classical baseline (brute force over all 2^n bitstrings) ---

def summarize_classical_baseline(edges=EDGES, k: int = K) -> Dict:
    rows = [(s, covered_edges(s, edges), hamming_weight(s) == k)
            for s in all_bitstrings(N)]
    feasible = [(s, c) for s, c, ok in rows if ok]
    best_feasible_value = max(c for _, c in feasible)
    best_unconstrained_value = max(c for _, c, _ in rows)
    return {
        "n": N,
        "k": k,
        "num_bitstrings": len(rows),
        "num_feasible": len(feasible),
        "best_feasible_value": best_feasible_value,
        "best_feasible_bitstrings": [s for s, c in feasible
                                     if c == best_feasible_value],
        "best_unconstrained_value": best_unconstrained_value,
    }


def problem_summary_text(edges=EDGES, k: int = K) -> str:
    return (f"Maximum {k}-Vertex-Cover, n = {N}, k = {k}\n"
            f"  edges  = {edges}\n"
            f"  lambda = {LAMBDA_PENALTY} (penalty, standard QAOA only)")
