"""Cheap correctness checks.

`run_sanity_checks` asserts the classical facts and that the output
distributions behave. `mixer_weight_symmetry` is a small group-theory check
that explains *why* XY-QAOA stays feasible: the Hamming-weight operator is
(n I - Z_total) / 2, so a mixer preserves weight exactly when it commutes
with Z_total. We build the 32x32 matrices and check the commutators directly.
"""

from __future__ import annotations

from functools import reduce
from typing import Dict, List, Tuple

import numpy as np

from .problem import (
    K, N, all_bitstrings, all_mixer_edges, hamming_weight,
    summarize_classical_baseline,
)

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def _pauli_on(P: np.ndarray, i: int, n: int) -> np.ndarray:
    # qubit 0 is the least significant bit, i.e. the rightmost kron factor.
    return reduce(np.kron, reversed([P if j == i else _I for j in range(n)]))


def _total_z(n: int) -> np.ndarray:
    return sum(_pauli_on(_Z, i, n) for i in range(n))


def _x_mixer(n: int) -> np.ndarray:
    return sum(_pauli_on(_X, i, n) for i in range(n))


def _xy_mixer(n: int, edges) -> np.ndarray:
    H = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i, j in edges:
        H += _pauli_on(_X, i, n) @ _pauli_on(_X, j, n)
        H += _pauli_on(_Y, i, n) @ _pauli_on(_Y, j, n)
    return H


def mixer_weight_symmetry(n: int = N, mixer_edges=None, tol: float = 1e-10) -> Dict:
    if mixer_edges is None:
        mixer_edges = all_mixer_edges(n)
    Z = _total_z(n)
    H_xy = _xy_mixer(n, mixer_edges)
    H_x = _x_mixer(n)
    comm_xy = float(np.max(np.abs(Z @ H_xy - H_xy @ Z)))
    comm_x = float(np.max(np.abs(Z @ H_x - H_x @ Z)))
    return {
        "xy_commutator_norm": comm_xy,
        "x_commutator_norm": comm_x,
        "xy_preserves_weight": comm_xy < tol,
        "x_preserves_weight": comm_x < tol,
    }


def run_sanity_checks(standard: Dict, xy: Dict, k: int = K) -> List[Tuple[str, bool]]:
    classical = summarize_classical_baseline()
    bits = all_bitstrings(N)
    checks = [
        ("there are 2^5 = 32 bitstrings", len(bits) == 32),
        ("there are C(5,2) = 10 feasible bitstrings",
         sum(1 for s in bits if hamming_weight(s) == k) == 10),
        ("classical optimum value is 6", classical["best_feasible_value"] == 6),
        ("01010 is an optimal feasible bitstring",
         "01010" in classical["best_feasible_bitstrings"]),
        ("standard distribution sums to 1",
         abs(sum(standard["probabilities"].values()) - 1.0) < 1e-6),
        ("xy distribution sums to 1",
         abs(sum(xy["probabilities"].values()) - 1.0) < 1e-6),
        ("xy feasible probability is ~ 1", xy["feasible_probability"] > 0.999),
    ]
    return [(name, bool(ok)) for name, ok in checks]


def print_checks(checks: List[Tuple[str, bool]]) -> None:
    print("Sanity checks:")
    for name, ok in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in checks):
        raise AssertionError("one or more sanity checks failed")
