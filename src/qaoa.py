"""Manual QAOA circuits for the vertex-cover problem.

Both variants share the same shape -- prepare an initial state, then apply
p layers of (cost phase, mixer) -- and differ in three places:

    standard QAOA : |+>^n start, penalized cost, X mixer
    XY-QAOA       : Dicke-state start, bare cost, XY mixer (keeps weight = k)

The circuits are built by hand (no Qiskit QAOA primitive) and evaluated with
exact statevector simulation. The variational parameters are optimized with a
derivative-free optimizer over a handful of restarts.
"""

from __future__ import annotations

from math import comb, sqrt
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from .problem import (
    EDGES, K, LAMBDA_PENALTY, N,
    all_mixer_edges, best_bitstring_from_probs,
    best_feasible_bitstring_from_probs, cost_vector, covered_edges,
    feasible_probability, hamming_weight, int_to_bits,
    normalize_small_probs, statevector_probabilities,
    summarize_classical_baseline,
)


# --- mixers ---
# Qiskit's rotation gates carry a factor 1/2 in the exponent:
#   RX(t) = exp(-i t/2 X), RXX(t) = exp(-i t/2 XX), RYY(t) = exp(-i t/2 YY).
# So exp(-i beta X_i) is rx(2 beta, i), and one XY edge exp(-i beta (XX+YY))
# splits into rxx(2 beta) followed by ryy(2 beta) (the two terms commute).

def apply_x_mixer(qc: QuantumCircuit, beta: float) -> None:
    for i in range(qc.num_qubits):
        qc.rx(2.0 * beta, i)


def apply_xy_mixer(qc: QuantumCircuit, beta: float,
                   mixer_edges) -> None:
    for i, j in mixer_edges:
        qc.rxx(2.0 * beta, i, j)
        qc.ryy(2.0 * beta, i, j)


def dicke_amplitudes(n: int = N, k: int = K) -> np.ndarray:
    """Uniform superposition over all weight-k basis states, |D_n^k>."""
    amps = np.zeros(2 ** n, dtype=complex)
    coeff = 1.0 / sqrt(comb(n, k))
    for idx in range(2 ** n):
        if sum(int_to_bits(idx, n)) == k:
            amps[idx] = coeff
    return amps


def _cost_phase(cost_diag: np.ndarray, gamma: float) -> DiagonalGate:
    """U_C(gamma) = diag(exp(-i gamma C(x)))."""
    return DiagonalGate(np.exp(-1j * gamma * cost_diag))


def build_standard_circuit(gammas, betas, cost_diag, p: int = 1) -> QuantumCircuit:
    qc = QuantumCircuit(N)
    qc.h(range(N))
    for layer in range(p):
        qc.append(_cost_phase(cost_diag, float(gammas[layer])), range(N))
        apply_x_mixer(qc, float(betas[layer]))
    return qc


def build_xy_circuit(gammas, betas, cost_diag, mixer_edges, dicke,
                     p: int = 1) -> QuantumCircuit:
    qc = QuantumCircuit(N)
    qc.initialize(dicke, range(N))
    for layer in range(p):
        qc.append(_cost_phase(cost_diag, float(gammas[layer])), range(N))
        apply_xy_mixer(qc, float(betas[layer]), mixer_edges)
    return qc


# --- optimization ---

def _initial_points(p: int, n_restarts: int, rng: np.random.Generator) -> List[np.ndarray]:
    """A few fixed starts plus random ones. gamma in [0, pi], beta in [0, pi/2]."""
    fixed = [
        np.concatenate([np.full(p, 0.3), np.full(p, 0.4)]),
        np.concatenate([np.full(p, 0.6), np.full(p, 0.8)]),
        np.concatenate([np.full(p, 1.0), np.full(p, 0.2)]),
    ]
    extra = [np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
             for _ in range(max(0, n_restarts - len(fixed)))]
    return fixed + extra


def _options(optimizer: str, maxiter: int) -> Dict:
    if optimizer.upper() == "COBYLA":
        return {"maxiter": maxiter, "rhobeg": 0.3, "disp": False}
    return {"maxiter": maxiter, "disp": False}


def _optimize(energy: Callable[[np.ndarray], float], p: int, n_restarts: int,
              optimizer: str, maxiter: int, seed: int):
    rng = np.random.default_rng(seed)
    best = None
    for x0 in _initial_points(p, n_restarts, rng):
        res = minimize(energy, x0=x0, method=optimizer,
                       options=_options(optimizer, maxiter))
        if best is None or res.fun < best.fun:
            best = res
    return best


def _expectation(params: np.ndarray, build, cost_diag: np.ndarray, p: int) -> float:
    gammas, betas = params[:p], params[p:]
    qc = build(gammas, betas)
    probs = np.abs(np.asarray(Statevector(qc).data)) ** 2
    return float(np.dot(probs, cost_diag))


def _summary(edges, probs, gammas, betas, energy, k, label, p, optimizer) -> Dict:
    most = best_bitstring_from_probs(probs)
    feas = best_feasible_bitstring_from_probs(probs, k)
    feas_prob = feasible_probability(probs, k)
    opt = summarize_classical_baseline(edges, k)["best_feasible_value"]

    def cov(s):
        return covered_edges(s, edges)

    return {
        "label": label,
        "p": p,
        "optimizer": optimizer,
        "gamma": [float(g) for g in np.atleast_1d(gammas)],
        "beta": [float(b) for b in np.atleast_1d(betas)],
        "energy": float(energy),
        "most_probable_bitstring": most,
        "most_probable_is_feasible": hamming_weight(most) == k,
        "most_probable_covered_edges": cov(most),
        "best_feasible_bitstring": feas,
        "best_feasible_covered_edges": cov(feas) if feas else None,
        "feasible_probability": feas_prob,
        "leakage": 1.0 - feas_prob,
        "approx_ratio_most_probable": cov(most) / opt if opt > 0 else None,
        "approx_ratio_best_feasible": cov(feas) / opt if (feas and opt > 0) else None,
        "probabilities": probs,
    }


def run_standard_qaoa(edges=EDGES, p: int = 1, n_restarts: int = 6,
                      lambda_penalty: float = LAMBDA_PENALTY,
                      optimizer: str = "COBYLA", k: int = K,
                      maxiter: int = 300, seed: int = 7) -> Dict:
    cost_diag = cost_vector(edges, penalized=True, lambda_penalty=lambda_penalty, k=k)

    def build(gammas, betas):
        return build_standard_circuit(gammas, betas, cost_diag, p=p)

    best = _optimize(lambda x: _expectation(x, build, cost_diag, p),
                     p, n_restarts, optimizer, maxiter, seed)
    qc = build(best.x[:p], best.x[p:])
    probs = normalize_small_probs(statevector_probabilities(Statevector(qc).data, N))
    return _summary(edges, probs, best.x[:p], best.x[p:], best.fun, k,
                    "standard", p, optimizer)


def run_xy_qaoa(edges=EDGES, p: int = 1, n_restarts: int = 6,
                mixer_edges=None, optimizer: str = "COBYLA", k: int = K,
                maxiter: int = 400, seed: int = 7) -> Dict:
    if mixer_edges is None:
        mixer_edges = all_mixer_edges(N)
    cost_diag = cost_vector(edges, penalized=False, k=k)
    dicke = dicke_amplitudes(N, k)

    def build(gammas, betas):
        return build_xy_circuit(gammas, betas, cost_diag, mixer_edges, dicke, p=p)

    best = _optimize(lambda x: _expectation(x, build, cost_diag, p),
                     p, n_restarts, optimizer, maxiter, seed)
    qc = build(best.x[:p], best.x[p:])
    probs = normalize_small_probs(statevector_probabilities(Statevector(qc).data, N))
    return _summary(edges, probs, best.x[:p], best.x[p:], best.fun, k,
                    "xy", p, optimizer)
