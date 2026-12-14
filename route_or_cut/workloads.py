"""Reproducible modular NISQ benchmark workloads (Clustered QAOA & Trotterized Ising)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from qiskit import QuantumCircuit

from .executor import ZObservableTerm


@dataclass(frozen=True)
class WorkloadBundle:
    """Self-contained circuit + observable + ground-truth bridge metadata."""

    name: str
    circuit: QuantumCircuit
    observable: List[ZObservableTerm]
    expected_bridge_edges: List[Tuple[int, int]]
    cluster_qubits: List[List[int]]


def build_clustered_qaoa(
    p_layers: int = 2,
    bridge_angle: float = 0.20,
    with_measure: bool = False,
) -> WorkloadBundle:
    """12-qubit Clustered QAOA: two dense 6-qubit clusters joined by weak Rzz(theta) bridges.

    Preserves parameterized Rzz(theta) gates pre-decomposition so Route-or-Cut can
    exploit gamma(theta) = 1 + 2|sin(theta)| instead of suffering the 81x post-CZ penalty.
    """
    base_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),
        (0, 3), (1, 4), (2, 5), (0, 2),
    ]
    edges_a = list(base_edges)
    edges_b = [(u + 6, v + 6) for (u, v) in base_edges]
    bridges_all = [(1, 7), (4, 10), (2, 8), (5, 11)]
    bridges = [bridges_all[i % len(bridges_all)] for i in range(p_layers)]

    gammas_intra = [0.65, 0.50, 0.45, 0.38][:p_layers]
    betas = [0.42, 0.31, 0.27, 0.22][:p_layers]

    qc = QuantumCircuit(12, 12 if with_measure else 0)
    for q in range(12):
        qc.h(q)

    for layer in range(p_layers):
        th_in = gammas_intra[layer]
        for (u, v) in edges_a:
            qc.rzz(th_in, u, v)
        for (u, v) in edges_b:
            qc.rzz(th_in, u, v)
        bu, bv = bridges[layer]
        qc.rzz(bridge_angle, bu, bv)
        for q in range(12):
            qc.rx(2.0 * betas[layer], q)

    if with_measure:
        qc.measure(range(12), range(12))

    unique_bridges = sorted(set(bridges))
    all_edges = edges_a + edges_b + unique_bridges
    w = 1.0 / len(all_edges)
    observable: List[ZObservableTerm] = [((u, v), w) for (u, v) in all_edges]

    return WorkloadBundle(
        name=f"12q Clustered QAOA (p={p_layers}, bridge Rzz({bridge_angle:.2f}))",
        circuit=qc,
        observable=observable,
        expected_bridge_edges=unique_bridges,
        cluster_qubits=[list(range(6)), list(range(6, 12))],
    )


def build_trotter_ising_clusters(
    cluster_size: int = 4,
    steps: int = 2,
    j_intra: float = 0.55,
    j_bridge: float = 0.15,
    h_field: float = 0.40,
) -> WorkloadBundle:
    """Two weakly coupled dense transverse-field Ising clusters evolved via Trotter steps."""
    n = 2 * cluster_size
    edges_a = [(i, j) for i in range(cluster_size) for j in range(i + 1, cluster_size)]
    edges_b = [(i + cluster_size, j + cluster_size) for (i, j) in edges_a]
    bridge = (cluster_size - 1, cluster_size)

    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)

    for _ in range(steps):
        for (u, v) in edges_a + edges_b:
            qc.rzz(j_intra, u, v)
        qc.rzz(j_bridge, bridge[0], bridge[1])
        for q in range(n):
            qc.rx(h_field, q)

    all_edges = edges_a + edges_b + [bridge]
    w = 1.0 / len(all_edges)
    observable: List[ZObservableTerm] = [((u, v), w) for (u, v) in all_edges]

    return WorkloadBundle(
        name=f"{n}q Clustered Trotter Ising ({steps} steps, J_bridge={j_bridge:.2f})",
        circuit=qc,
        observable=observable,
        expected_bridge_edges=[bridge],
        cluster_qubits=[list(range(cluster_size)), list(range(cluster_size, n))],
    )
