"""IBM heavy-hex hardware target masking, calibration noise extraction, and distance tables."""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Set, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Delay, Measure, Parameter, Reset
from qiskit.circuit.library import CZGate, ECRGate, RZGate, SXGate, XGate
from qiskit.transpiler import Target
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)


def two_qubit_gate_name(target: Target) -> str:
    """Detect the native 2Q entangling gate on an IBM Target ('cz' for Heron, 'ecr' for Eagle)."""
    for candidate in ("cz", "ecr", "cx"):
        if candidate in target.operation_names:
            return candidate
    raise ValueError(f"No supported 2Q native gate found in target: {target.operation_names}")


def build_masked_target(backend, excluded_phys: Set[int]) -> Target:
    """Clone an IBM backend Target while removing all operations touching `excluded_phys`.

    Enables Mode B Route-or-Cut to compile independent circuit islands onto strictly
    physically disjoint heavy-hex patches on the same QPU.
    """
    src: Target = backend.target
    new_target = Target(
        description=f"{getattr(backend, 'name', 'backend')} minus {len(excluded_phys)} qubits",
        num_qubits=src.num_qubits,
        dt=src.dt,
        qubit_properties=src.qubit_properties,
    )
    gate_map = {
        "rz": RZGate(Parameter("theta")),
        "sx": SXGate(),
        "x": XGate(),
        "cz": CZGate(),
        "ecr": ECRGate(),
        "measure": Measure(),
        "reset": Reset(),
        "delay": Delay(Parameter("t")),
    }
    for op_name in src.operation_names:
        if op_name not in gate_map:
            continue
        props_dict = {}
        for qargs, prop in src[op_name].items():
            if qargs is None:
                continue
            if any(q in excluded_phys for q in qargs):
                continue
            props_dict[qargs] = prop
        if props_dict:
            new_target.add_instruction(gate_map[op_name], props_dict)
    return new_target


def compact_transpiled_circuit_and_noise(
    transpiled_qc: QuantumCircuit,
    backend,
) -> Tuple[QuantumCircuit, NoiseModel, List[int]]:
    """Extract active physical qubits and authentic calibration NoiseModel from `backend.target`.

    Compacts the circuit from e.g. 133q FakeTorino down to only the active physical qubits
    while preserving exact per-qubit 1Q errors, per-edge 2Q errors, T1/T2 thermal relaxation,
    and readout assignment errors.
    """
    target: Target = backend.target
    used_phys: List[int] = sorted(
        {
            transpiled_qc.find_bit(q).index
            for inst in transpiled_qc.data
            for q in inst.qubits
        }
    )
    phys_to_compact = {pq: i for i, pq in enumerate(used_phys)}

    compact_qc = QuantumCircuit(len(used_phys), transpiled_qc.num_clbits)
    for inst in transpiled_qc.data:
        new_q = [
            compact_qc.qubits[phys_to_compact[transpiled_qc.find_bit(q).index]]
            for q in inst.qubits
        ]
        new_c = [
            compact_qc.clbits[transpiled_qc.find_bit(c).index]
            for c in inst.clbits
        ]
        compact_qc.append(inst.operation, new_q, new_c)

    noise_model = NoiseModel()

    def q_t1_t2(pq: int) -> Tuple[float, float]:
        qprops = target.qubit_properties[pq] if target.qubit_properties else None
        t1 = float(qprops.t1) if (qprops and qprops.t1) else 150e-6
        t2 = float(qprops.t2) if (qprops and qprops.t2) else 100e-6
        t2 = min(t2, 2.0 * t1)
        return t1, t2

    for gname in ("sx", "x", "id"):
        if gname not in target.operation_names:
            continue
        for pq in used_phys:
            props = target[gname].get((pq,))
            if props is None:
                continue
            err = float(props.error) if props.error is not None else 0.0
            dur = float(props.duration) if props.duration is not None else 32e-9
            t1, t2 = q_t1_t2(pq)
            q_err = thermal_relaxation_error(t1, t2, dur)
            if err > 0.0:
                p_dep = min(0.75, max(0.0, 2.0 * err))
                q_err = q_err.compose(depolarizing_error(p_dep, 1))
            noise_model.add_quantum_error(q_err, [gname], [phys_to_compact[pq]])

    g2 = two_qubit_gate_name(target)
    added_pairs = set()
    for (u, v), props in target[g2].items():
        if u in phys_to_compact and v in phys_to_compact and props is not None:
            cu, cv = phys_to_compact[u], phys_to_compact[v]
            if (cu, cv) in added_pairs:
                continue
            added_pairs.add((cu, cv))
            err = float(props.error) if props.error is not None else 0.005
            dur = float(props.duration) if props.duration is not None else 68e-9
            t1u, t2u = q_t1_t2(u)
            t1v, t2v = q_t1_t2(v)
            therm = thermal_relaxation_error(t1u, t2u, dur).tensor(
                thermal_relaxation_error(t1v, t2v, dur)
            )
            p_dep = min(0.9, max(0.0, (4.0 / 3.0) * err))
            q_err = therm.compose(depolarizing_error(p_dep, 2))
            noise_model.add_quantum_error(q_err, [g2], [cu, cv])

    if "measure" in target.operation_names:
        for pq in used_phys:
            props = target["measure"].get((pq,))
            if props is None:
                continue
            ro = float(props.error) if props.error is not None else 0.015
            ro = min(0.49, max(0.0, ro))
            noise_model.add_readout_error(
                ReadoutError([[1.0 - ro, ro], [ro, 1.0 - ro]]),
                [phys_to_compact[pq]],
            )

    return compact_qc, noise_model, used_phys


def circuit_stats(qc: QuantumCircuit) -> Dict[str, int]:
    """Compute hardware-relevant gate counts and depths for a transpiled circuit."""
    ops = qc.count_ops()
    return {
        "cz": int(ops.get("cz", 0)),
        "ecr": int(ops.get("ecr", 0)),
        "two_q": int(ops.get("cz", 0) + ops.get("ecr", 0) + ops.get("cx", 0)),
        "sx": int(ops.get("sx", 0)),
        "x": int(ops.get("x", 0)),
        "rz": int(ops.get("rz", 0)),
        "depth": int(qc.depth()),
        "depth_2q": int(qc.depth(lambda inst: len(inst.qubits) == 2)),
    }


def circuit_estimated_fidelity(qc: QuantumCircuit, backend) -> float:
    """Log-additive estimated survival fidelity F = prod(1 - eps_g) using backend calibration."""
    target: Target = backend.target
    log_f = 0.0
    for inst in qc.data:
        name = inst.operation.name
        qargs = tuple(qc.find_bit(q).index for q in inst.qubits)
        if name in ("rz", "barrier", "delay"):
            continue
        if name in target.operation_names:
            props = target[name].get(qargs)
            if props is not None and props.error is not None:
                err = min(0.99, max(0.0, float(props.error)))
                log_f += math.log(max(1e-9, 1.0 - err))
    return math.exp(log_f)


def heavy_hex_distances(backend) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[int]]]:
    """Compute all-pairs hop distances and noise-weighted SWAP log-infidelity distances.

    Returns:
        hop_dist: (N, N) integer shortest-path hop counts on the coupling graph.
        noise_dist: (N, N) float shortest-path SWAP log-infidelity costs (3 * -ln(1 - eps_2q) per hop).
        adj: undirected adjacency list of physical qubits.
    """
    target: Target = backend.target
    n = target.num_qubits
    g2 = two_qubit_gate_name(target)
    adj_weights: Dict[int, Dict[int, float]] = {q: {} for q in range(n)}

    for (u, v), props in target[g2].items():
        err = float(props.error) if (props is not None and props.error is not None) else 0.008
        err = min(0.5, max(1e-4, err))
        # One SWAP costs 3 native 2Q gates on Heron/Eagle
        swap_log_cost = -3.0 * math.log(1.0 - err)
        prev = adj_weights[u].get(v, math.inf)
        if swap_log_cost < prev:
            adj_weights[u][v] = swap_log_cost
            adj_weights[v][u] = swap_log_cost

    adj = {q: sorted(nbrs.keys()) for q, nbrs in adj_weights.items()}
    hop_dist = np.full((n, n), 999, dtype=np.int32)
    noise_dist = np.full((n, n), np.inf, dtype=np.float64)

    for src in range(n):
        hop_dist[src, src] = 0
        noise_dist[src, src] = 0.0
        # BFS for hop_dist
        queue = [src]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            du = hop_dist[src, u]
            for v in adj[u]:
                if hop_dist[src, v] > du + 1:
                    hop_dist[src, v] = du + 1
                    queue.append(v)

        # Dijkstra for noise_dist
        pq: List[Tuple[float, int]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > noise_dist[src, u] + 1e-12:
                continue
            for v, w in adj_weights[u].items():
                nd = d + w
                if nd < noise_dist[src, v]:
                    noise_dist[src, v] = nd
                    heapq.heappush(pq, (nd, v))

    return hop_dist, noise_dist, adj
