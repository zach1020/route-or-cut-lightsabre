"""Route-or-Cut LightSABRE Compilers (Mode B Macro-Loop & Mode A Inline Micro-Loop).

Unifies hardware SWAP infidelity (F ~ exp(-sum eps)) and QPD sampling overhead
(Gamma = exp(+sum 2 ln gamma)) in the same additive log-space currency, cutting
weak pre-decomposition bridge gates so the circuit splits into disjoint low-error
heavy-hex patches.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile

from .hardware import (
    build_masked_target,
    circuit_estimated_fidelity,
    circuit_stats,
    heavy_hex_distances,
)
from .qpd import (
    CUTTABLE_GATES,
    QpdTerm,
    apply_qpd_op,
    gate_log_cut_cost,
    gate_qpd_gamma,
    gate_qpd_terms,
    naive_post_decomp_gamma_sq,
)


# ---------------------------------------------------------------------------
# Shared Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CutGateSpec:
    """Metadata for a single 2Q gate selected for pre-decomposition QPD cutting."""

    inst_index: int
    op_name: str
    params: Tuple[float, ...]
    qubit_a: int
    qubit_b: int
    island_a: int
    island_b: int
    local_a: int
    local_b: int
    gamma: float
    log_cut_cost: float
    route_pain: float


@dataclass
class IslandPlan:
    """Compiled disjoint subcircuit island routed onto its own heavy-hex patch."""

    island_id: int
    global_qubits: List[int]
    global_to_local: Dict[int, int]
    phys_qubits: List[int]
    initial_layout: List[int]
    rep_transpiled: QuantumCircuit
    stats: Dict[str, int]
    est_fidelity: float


@dataclass
class CompiledCutPlan:
    """Complete output of Mode B Route-or-Cut LightSABRE compilation."""

    source_circuit: QuantumCircuit
    backend_name: str
    gamma_max: float
    cut_gates: List[CutGateSpec]
    islands: List[IslandPlan]
    gamma_1: float
    gamma_sq: float
    naive_post_decomp_gamma_sq: float
    monolithic_transpiled: QuantumCircuit
    monolithic_phys_qubits: List[int]
    monolithic_stats: Dict[str, int]
    monolithic_est_fidelity: float
    compile_ms: float
    monolithic_compile_ms: float
    reason: str = ""

    @property
    def is_cut(self) -> bool:
        return len(self.cut_gates) > 0 and len(self.islands) >= 2

    @property
    def total_2q_gates(self) -> int:
        return sum(isl.stats["two_q"] for isl in self.islands)

    @property
    def total_cz(self) -> int:
        return sum(isl.stats["cz"] for isl in self.islands)

    @property
    def total_sx(self) -> int:
        return sum(isl.stats["sx"] for isl in self.islands)

    @property
    def max_2q_depth(self) -> int:
        return max((isl.stats["depth_2q"] for isl in self.islands), default=0)

    @property
    def combined_est_fidelity(self) -> float:
        return math.prod(isl.est_fidelity for isl in self.islands)

    def build_island_subcircuit(
        self,
        island_id: int,
        cut_choices: Sequence[QpdTerm],
    ) -> Tuple[QuantumCircuit, List[int]]:
        """Materialize the local QuantumCircuit for `island_id` given a QPD channel assignment.

        Returns:
            (local_qc, midcircuit_cbit_indices)
            Classical bits `0..k-1` store final Z-basis measurements for the island's k qubits;
            classical bits `k..` store mid-circuit QPD measurement outcomes whose parity
            multiplies each shot's classical observable value by (-1)^bit.
        """
        if len(cut_choices) != len(self.cut_gates):
            raise ValueError(
                f"Expected {len(self.cut_gates)} QPD terms, got {len(cut_choices)}."
            )
        island = self.islands[island_id]
        k = len(island.global_qubits)
        g2l = island.global_to_local
        cut_by_inst = {
            cg.inst_index: (cg, cut_choices[idx])
            for idx, cg in enumerate(self.cut_gates)
        }

        # Count mid-circuit measurements needed on this island
        mz_count = 0
        for cg, term in zip(self.cut_gates, cut_choices):
            if cg.island_a == island_id and term.uses_midcircuit_a:
                mz_count += 1
            if cg.island_b == island_id and term.uses_midcircuit_b:
                mz_count += 1

        qc = QuantumCircuit(k, k + mz_count)
        mz_cbits: List[int] = []
        next_mz = k

        for inst_idx, inst in enumerate(self.source_circuit.data):
            op = inst.operation
            if op.name in ("measure", "barrier"):
                continue

            q_indices = [self.source_circuit.find_bit(q).index for q in inst.qubits]

            if inst_idx in cut_by_inst:
                cg, term = cut_by_inst[inst_idx]
                if cg.island_a == island_id:
                    if term.uses_midcircuit_a:
                        apply_qpd_op(qc, cg.local_a, term.op_a, cbit=next_mz)
                        mz_cbits.append(next_mz)
                        next_mz += 1
                    else:
                        apply_qpd_op(qc, cg.local_a, term.op_a)
                if cg.island_b == island_id:
                    if term.uses_midcircuit_b:
                        apply_qpd_op(qc, cg.local_b, term.op_b, cbit=next_mz)
                        mz_cbits.append(next_mz)
                        next_mz += 1
                    else:
                        apply_qpd_op(qc, cg.local_b, term.op_b)
                continue

            if all(q in g2l for q in q_indices):
                local_q = [g2l[q] for q in q_indices]
                qc.append(op, local_q)

        qc.measure(range(k), range(k))
        return qc, mz_cbits


# ---------------------------------------------------------------------------
# Graph Partitioning Helpers (Stoer-Wagner Min-Cut + Fiedler Spectral Sweep)
# ---------------------------------------------------------------------------

def _strip_measurements(qc: QuantumCircuit) -> QuantumCircuit:
    clean = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        if inst.operation.name in ("measure", "barrier"):
            continue
        q_idx = [qc.find_bit(q).index for q in inst.qubits]
        clean.append(inst.operation, q_idx)
    return clean


def _with_full_measurements(qc: QuantumCircuit) -> QuantumCircuit:
    clean = _strip_measurements(qc)
    out = QuantumCircuit(clean.num_qubits, clean.num_qubits)
    for inst in clean.data:
        q_idx = [clean.find_bit(q).index for q in inst.qubits]
        out.append(inst.operation, q_idx)
    out.measure(range(clean.num_qubits), range(clean.num_qubits))
    return out


def _connected_components(nodes: Sequence[int], edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: Dict[int, Set[int]] = {u: set() for u in nodes}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)
    seen: Set[int] = set()
    comps: List[List[int]] = []
    for node in sorted(nodes):
        if node in seen:
            continue
        comp: List[int] = []
        q = deque([node])
        seen.add(node)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(sorted(comp))
    return comps


def _stoer_wagner_min_cut(
    nodes: Sequence[int],
    edge_weights: Dict[Tuple[int, int], float],
) -> Tuple[float, Set[int], Set[int]]:
    """Exact Stoer-Wagner global minimum cut on an undirected weighted graph."""
    n = len(nodes)
    if n < 2:
        return math.inf, set(nodes), set()

    node_to_idx = {u: i for i, u in enumerate(nodes)}
    adj = np.zeros((n, n), dtype=np.float64)
    for (u, v), w in edge_weights.items():
        if u in node_to_idx and v in node_to_idx:
            iu, iv = node_to_idx[u], node_to_idx[v]
            adj[iu, iv] += w
            adj[iv, iu] += w

    groups: List[Set[int]] = [{u} for u in nodes]
    active = list(range(n))
    best_weight = math.inf
    best_part_a: Set[int] = set()
    all_nodes = set(nodes)

    while len(active) > 1:
        added = [False] * len(active)
        weights = [0.0] * len(active)
        prev = -1
        last = -1
        for _ in range(len(active)):
            sel = -1
            for i in range(len(active)):
                if not added[i] and (sel == -1 or weights[i] > weights[sel]):
                    sel = i
            added[sel] = True
            prev = last
            last = sel
            for i in range(len(active)):
                if not added[i]:
                    weights[i] += adj[active[sel], active[i]]

        cut_val = weights[last]
        if cut_val < best_weight:
            best_weight = cut_val
            best_part_a = set(groups[active[last]])

        # Merge active[last] into active[prev]
        u_idx = active[prev]
        v_idx = active[last]
        groups[u_idx] |= groups[v_idx]
        for i in range(len(active)):
            w_idx = active[i]
            if w_idx != u_idx and w_idx != v_idx:
                adj[u_idx, w_idx] += adj[v_idx, w_idx]
                adj[w_idx, u_idx] = adj[u_idx, w_idx]
        active.pop(last)

    return best_weight, best_part_a, all_nodes - best_part_a


def _candidate_bipartitions(
    nodes: Sequence[int],
    edge_weights: Dict[Tuple[int, int], float],
    min_island_size: int = 2,
) -> List[Tuple[Set[int], Set[int]]]:
    """Generate high-quality candidate bipartitions via Stoer-Wagner + Fiedler spectral sweep."""
    n = len(nodes)
    if n < 2 * min_island_size:
        return []

    candidates: List[Tuple[Set[int], Set[int]]] = []
    seen_keys: Set[Tuple[int, ...]] = set()

    def add_candidate(part_a: Set[int], part_b: Set[int]) -> None:
        if len(part_a) < min_island_size or len(part_b) < min_island_size:
            return
        canon = tuple(sorted(part_a)) if min(part_a) < min(part_b) else tuple(sorted(part_b))
        if canon not in seen_keys:
            seen_keys.add(canon)
            candidates.append((set(part_a), set(part_b)))

    # 1. Global exact Stoer-Wagner min-cut
    _, sw_a, sw_b = _stoer_wagner_min_cut(nodes, edge_weights)
    add_candidate(sw_a, sw_b)

    # 2. Fiedler eigenvector sweep of the weighted graph Laplacian L = D - W
    # Weak bridges have small log-cut weight -> low conductance -> clean spectral split!
    node_to_idx = {u: i for i, u in enumerate(nodes)}
    W = np.zeros((n, n), dtype=np.float64)
    for (u, v), w in edge_weights.items():
        if u in node_to_idx and v in node_to_idx:
            iu, iv = node_to_idx[u], node_to_idx[v]
            W[iu, iv] += w
            W[iv, iu] += w

    deg = W.sum(axis=1)
    L = np.diag(deg) - W
    eigvals, eigvecs = np.linalg.eigh(L)
    if n >= 2:
        # Check the first few non-trivial eigenvectors (handles near-degenerate symmetries)
        for col in range(1, min(4, n)):
            fiedler = eigvecs[:, col]
            order = [nodes[i] for i in np.argsort(fiedler)]
            for split_idx in range(min_island_size, n - min_island_size + 1):
                add_candidate(set(order[:split_idx]), set(order[split_idx:]))

    return candidates


# ---------------------------------------------------------------------------
# Mode B: Automatic Two-Phase SWAP-Blame Cut-and-Split LightSABRE Compiler
# ---------------------------------------------------------------------------

class RouteOrCutCompiler:
    """Automatic Mode B Route-or-Cut LightSABRE Compiler for IBM heavy-hex targets.

    Workflow:
      1. Pass 1 (Blame Profiling): Routes the monolithic circuit with LightSABRE L3
         and profiles each pre-decomposition 2Q gate's routing pain + log-cut cost.
      2. Pass 2 (Budgeted Cut Selection): Uses Stoer-Wagner + Fiedler spectral sweeps
         over the log-cut-weighted interaction graph to automatically discover weak
         inter-cluster bridges within `gamma_max` (no manual cut hints required!).
      3. Pass 3 (Disjoint Patch Routing): Splits the circuit into connected islands
         and iteratively compiles each island onto physically disjoint heavy-hex patches
         via target masking.
    """

    def __init__(
        self,
        backend,
        gamma_max: float = 16.0,
        min_island_size: int = 2,
        seeds: Sequence[int] = (42, 43, 44),
        optimization_level: int = 3,
    ) -> None:
        if gamma_max < 1.0:
            raise ValueError("gamma_max must be >= 1.0")
        self.backend = backend
        self.gamma_max = float(gamma_max)
        self.min_island_size = int(min_island_size)
        self.seeds = tuple(seeds)
        self.optimization_level = int(optimization_level)
        self._hop_dist, self._noise_dist, _ = heavy_hex_distances(backend)

    def _transpile_best(
        self,
        qc: QuantumCircuit,
        target=None,
        initial_layout: Optional[Sequence[int]] = None,
    ) -> QuantumCircuit:
        """Pick the highest calibration-estimated survival fidelity seed (ties broken by 2Q count/depth)."""
        best: Optional[QuantumCircuit] = None
        best_key: Optional[Tuple[float, int, int]] = None
        for seed in self.seeds:
            kwargs = {
                "optimization_level": self.optimization_level,
                "routing_method": "sabre",
                "seed_transpiler": seed,
            }
            if target is not None:
                kwargs["target"] = target
            else:
                kwargs["backend"] = self.backend
            if initial_layout is not None:
                kwargs["initial_layout"] = list(initial_layout)
            else:
                kwargs["layout_method"] = "sabre"

            tqc = transpile(qc, **kwargs)
            fid = circuit_estimated_fidelity(tqc, self.backend)
            st = circuit_stats(tqc)
            # Minimize (-fidelity, two_q, depth_2q): strictly avoids faulty/100%-error edges
            key = (-round(fid, 6), st["two_q"], st["depth_2q"])
            if best_key is None or key < best_key:
                best = tqc
                best_key = key
        assert best is not None
        return best

    def compile(self, qc: QuantumCircuit) -> CompiledCutPlan:
        """Automatically analyze, cut (if beneficial within gamma_max), and route onto disjoint patches."""
        clean_qc = _strip_measurements(qc)
        mono_meas_qc = _with_full_measurements(clean_qc)

        # ---- Pass 1: Monolithic LightSABRE Baseline & Blame Profiling ----
        t_m0 = time.perf_counter()
        mono_t = self._transpile_best(mono_meas_qc)
        mono_ms = (time.perf_counter() - t_m0) * 1e3
        mono_stats = circuit_stats(mono_t)
        mono_fid = circuit_estimated_fidelity(mono_t, self.backend)
        mono_phys = sorted(
            {mono_t.find_bit(q).index for inst in mono_t.data for q in inst.qubits}
        )
        init_layout = list(mono_t.layout.initial_index_layout()[: clean_qc.num_qubits])

        t_r0 = time.perf_counter()
        log_budget = math.log(self.gamma_max)

        # Collect all 2Q gates and build weighted interaction graph
        all_2q_gates: List[Tuple[int, str, Tuple[float, ...], int, int, float, float]] = []
        edge_log_costs: Dict[Tuple[int, int], float] = defaultdict(float)
        edge_route_pain: Dict[Tuple[int, int], float] = defaultdict(float)
        edge_gate_indices: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        uncuttable_edges: Set[Tuple[int, int]] = set()

        for inst_idx, inst in enumerate(clean_qc.data):
            if len(inst.qubits) != 2:
                continue
            u = clean_qc.find_bit(inst.qubits[0]).index
            v = clean_qc.find_bit(inst.qubits[1]).index
            e = (min(u, v), max(u, v))
            name = inst.operation.name.lower()
            params = tuple(float(p) for p in inst.operation.params)

            pu, pv = init_layout[u], init_layout[v]
            # Routing pain: heavy-hex shortest-path SWAP infidelity + baseline distance weight
            hops = int(self._hop_dist[pu, pv])
            pain = float(self._noise_dist[pu, pv]) + 0.015 * max(0, hops - 1)

            if name in CUTTABLE_GATES:
                lc = gate_log_cut_cost(name, params)
                edge_log_costs[e] += lc
                edge_route_pain[e] += pain
                edge_gate_indices[e].append(inst_idx)
                all_2q_gates.append((inst_idx, name, params, u, v, lc, pain))
            else:
                uncuttable_edges.add(e)
                edge_log_costs[e] = 1e6  # effectively infinite cut cost

        # ---- Pass 2: Budgeted Cut Selection ----
        active_qubits = list(range(clean_qc.num_qubits))
        candidates = _candidate_bipartitions(
            active_qubits,
            edge_log_costs,
            min_island_size=self.min_island_size,
        )

        best_cut_choice: Optional[Tuple[Set[int], Set[int], List[int], float, float]] = None
        best_score = -math.inf

        for part_a, part_b in candidates:
            cut_indices: List[int] = []
            total_log_cost = 0.0
            total_pain = 0.0
            feasible = True

            for (u, v), lc in edge_log_costs.items():
                crosses = (u in part_a and v in part_b) or (u in part_b and v in part_a)
                if not crosses:
                    continue
                if (u, v) in uncuttable_edges:
                    feasible = False
                    break
                total_log_cost += lc
                total_pain += edge_route_pain[(u, v)]
                cut_indices.extend(edge_gate_indices[(u, v)])

            if not feasible or not cut_indices:
                continue
            if total_log_cost > log_budget + 1e-12:
                continue

            # Reward balanced, densely intra-connected islands with low log-overhead
            balance = (4.0 * len(part_a) * len(part_b)) / (clean_qc.num_qubits ** 2)
            intra_a = sum(
                1 for (u, v) in edge_gate_indices if u in part_a and v in part_a
            )
            intra_b = sum(
                1 for (u, v) in edge_gate_indices if u in part_b and v in part_b
            )
            modularity = (intra_a + intra_b) / max(1, len(cut_indices))
            score = (balance * (1.0 + modularity) * (1.0 + 10.0 * total_pain)) / max(
                1e-6, total_log_cost
            )

            if score > best_score:
                best_score = score
                best_cut_choice = (
                    part_a,
                    part_b,
                    sorted(cut_indices),
                    total_log_cost,
                    total_pain,
                )

        # Fallback to monolithic if no valid cut exists within gamma_max
        if best_cut_choice is None:
            compile_ms = (time.perf_counter() - t_r0) * 1e3
            single_island = IslandPlan(
                island_id=0,
                global_qubits=list(range(clean_qc.num_qubits)),
                global_to_local={q: q for q in range(clean_qc.num_qubits)},
                phys_qubits=mono_phys,
                initial_layout=init_layout,
                rep_transpiled=mono_t,
                stats=mono_stats,
                est_fidelity=mono_fid,
            )
            return CompiledCutPlan(
                source_circuit=clean_qc,
                backend_name=getattr(self.backend, "name", str(self.backend)),
                gamma_max=self.gamma_max,
                cut_gates=[],
                islands=[single_island],
                gamma_1=1.0,
                gamma_sq=1.0,
                naive_post_decomp_gamma_sq=1.0,
                monolithic_transpiled=mono_t,
                monolithic_phys_qubits=mono_phys,
                monolithic_stats=mono_stats,
                monolithic_est_fidelity=mono_fid,
                compile_ms=compile_ms,
                monolithic_compile_ms=mono_ms,
                reason="No feasible cut found within gamma_max budget; retained monolithic routing.",
            )

        # ---- Pass 3: Split Connected Components & Route onto Disjoint Patches ----
        _, _, cut_inst_indices, _, _ = best_cut_choice
        cut_set = set(cut_inst_indices)

        remaining_edges: List[Tuple[int, int]] = []
        for inst_idx, inst in enumerate(clean_qc.data):
            if len(inst.qubits) == 2 and inst_idx not in cut_set:
                u = clean_qc.find_bit(inst.qubits[0]).index
                v = clean_qc.find_bit(inst.qubits[1]).index
                remaining_edges.append((u, v))

        components = _connected_components(active_qubits, remaining_edges)
        qubit_to_island: Dict[int, int] = {}
        island_g2l: List[Dict[int, int]] = []
        for isl_id, comp in enumerate(components):
            g2l = {q: i for i, q in enumerate(comp)}
            island_g2l.append(g2l)
            for q in comp:
                qubit_to_island[q] = isl_id

        # Build CutGateSpec list
        gate_lookup = {entry[0]: entry for entry in all_2q_gates}
        cut_specs: List[CutGateSpec] = []
        for inst_idx in cut_inst_indices:
            _, name, params, u, v, lc, pain = gate_lookup[inst_idx]
            ia, ib = qubit_to_island[u], qubit_to_island[v]
            g = gate_qpd_gamma(name, params)
            cut_specs.append(
                CutGateSpec(
                    inst_index=inst_idx,
                    op_name=name,
                    params=params,
                    qubit_a=u,
                    qubit_b=v,
                    island_a=ia,
                    island_b=ib,
                    local_a=island_g2l[ia][u],
                    local_b=island_g2l[ib][v],
                    gamma=g,
                    log_cut_cost=lc,
                    route_pain=pain,
                )
            )

        gamma_1 = math.prod(c.gamma for c in cut_specs)
        gamma_sq = gamma_1 ** 2
        naive_gamma_sq = naive_post_decomp_gamma_sq(
            [(c.op_name, c.params) for c in cut_specs]
        )

        # Build representative local circuit per island (using the I x I QPD branch)
        # and route iteratively onto strictly disjoint physical heavy-hex patches.
        rep_identity_terms = [QpdTerm(1.0, "I", "I") for _ in cut_specs]
        temp_plan = CompiledCutPlan(
            source_circuit=clean_qc,
            backend_name=getattr(self.backend, "name", str(self.backend)),
            gamma_max=self.gamma_max,
            cut_gates=cut_specs,
            islands=[
                IslandPlan(
                    island_id=isl_id,
                    global_qubits=comp,
                    global_to_local=island_g2l[isl_id],
                    phys_qubits=[],
                    initial_layout=[],
                    rep_transpiled=QuantumCircuit(len(comp)),
                    stats={},
                    est_fidelity=1.0,
                )
                for isl_id, comp in enumerate(components)
            ],
            gamma_1=gamma_1,
            gamma_sq=gamma_sq,
            naive_post_decomp_gamma_sq=naive_gamma_sq,
            monolithic_transpiled=mono_t,
            monolithic_phys_qubits=mono_phys,
            monolithic_stats=mono_stats,
            monolithic_est_fidelity=mono_fid,
            compile_ms=0.0,
            monolithic_compile_ms=mono_ms,
        )

        excluded_phys: Set[int] = set()
        routed_islands: List[IslandPlan] = []
        for isl_id, comp in enumerate(components):
            rep_local_qc, _ = temp_plan.build_island_subcircuit(isl_id, rep_identity_terms)
            masked_target = (
                build_masked_target(self.backend, excluded_phys)
                if excluded_phys
                else None
            )
            rep_t = self._transpile_best(rep_local_qc, target=masked_target)
            phys = sorted(
                {rep_t.find_bit(q).index for inst in rep_t.data for q in inst.qubits}
            )
            if not set(phys).isdisjoint(excluded_phys):
                raise RuntimeError("Target masking failed to guarantee disjoint patches.")
            excluded_phys.update(phys)

            isl_layout = list(rep_t.layout.initial_index_layout()[: len(comp)])
            routed_islands.append(
                IslandPlan(
                    island_id=isl_id,
                    global_qubits=comp,
                    global_to_local=island_g2l[isl_id],
                    phys_qubits=phys,
                    initial_layout=isl_layout,
                    rep_transpiled=rep_t,
                    stats=circuit_stats(rep_t),
                    est_fidelity=circuit_estimated_fidelity(rep_t, self.backend),
                )
            )

        compile_ms = (time.perf_counter() - t_r0) * 1e3
        return CompiledCutPlan(
            source_circuit=clean_qc,
            backend_name=getattr(self.backend, "name", str(self.backend)),
            gamma_max=self.gamma_max,
            cut_gates=cut_specs,
            islands=routed_islands,
            gamma_1=gamma_1,
            gamma_sq=gamma_sq,
            naive_post_decomp_gamma_sq=naive_gamma_sq,
            monolithic_transpiled=mono_t,
            monolithic_phys_qubits=mono_phys,
            monolithic_stats=mono_stats,
            monolithic_est_fidelity=mono_fid,
            compile_ms=compile_ms,
            monolithic_compile_ms=mono_ms,
            reason=(
                f"Automatically cut {len(cut_specs)} bridge gate(s) "
                f"(Gamma={gamma_sq:.2f}x <= {self.gamma_max:.1f}x) "
                f"into {len(routed_islands)} physically disjoint heavy-hex patches."
            ),
        )


# ---------------------------------------------------------------------------
# Mode A: Inline Opportunistic Route-or-Cut LightSABRE Micro-Loop Prototype
# ---------------------------------------------------------------------------

@dataclass
class ModeAResult:
    """Diagnostics returned by the inline Mode A Route-or-Cut SABRE router."""

    swaps_inserted: int
    cuts_emitted: int
    cut_gate_indices: List[int]
    gamma_sq: float
    est_swap_log_infidelity: float
    remaining_log_budget: float
    initial_layout: List[int]


class ModeAInlineRouter:
    """Reference implementation of Mode A: inline opportunistic Route-or-Cut inside SABRE.

    Maintains Front Layer F, Extended Set E, decay weights, and a calibration-weighted
    heavy-hex distance matrix D. Whenever no gate in F is adjacent, checks whether an
    outlier bridge gate g=(u,v) in F is:
      1. Far apart on the coupling map (hop_dist >= min_cut_hops),
      2. Anti-aligned with lookahead set E (swapping u toward v worsens H_E), and
      3. High bang-for-buck: est_route_pain(g; F, E) / (2 ln gamma(g)) > threshold_tau
         within remaining log-shot budget B_rem = ln(Gamma_max).
    """

    def __init__(
        self,
        backend,
        extended_set_size: int = 20,
        extended_weight: float = 0.5,
        decay_delta: float = 0.001,
    ) -> None:
        self.backend = backend
        self.extended_set_size = extended_set_size
        self.extended_weight = extended_weight
        self.decay_delta = decay_delta
        self.hop_dist, self.noise_dist, self.adj = heavy_hex_distances(backend)

    def _select_connected_patch(self, num_qubits: int) -> List[int]:
        """Select a compact connected patch of `num_qubits` low-error heavy-hex qubits."""
        best_start = min(
            (q for q, nbrs in self.adj.items() if len(nbrs) >= 2),
            key=lambda q: sum(self.noise_dist[q, nb] for nb in self.adj[q]) / len(self.adj[q]),
        )
        patch = [best_start]
        seen = {best_start}
        queue = deque([best_start])
        while queue and len(patch) < num_qubits:
            u = queue.popleft()
            nbrs = sorted(self.adj[u], key=lambda v: self.noise_dist[u, v])
            for v in nbrs:
                if v not in seen:
                    seen.add(v)
                    patch.append(v)
                    queue.append(v)
                    if len(patch) == num_qubits:
                        break
        return patch

    def _route_single_pass(
        self,
        gates: List[Tuple[int, str, Tuple[float, ...], int, int]],
        n: int,
        initial_layout: List[int],
        gamma_max: float,
        min_cut_hops: int,
        threshold_tau: float,
        ignore_inst_indices: Optional[Set[int]] = None,
    ) -> Tuple[int, float, List[int], float, float, List[int]]:
        """Run one forward SABRE pass (optionally allowing inline Mode A cuts)."""
        ignore = ignore_inst_indices or set()
        active_gates = [g for g in gates if g[0] not in ignore]
        last_gate_on_q: Dict[int, int] = {}
        preds: Dict[int, Set[int]] = {}
        succs: Dict[int, List[int]] = defaultdict(list)

        for gid, (_, _, _, u, v) in enumerate(active_gates):
            p_set: Set[int] = set()
            for q in (u, v):
                if q in last_gate_on_q:
                    pg = last_gate_on_q[q]
                    p_set.add(pg)
                    succs[pg].append(gid)
                last_gate_on_q[q] = gid
            preds[gid] = p_set

        in_deg = {gid: len(p) for gid, p in preds.items()}
        front: List[int] = [gid for gid, d in in_deg.items() if d == 0]

        layout = list(initial_layout)
        inv_layout: Dict[int, int] = {pq: lq for lq, pq in enumerate(layout)}
        decay = {q: 1.0 for q in range(n)}

        remaining_log_budget = math.log(max(1.0, gamma_max))
        swaps_inserted = 0
        swap_log_infidelity = 0.0
        cut_inst_indices: List[int] = []
        gamma_1 = 1.0

        def advance_gate(gid: int) -> None:
            front.remove(gid)
            for s in succs[gid]:
                in_deg[s] -= 1
                if in_deg[s] == 0:
                    front.append(s)

        def build_extended_set() -> List[int]:
            ext: List[int] = []
            visited = set(front)
            q = deque(front)
            while q and len(ext) < self.extended_set_size:
                curr = q.popleft()
                for s in succs[curr]:
                    if s not in visited:
                        visited.add(s)
                        ext.append(s)
                        q.append(s)
                        if len(ext) >= self.extended_set_size:
                            break
            return ext

        max_steps = 20 * max(1, len(active_gates))
        steps = 0
        while front and steps < max_steps:
            steps += 1
            executed = True
            while executed:
                executed = False
                for gid in list(front):
                    _, _, _, u, v = active_gates[gid]
                    if self.hop_dist[layout[u], layout[v]] <= 1:
                        advance_gate(gid)
                        executed = True

            if not front:
                break

            ext = build_extended_set()

            # Inline Opportunistic QPD Cut Check (Mode A)
            if remaining_log_budget > 1e-9:
                best_cut_gid: Optional[int] = None
                best_cut_score = -math.inf
                best_cut_lc = 0.0
                best_cut_gamma = 1.0

                for gid in front:
                    _, name, params, u, v = active_gates[gid]
                    if name not in CUTTABLE_GATES:
                        continue
                    pu, pv = layout[u], layout[v]
                    hops = int(self.hop_dist[pu, pv])
                    if hops < min_cut_hops:
                        continue
                    lc = gate_log_cut_cost(name, params)
                    if lc > remaining_log_budget + 1e-12:
                        continue

                    # Check true lookahead anti-alignment: would moving u toward v worsen E?
                    he_before = sum(
                        self.noise_dist[layout[active_gates[eg][3]], layout[active_gates[eg][4]]]
                        for eg in ext
                        if u in (active_gates[eg][3], active_gates[eg][4])
                        or v in (active_gates[eg][3], active_gates[eg][4])
                    )
                    # Evaluate moving u to its neighbor closest to pv
                    closer_nbr = min(self.adj[pu], key=lambda nb: self.hop_dist[nb, pv])
                    old_u = layout[u]
                    other_lq = inv_layout.get(closer_nbr)
                    layout[u] = closer_nbr
                    if other_lq is not None:
                        layout[other_lq] = old_u
                    he_after = sum(
                        self.noise_dist[layout[active_gates[eg][3]], layout[active_gates[eg][4]]]
                        for eg in ext
                        if u in (active_gates[eg][3], active_gates[eg][4])
                        or v in (active_gates[eg][3], active_gates[eg][4])
                    )
                    layout[u] = old_u
                    if other_lq is not None:
                        layout[other_lq] = closer_nbr

                    anti_align_penalty = max(0.0, he_after - he_before)
                    # Estimate round-trip SWAP pain: bring together + anti-alignment pull-back
                    est_pain = float(self.noise_dist[pu, pv]) + anti_align_penalty
                    score = est_pain / max(1e-9, lc)
                    if score > threshold_tau and score > best_cut_score:
                        best_cut_score = score
                        best_cut_gid = gid
                        best_cut_lc = lc
                        best_cut_gamma = gate_qpd_gamma(name, params)

                if best_cut_gid is not None:
                    inst_idx = active_gates[best_cut_gid][0]
                    cut_inst_indices.append(inst_idx)
                    remaining_log_budget -= best_cut_lc
                    gamma_1 *= best_cut_gamma
                    advance_gate(best_cut_gid)
                    continue

            # Standard LightSABRE SWAP selection with decay
            cand_swaps: Set[Tuple[int, int]] = set()
            for gid in front:
                _, _, _, u, v = active_gates[gid]
                for pq in (layout[u], layout[v]):
                    for nbr in self.adj[pq]:
                        cand_swaps.add((min(pq, nbr), max(pq, nbr)))

            best_swap: Optional[Tuple[int, int]] = None
            best_h = math.inf
            for p1, p2 in cand_swaps:
                lq1 = inv_layout.get(p1)
                lq2 = inv_layout.get(p2)
                if lq1 is not None:
                    layout[lq1] = p2
                if lq2 is not None:
                    layout[lq2] = p1

                hf = sum(self.noise_dist[layout[active_gates[g][3]], layout[active_gates[g][4]]] for g in front) / len(front)
                he = (
                    sum(self.noise_dist[layout[active_gates[g][3]], layout[active_gates[g][4]]] for g in ext) / len(ext)
                    if ext
                    else 0.0
                )
                d_factor = max(
                    decay[lq1] if lq1 is not None else 1.0,
                    decay[lq2] if lq2 is not None else 1.0,
                )
                h_val = d_factor * (hf + self.extended_weight * he)

                if lq1 is not None:
                    layout[lq1] = p1
                if lq2 is not None:
                    layout[lq2] = p2

                if h_val < best_h:
                    best_h = h_val
                    best_swap = (p1, p2)

            assert best_swap is not None
            p1, p2 = best_swap
            lq1 = inv_layout.get(p1)
            lq2 = inv_layout.get(p2)
            if lq1 is not None:
                layout[lq1] = p2
                inv_layout[p2] = lq1
                decay[lq1] += self.decay_delta
            else:
                inv_layout.pop(p2, None)
            if lq2 is not None:
                layout[lq2] = p1
                inv_layout[p1] = lq2
                decay[lq2] += self.decay_delta
            else:
                inv_layout.pop(p1, None)

            swaps_inserted += 1
            swap_log_infidelity += float(self.noise_dist[p1, p2])

        return (
            swaps_inserted,
            swap_log_infidelity,
            sorted(cut_inst_indices),
            gamma_1 ** 2,
            remaining_log_budget,
            layout,
        )

    def route(
        self,
        qc: QuantumCircuit,
        gamma_max: float = 16.0,
        min_cut_hops: int = 3,
        threshold_tau: float = 0.08,
        initial_layout: Optional[Sequence[int]] = None,
    ) -> ModeAResult:
        """Run bidirectional Mode A SABRE routing with inline opportunistic QPD gate cutting."""
        clean = _strip_measurements(qc)
        n = clean.num_qubits
        gates: List[Tuple[int, str, Tuple[float, ...], int, int]] = []
        for inst_idx, inst in enumerate(clean.data):
            if len(inst.qubits) != 2:
                continue
            u = clean.find_bit(inst.qubits[0]).index
            v = clean.find_bit(inst.qubits[1]).index
            gates.append(
                (inst_idx, inst.operation.name.lower(), tuple(float(p) for p in inst.operation.params), u, v)
            )

        init_l = list(initial_layout) if initial_layout is not None else self._select_connected_patch(n)

        # Warmup bidirectional pass (0 cuts) to relax initial layout into dense local clusters
        _, _, _, _, _, end_w = self._route_single_pass(
            gates, n, init_l, gamma_max=1.0, min_cut_hops=min_cut_hops, threshold_tau=threshold_tau
        )
        _, _, _, _, _, warm_init = self._route_single_pass(
            list(reversed(gates)),
            n,
            end_w,
            gamma_max=1.0,
            min_cut_hops=min_cut_hops,
            threshold_tau=threshold_tau,
        )

        # Pass 1 (Forward with opportunistic Mode A cuts on relaxed cluster layout)
        sw1, inf1, cuts, gsq, rem_b, end_l1 = self._route_single_pass(
            gates, n, warm_init, gamma_max, min_cut_hops, threshold_tau
        )

        if not cuts:
            return ModeAResult(
                swaps_inserted=sw1,
                cuts_emitted=0,
                cut_gate_indices=[],
                gamma_sq=1.0,
                est_swap_log_infidelity=inf1,
                remaining_log_budget=rem_b,
                initial_layout=warm_init,
            )

        # Pass 2 (Reverse traversal ignoring cut gates so islands relax further)
        _, _, _, _, _, relaxed_init = self._route_single_pass(
            list(reversed(gates)),
            n,
            end_l1,
            gamma_max=1.0,
            min_cut_hops=min_cut_hops,
            threshold_tau=threshold_tau,
            ignore_inst_indices=set(cuts),
        )

        # Pass 3 (Final forward pass on relaxed layout ignoring the selected cuts)
        sw2, inf2, _, _, _, _ = self._route_single_pass(
            gates,
            n,
            relaxed_init,
            gamma_max=1.0,
            min_cut_hops=min_cut_hops,
            threshold_tau=threshold_tau,
            ignore_inst_indices=set(cuts),
        )

        if sw2 <= sw1:
            return ModeAResult(
                swaps_inserted=sw2,
                cuts_emitted=len(cuts),
                cut_gate_indices=cuts,
                gamma_sq=gsq,
                est_swap_log_infidelity=inf2,
                remaining_log_budget=rem_b,
                initial_layout=relaxed_init,
            )
        return ModeAResult(
            swaps_inserted=sw1,
            cuts_emitted=len(cuts),
            cut_gate_indices=cuts,
            gamma_sq=gsq,
            est_swap_log_infidelity=inf1,
            remaining_log_budget=rem_b,
            initial_layout=warm_init,
        )
