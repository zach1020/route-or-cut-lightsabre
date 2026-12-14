"""General multi-island QPD execution, exact noiseless verification, and shot-matched RMSE engine."""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from .compiler import CompiledCutPlan, _strip_measurements
from .hardware import build_masked_target, compact_transpiled_circuit_and_noise
from .qpd import QpdTerm, gate_qpd_terms

# Diagonal Pauli-Z observable: list of (qubit_tuple, weight), e.g. [((0, 1), 0.1), ((2,), -0.2)]
ZObservableTerm = Tuple[Tuple[int, ...], float]


def normalize_observable(
    terms: Sequence[Tuple[Sequence[int], float]] | Sequence[Tuple[int, int, float]],
) -> List[ZObservableTerm]:
    """Accept either ((q0, q1, ...), weight) or 2-body (u, v, weight) tuples."""
    out: List[ZObservableTerm] = []
    for item in terms:
        if len(item) == 3 and isinstance(item[0], int):
            u, v, w = item  # type: ignore[misc]
            out.append(((int(u), int(v)), float(w)))
        elif len(item) == 2:
            qs, w = item  # type: ignore[misc]
            out.append((tuple(int(q) for q in qs), float(w)))
        else:
            raise ValueError(f"Invalid observable term format: {item}")
    return out


def eval_observable_from_bitstring(bitstr: str, obs: Sequence[ZObservableTerm]) -> float:
    """Evaluate diagonal Pauli-Z observable H on a Qiskit big-endian bitstring."""
    bs = bitstr.replace(" ", "")
    n = len(bs)
    val = 0.0
    for qubits, weight in obs:
        prod = 1
        for q in qubits:
            if bs[n - 1 - q] == "1":
                prod = -prod
        val += weight * prod
    return val


def exact_expectation(qc: QuantumCircuit, observable: Sequence[ZObservableTerm]) -> float:
    """Compute exact noiseless <H> via statevector simulation."""
    obs = normalize_observable(observable)
    clean = _strip_measurements(qc)
    sv = Statevector.from_instruction(clean)
    probs = sv.probabilities_dict()
    return sum(eval_observable_from_bitstring(b, obs) * p for b, p in probs.items())


@dataclass
class IslandOutcomeDist:
    """Sampled (or exact) measurement distribution for one compiled island subcircuit."""

    probs: np.ndarray    # shape (M,), sums to 1
    z_signs: np.ndarray  # shape (M, k) in {-1, +1} for island's k local qubits
    mz_sign: np.ndarray  # shape (M,) in {-1, +1} product of mid-circuit QPD outcomes


def counts_to_island_dist(
    counts: Dict[str, int],
    num_qubits: int,
    mz_cbits: Sequence[int],
) -> IslandOutcomeDist:
    """Convert raw Qiskit counts dictionary into vectorized Z-sign & mid-circuit parity arrays."""
    total = sum(counts.values())
    m = len(counts)
    probs = np.empty(m, dtype=np.float64)
    z_signs = np.empty((m, num_qubits), dtype=np.int8)
    mz_sign = np.ones(m, dtype=np.int8)

    for i, (raw_bs, cnt) in enumerate(counts.items()):
        bs = raw_bs.replace(" ", "")
        n = len(bs)
        probs[i] = cnt / total
        for q in range(num_qubits):
            z_signs[i, q] = 1 if bs[n - 1 - q] == "0" else -1
        mp = 1
        for cb in mz_cbits:
            if bs[n - 1 - cb] == "1":
                mp = -mp
        mz_sign[i] = mp

    return IslandOutcomeDist(probs=probs, z_signs=z_signs, mz_sign=mz_sign)


def _island_local_key(plan: CompiledCutPlan, island_id: int, cfg: Sequence[QpdTerm]) -> Tuple[str, ...]:
    """Canonical deduplication key for an island's local QPD channel insertions."""
    tokens: List[str] = []
    for cg, term in zip(plan.cut_gates, cfg):
        if cg.island_a == island_id:
            tokens.append(f"a:{cg.inst_index}:{term.op_a}")
        if cg.island_b == island_id:
            tokens.append(f"b:{cg.inst_index}:{term.op_b}")
    return tuple(tokens)


def _exact_expectation_from_island_dists(
    plan: CompiledCutPlan,
    obs: Sequence[ZObservableTerm],
    all_configs: Sequence[Tuple[QpdTerm, ...]],
    config_coeffs: Sequence[float],
    island_dists: Sequence[Dict[Tuple[str, ...], IslandOutcomeDist]],
) -> float:
    """Compute exact QPD recombined <H> given per-island outcome distributions."""
    num_islands = len(plan.islands)
    q_to_island: Dict[int, Tuple[int, int]] = {}
    for isl in plan.islands:
        for gq, lq in isl.global_to_local.items():
            q_to_island[gq] = (isl.island_id, lq)

    # Pre-split each observable term by island
    obs_by_island: List[Tuple[float, Dict[int, List[int]]]] = []
    for qubits, weight in obs:
        per_isl: Dict[int, List[int]] = {}
        for q in qubits:
            iid, lq = q_to_island[q]
            per_isl.setdefault(iid, []).append(lq)
        obs_by_island.append((weight, per_isl))

    total = 0.0
    for cfg_idx, cfg in enumerate(all_configs):
        dists = [
            island_dists[iid][_island_local_key(plan, iid, cfg)]
            for iid in range(num_islands)
        ]
        # Precompute E[mz_m] per island
        e_mz = [float(np.sum(d.probs * d.mz_sign)) for d in dists]

        val_cfg = 0.0
        for weight, per_isl in obs_by_island:
            term_prod = weight
            for iid in range(num_islands):
                if iid not in per_isl:
                    term_prod *= e_mz[iid]
                else:
                    d = dists[iid]
                    z_prod = np.ones(len(d.probs), dtype=np.int8)
                    for lq in per_isl[iid]:
                        z_prod = z_prod * d.z_signs[:, lq]
                    term_prod *= float(np.sum(d.probs * d.mz_sign * z_prod))
            val_cfg += term_prod

        total += config_coeffs[cfg_idx] * val_cfg

    return total


def simulate_qpd_noiseless(
    plan: CompiledCutPlan,
    observable: Sequence[ZObservableTerm],
    shots_per_subcircuit: int = 8192,
    seed: int = 42,
) -> float:
    """Verify QPD unbiasedness in noiseless Aer simulation (including mid-circuit measurements)."""
    obs = normalize_observable(observable)
    if not plan.is_cut:
        return exact_expectation(plan.source_circuit, obs)

    per_cut = [gate_qpd_terms(cg.op_name, cg.params) for cg in plan.cut_gates]
    all_configs = list(itertools.product(*(terms for (terms, _) in per_cut)))
    config_coeffs = [math.prod(t.coeff for t in cfg) for cfg in all_configs]

    sim = AerSimulator(seed_simulator=seed)
    island_dists: List[Dict[Tuple[str, ...], IslandOutcomeDist]] = [
        {} for _ in plan.islands
    ]

    for iid, isl in enumerate(plan.islands):
        k = len(isl.global_qubits)
        for cfg in all_configs:
            key = _island_local_key(plan, iid, cfg)
            if key in island_dists[iid]:
                continue
            local_qc, mz_cbits = plan.build_island_subcircuit(iid, cfg)
            counts = sim.run(local_qc, shots=shots_per_subcircuit).result().get_counts()
            island_dists[iid][key] = counts_to_island_dist(counts, k, mz_cbits)

    return _exact_expectation_from_island_dists(
        plan, obs, all_configs, config_coeffs, island_dists
    )


def run_shot_matched_benchmark(
    plan: CompiledCutPlan,
    observable: Sequence[ZObservableTerm],
    backend,
    shot_budgets: Sequence[int] = (500, 1000, 2000, 4000, 10000, 25000, 64000, 200000),
    num_trials: int = 200,
    mono_aer_shots: int = 12000,
    island_aer_shots: int = 6000,
    seed: int = 2026,
    workload_name: str = "Clustered QAOA",
    verbose: bool = True,
) -> Dict[str, object]:
    """Run an honest shot-matched RMSE showdown between monolithic L3 and Route-or-Cut.

    Both methods spend the exact same total shot budget N. Route-or-Cut pairs 1 shot per
    island into each QPD sample and explicitly pays the full Gamma = (prod gamma_i)^2
    estimator variance penalty.
    """
    obs = normalize_observable(observable)
    t0 = time.perf_counter()
    exact_h = exact_expectation(plan.source_circuit, obs)

    if verbose:
        print("=" * 84)
        print(f"  ROUTE-OR-CUT LightSABRE vs. Qiskit LightSABRE L3  —  {plan.backend_name}")
        print("=" * 84)
        print(f"[1] Workload: {workload_name}")
        print(f"    Exact Ground-Truth <H>   = {exact_h:+.6f}  ({(time.perf_counter()-t0)*1e3:.1f} ms)")
        print(
            f"    Pre-Decomp QPD Overhead  = gamma_1={plan.gamma_1:.4f} -> "
            f"Gamma={plan.gamma_sq:.2f}x shots (naive post-decomp: {plan.naive_post_decomp_gamma_sq:,.0f}x)"
        )
        print(
            f"[2] Monolithic L3 : {plan.monolithic_stats['cz']} CZ | "
            f"{plan.monolithic_stats['sx']} SX | 2Q depth {plan.monolithic_stats['depth_2q']} | "
            f"Est. Fid {plan.monolithic_est_fidelity*100:.2f}%"
        )
        for isl in plan.islands:
            print(
                f"    Island {isl.island_id} ({len(isl.global_qubits)}Q -> phys {isl.phys_qubits}): "
                f"{isl.stats['cz']} CZ | 2Q depth {isl.stats['depth_2q']} | Est. Fid {isl.est_fidelity*100:.2f}%"
            )

    # 1. Sample authentic noisy monolithic distribution via Aer
    t_sim0 = time.perf_counter()
    mono_compact, mono_noise, _ = compact_transpiled_circuit_and_noise(
        plan.monolithic_transpiled, backend
    )
    mono_counts = (
        AerSimulator(noise_model=mono_noise, seed_simulator=42)
        .run(mono_compact, shots=mono_aer_shots)
        .result()
        .get_counts()
    )
    mono_total = sum(mono_counts.values())
    mono_vals = np.array(
        [eval_observable_from_bitstring(bs, obs) for bs in mono_counts.keys()],
        dtype=np.float64,
    )
    mono_probs = np.array(
        [cnt / mono_total for cnt in mono_counts.values()],
        dtype=np.float64,
    )
    mono_mu = float(np.sum(mono_probs * mono_vals))
    mono_se = math.sqrt(float(np.sum(mono_probs * (mono_vals - mono_mu) ** 2)) / mono_total)
    if verbose:
        print(
            f"\n[3] Authentic Aer Noisy Sampling ({plan.backend_name}):\n"
            f"    Monolithic L3 ({mono_aer_shots:,} shots, {time.perf_counter()-t_sim0:.1f}s): "
            f"<H>_noisy = {mono_mu:+.5f} +/- {mono_se:.5f} (bias = {mono_mu - exact_h:+.5f})"
        )

    # Handle case where compiler chose not to cut (monolithic fallback)
    if not plan.is_cut:
        rng = np.random.default_rng(seed)
        rows = []
        for N in shot_budgets:
            m_ests = np.empty(num_trials, dtype=np.float64)
            for tr in range(num_trials):
                draw = rng.multinomial(N, mono_probs)
                m_ests[tr] = float(np.dot(draw, mono_vals)) / N
            mb = float(m_ests.mean() - exact_h)
            ms = float(m_ests.std(ddof=1))
            mr = float(np.sqrt(np.mean((m_ests - exact_h) ** 2)))
            rows.append({
                "shots": int(N),
                "mono_mean": float(m_ests.mean()),
                "mono_bias": mb,
                "mono_std": ms,
                "mono_rmse": mr,
                "roc_mean": float(m_ests.mean()),
                "roc_bias": mb,
                "roc_std": ms,
                "roc_rmse": mr,
                "winner": "TIE (UNCUT)",
                "rmse_speedup": 1.0,
            })
        return {
            "backend": plan.backend_name,
            "workload": workload_name,
            "exact_expectation": exact_h,
            "is_cut": False,
            "reason": plan.reason,
            "qpd_gamma_1": 1.0,
            "qpd_gamma_sq": 1.0,
            "naive_post_cz_gamma_sq": 1.0,
            "monolithic_l3": {
                "phys_qubits": plan.monolithic_phys_qubits,
                **plan.monolithic_stats,
                "est_fidelity": plan.monolithic_est_fidelity,
                "noisy_mean": mono_mu,
                "noisy_se": mono_se,
            },
            "route_or_cut": {
                "num_cuts": 0,
                "islands": [
                    {
                        "island_id": isl.island_id,
                        "global_qubits": isl.global_qubits,
                        "phys_qubits": isl.phys_qubits,
                        "stats": isl.stats,
                        "est_fidelity": isl.est_fidelity,
                    }
                    for isl in plan.islands
                ],
                "total_cz": plan.total_cz,
                "max_2q_depth": plan.max_2q_depth,
                "combined_est_fidelity": plan.combined_est_fidelity,
                "noisy_mean": mono_mu,
            },
            "trials_per_budget": num_trials,
            "results": rows,
        }

    # 2. Compile & sample every deduplicated local island subcircuit on its fixed disjoint patch
    t_sim1 = time.perf_counter()
    per_cut = [gate_qpd_terms(cg.op_name, cg.params) for cg in plan.cut_gates]
    all_configs = list(itertools.product(*(terms for (terms, _) in per_cut)))
    config_coeffs = [math.prod(t.coeff for t in cfg) for cfg in all_configs]
    config_probs = np.array([abs(c) for c in config_coeffs], dtype=np.float64)
    config_probs /= config_probs.sum()
    config_signs = np.array([1.0 if c >= 0 else -1.0 for c in config_coeffs], dtype=np.float64)

    island_dists: List[Dict[Tuple[str, ...], IslandOutcomeDist]] = [
        {} for _ in plan.islands
    ]
    total_unique_circuits = 0

    for iid, isl in enumerate(plan.islands):
        other_phys = {
            pq for other in plan.islands if other.island_id != iid for pq in other.phys_qubits
        }
        masked_target = build_masked_target(backend, other_phys) if other_phys else None
        k = len(isl.global_qubits)
        sub_idx = 0

        for cfg in all_configs:
            key = _island_local_key(plan, iid, cfg)
            if key in island_dists[iid]:
                continue
            local_qc, mz_cbits = plan.build_island_subcircuit(iid, cfg)
            t_kwargs = {
                "initial_layout": isl.initial_layout,
                "optimization_level": 3,
                "routing_method": "sabre",
                "seed_transpiler": 42,
            }
            if masked_target is not None:
                t_kwargs["target"] = masked_target
            else:
                t_kwargs["backend"] = backend
            tqc = transpile(local_qc, **t_kwargs)
            compact_c, noise_m, _ = compact_transpiled_circuit_and_noise(tqc, backend)
            cnt = (
                AerSimulator(noise_model=noise_m, seed_simulator=500 + 100 * iid + sub_idx)
                .run(compact_c, shots=island_aer_shots)
                .result()
                .get_counts()
            )
            island_dists[iid][key] = counts_to_island_dist(cnt, k, mz_cbits)
            sub_idx += 1
            total_unique_circuits += 1

    roc_exact_mu = _exact_expectation_from_island_dists(
        plan, obs, all_configs, config_coeffs, island_dists
    )
    if verbose:
        print(
            f"    Route-or-Cut  ({total_unique_circuits} unique island circuits x {island_aer_shots:,} shots, "
            f"{time.perf_counter()-t_sim1:.1f}s): <H>_noisy = {roc_exact_mu:+.5f} "
            f"(bias = {roc_exact_mu - exact_h:+.5f})"
        )

    # Precompute observable island mapping for fast vectorized Monte Carlo
    q_to_island: Dict[int, Tuple[int, int]] = {}
    for isl in plan.islands:
        for gq, lq in isl.global_to_local.items():
            q_to_island[gq] = (isl.island_id, lq)
    obs_mapped = [
        (weight, [(q_to_island[q][0], q_to_island[q][1]) for q in qubits])
        for qubits, weight in obs
    ]
    cfg_keys = [
        [_island_local_key(plan, iid, cfg) for iid in range(len(plan.islands))]
        for cfg in all_configs
    ]

    # 3. Fair Shot-Matched Monte Carlo Showdown
    rng = np.random.default_rng(seed)
    results = []

    if verbose:
        print(f"\n[4] Shot-Matched Monte Carlo Showdown ({num_trials} trials per shot budget N):")
        print("-" * 84)
        print(
            f"{'Shots N':>9} | {'L3 RMSE':>8} {'(Bias / Std)':>17} | "
            f"{'RoC RMSE':>8} {'(Bias / Std)':>17} | {'Winner':>16}"
        )
        print("-" * 84)

    for N in shot_budgets:
        N_int = int(N)
        mono_ests = np.empty(num_trials, dtype=np.float64)
        roc_ests = np.empty(num_trials, dtype=np.float64)

        for tr in range(num_trials):
            m_draw = rng.multinomial(N_int, mono_probs)
            mono_ests[tr] = float(np.dot(m_draw, mono_vals)) / N_int

            alloc = rng.multinomial(N_int, config_probs)
            acc = 0.0
            for cfg_idx, m_shots in enumerate(alloc):
                m_int = int(m_shots)
                if m_int == 0:
                    continue
                keys = cfg_keys[cfg_idx]
                dists = [island_dists[iid][keys[iid]] for iid in range(len(plan.islands))]
                draws = [rng.choice(len(d.probs), size=m_int, p=d.probs) for d in dists]

                mz_prod = np.ones(m_int, dtype=np.float64)
                for iid, d in enumerate(dists):
                    mz_prod *= d.mz_sign[draws[iid]]

                val = np.zeros(m_int, dtype=np.float64)
                for weight, pairs in obs_mapped:
                    term_v = np.full(m_int, weight, dtype=np.float64)
                    for iid, lq in pairs:
                        term_v *= dists[iid].z_signs[draws[iid], lq]
                    val += term_v

                signed = (config_signs[cfg_idx] * plan.gamma_1) * mz_prod * val
                acc += float(signed.sum())
            roc_ests[tr] = acc / N_int

        mono_bias = float(mono_ests.mean() - exact_h)
        mono_std = float(mono_ests.std(ddof=1))
        mono_rmse = float(np.sqrt(np.mean((mono_ests - exact_h) ** 2)))

        roc_bias = float(roc_ests.mean() - exact_h)
        roc_std = float(roc_ests.std(ddof=1))
        roc_rmse = float(np.sqrt(np.mean((roc_ests - exact_h) ** 2)))

        winner = "ROUTE-OR-CUT" if roc_rmse < mono_rmse else "QISKIT L3"
        ratio = mono_rmse / max(1e-12, roc_rmse)

        results.append({
            "shots": N_int,
            "mono_mean": float(mono_ests.mean()),
            "mono_bias": mono_bias,
            "mono_std": mono_std,
            "mono_rmse": mono_rmse,
            "roc_mean": float(roc_ests.mean()),
            "roc_bias": roc_bias,
            "roc_std": roc_std,
            "roc_rmse": roc_rmse,
            "winner": winner,
            "rmse_speedup": ratio,
        })
        if verbose:
            print(
                f"{N_int:>9,d} | {mono_rmse:>8.4f} ({mono_bias:+.3f} / {mono_std:.3f}) | "
                f"{roc_rmse:>8.4f} ({roc_bias:+.3f} / {roc_std:.3f}) | "
                f"{winner} ({ratio:.2f}x)"
            )

    if verbose:
        print("-" * 84)

    return {
        "backend": plan.backend_name,
        "workload": workload_name,
        "exact_expectation": exact_h,
        "is_cut": True,
        "reason": plan.reason,
        "qpd_gamma_1": plan.gamma_1,
        "qpd_gamma_sq": plan.gamma_sq,
        "naive_post_cz_gamma_sq": int(round(plan.naive_post_decomp_gamma_sq)),
        "cut_gates": [
            {
                "inst_index": cg.inst_index,
                "op_name": cg.op_name,
                "params": list(cg.params),
                "qubits": [cg.qubit_a, cg.qubit_b],
                "islands": [cg.island_a, cg.island_b],
                "gamma": cg.gamma,
            }
            for cg in plan.cut_gates
        ],
        "monolithic_l3": {
            "phys_qubits": plan.monolithic_phys_qubits,
            **plan.monolithic_stats,
            "est_fidelity": plan.monolithic_est_fidelity,
            "noisy_mean": mono_mu,
            "noisy_se": mono_se,
        },
        "route_or_cut": {
            "num_cuts": len(plan.cut_gates),
            "islands": [
                {
                    "island_id": isl.island_id,
                    "global_qubits": isl.global_qubits,
                    "phys_qubits": isl.phys_qubits,
                    "stats": isl.stats,
                    "est_fidelity": isl.est_fidelity,
                }
                for isl in plan.islands
            ],
            "total_cz": plan.total_cz,
            "total_sx": plan.total_sx,
            "max_2q_depth": plan.max_2q_depth,
            "combined_est_fidelity": plan.combined_est_fidelity,
            "noisy_mean": roc_exact_mu,
        },
        "trials_per_budget": num_trials,
        "results": results,
    }
