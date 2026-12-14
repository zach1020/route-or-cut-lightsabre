"""End-to-end tests for Mode B automatic bridge detection, disjoint routing, Mode A, & QPD unbiasedness."""

import pytest
from qiskit_ibm_runtime.fake_provider import FakeTorino

from route_or_cut import (
    ModeAInlineRouter,
    RouteOrCutCompiler,
    build_clustered_qaoa,
    build_trotter_ising_clusters,
    exact_expectation,
    simulate_qpd_noiseless,
)


@pytest.fixture(scope="module")
def fake_torino() -> FakeTorino:
    return FakeTorino()


def test_mode_b_automatically_discovers_bridges_and_disjoint_patches(fake_torino: FakeTorino) -> None:
    bundle = build_clustered_qaoa(p_layers=2, bridge_angle=0.20)
    compiler = RouteOrCutCompiler(backend=fake_torino, gamma_max=10.0, seeds=(42,))
    plan = compiler.compile(bundle.circuit)

    assert plan.is_cut is True
    assert len(plan.cut_gates) == 2
    assert len(plan.islands) == 2

    # Automatic partition must recover the two 6-qubit clusters without manual hints
    island_sets = {frozenset(isl.global_qubits) for isl in plan.islands}
    expected_sets = {frozenset(c) for c in bundle.cluster_qubits}
    assert island_sets == expected_sets

    # Every cut gate must be one of the weak inter-cluster bridges
    cut_edges = {(min(cg.qubit_a, cg.qubit_b), max(cg.qubit_a, cg.qubit_b)) for cg in plan.cut_gates}
    assert cut_edges == set(bundle.expected_bridge_edges)

    # Physical patches on IBM FakeTorino must be strictly disjoint!
    phys_0 = set(plan.islands[0].phys_qubits)
    phys_1 = set(plan.islands[1].phys_qubits)
    assert len(phys_0) == 6
    assert len(phys_1) == 6
    assert phys_0.isdisjoint(phys_1)

    # Pre-decomposition overhead must stay ~3.81x (well within gamma_max=10)
    assert 3.7 < plan.gamma_sq < 3.9


def test_mode_b_respects_tight_gamma_budget_fallback(fake_torino: FakeTorino) -> None:
    bundle = build_clustered_qaoa(p_layers=2, bridge_angle=0.20)
    # 2 bridges require Gamma = 3.81x, so gamma_max = 1.5x must gracefully keep monolithic
    compiler = RouteOrCutCompiler(backend=fake_torino, gamma_max=1.5, seeds=(42,))
    plan = compiler.compile(bundle.circuit)

    assert plan.is_cut is False
    assert len(plan.cut_gates) == 0
    assert len(plan.islands) == 1
    assert plan.gamma_sq == 1.0


def test_noiseless_qpd_reconstruction_is_unbiased(fake_torino: FakeTorino) -> None:
    """Full 8-qubit Clustered Trotter Ising: noiseless QPD recombination matches exact statevector."""
    bundle = build_trotter_ising_clusters(cluster_size=4, steps=2, j_bridge=0.15)
    compiler = RouteOrCutCompiler(backend=fake_torino, gamma_max=10.0, seeds=(42,))
    plan = compiler.compile(bundle.circuit)
    assert plan.is_cut is True

    exact_val = exact_expectation(bundle.circuit, bundle.observable)
    qpd_val = simulate_qpd_noiseless(plan, bundle.observable, shots_per_subcircuit=16384, seed=42)
    assert abs(qpd_val - exact_val) < 0.015, f"Noiseless QPD {qpd_val} diverged from exact {exact_val}"


def test_mode_a_inline_router_cuts_bridges_and_reduces_swaps(fake_torino: FakeTorino) -> None:
    bundle = build_clustered_qaoa(p_layers=2, bridge_angle=0.20)
    router = ModeAInlineRouter(backend=fake_torino)

    res_no_cut = router.route(bundle.circuit, gamma_max=1.0)
    res_roc = router.route(bundle.circuit, gamma_max=10.0, min_cut_hops=3, threshold_tau=0.06)

    assert res_no_cut.cuts_emitted == 0
    assert res_roc.cuts_emitted >= 1
    assert res_roc.gamma_sq <= 10.0 + 1e-9
    assert res_roc.swaps_inserted < res_no_cut.swaps_inserted
