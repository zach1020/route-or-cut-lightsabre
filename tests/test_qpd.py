"""Exact mathematical verification of 6-channel LO QPD identities & overhead formulas."""

import math
import pytest

from route_or_cut.qpd import (
    gate_log_cut_cost,
    gate_qpd_gamma,
    naive_post_decomp_gamma_sq,
    rxx_qpd_terms,
    ryy_qpd_terms,
    rzz_qpd_terms,
    verify_qpd_identity,
)


@pytest.mark.parametrize("gate_name", ["rzz", "rxx", "ryy"])
@pytest.mark.parametrize("theta", [0.05, 0.20, 0.25, 0.73, math.pi / 2.0, -0.41])
def test_parameterized_pauli_qpd_exact_to_machine_precision(gate_name: str, theta: float) -> None:
    err = verify_qpd_identity(gate_name, theta=theta, seed=123)
    assert err < 1e-14, f"QPD mismatch for {gate_name}({theta}): {err}"


@pytest.mark.parametrize("gate_name", ["cz", "cx"])
def test_native_clifford_qpd_exact_to_machine_precision(gate_name: str) -> None:
    err = verify_qpd_identity(gate_name, seed=99)
    assert err < 1e-14, f"QPD mismatch for {gate_name}: {err}"


def test_pre_vs_post_decomposition_ir_trap() -> None:
    """Two Rzz(0.20) bridges: 3.81x pre-decomp vs 6,561x post-CZ (1,721x trap)."""
    g = gate_qpd_gamma("rzz", [0.20])
    assert math.isclose(g, 1.0 + 2.0 * math.sin(0.20), rel_tol=1e-12)
    pre_gamma_sq = (g ** 2) ** 2
    post_gamma_sq = naive_post_decomp_gamma_sq([("rzz", [0.20]), ("rzz", [0.20])])
    assert math.isclose(pre_gamma_sq, 3.8124723369, rel_tol=1e-6)
    assert post_gamma_sq == 6561.0
    assert post_gamma_sq / pre_gamma_sq > 1700.0


def test_qpd_gamma_matches_sum_of_abs_coeffs() -> None:
    for fn in (rzz_qpd_terms, rxx_qpd_terms, ryy_qpd_terms):
        terms, gamma = fn(0.37)
        assert math.isclose(gamma, sum(abs(t.coeff) for t in terms), rel_tol=1e-12)
        assert math.isclose(gamma, 1.0 + 2.0 * abs(math.sin(0.37)), rel_tol=1e-12)
    assert math.isclose(gate_log_cut_cost("cz"), math.log(9.0), rel_tol=1e-12)
