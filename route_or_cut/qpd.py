"""Exact 6-channel Local Operations (LO) Quasiprobability Decomposition (QPD).

Supports pre-decomposition cutting of parameterized two-qubit Pauli rotations
(Rzz, Rxx, Ryy) as well as native maximally entangling gates (CZ, CX).

For Rzz(theta) = exp(-i * (theta / 2) * Z (x) Z), the exact channel identity is:
    U_{Rzz(theta)} = cos^2(theta/2) (I x I)
                   + sin^2(theta/2) (Z x Z)
                   + cos(theta/2) sin(theta/2) [
                         Rz(+pi/2) x Mz - Rz(-pi/2) x Mz
                       + Mz x Rz(+pi/2) - Mz x Rz(-pi/2)
                     ]
where Mz(rho) = P0 rho P0 - P1 rho P1 is a mid-circuit Z measurement whose
outcome bit b in {0, 1} multiplies the shot's classical observable by (-1)^b.

Its exact L1 quasiprobability norm is:
    gamma(theta) = 1 + 2 * |sin(theta)|
and the variance / shot-overhead factor is Gamma = gamma(theta)^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Operator

CUTTABLE_GATES = frozenset({"rzz", "rxx", "ryy", "cz", "cx"})


@dataclass(frozen=True)
class QpdTerm:
    """Single local-operation branch in a two-qubit gate QPD."""

    coeff: float
    op_a: str
    op_b: str

    @property
    def uses_midcircuit_a(self) -> bool:
        return self.op_a.startswith("M")

    @property
    def uses_midcircuit_b(self) -> bool:
        return self.op_b.startswith("M")


def gate_qpd_gamma(op_name: str, params: Sequence[float] = ()) -> float:
    """Return the exact pre-decomposition LO QPD 1-norm gamma(g) for a 2Q gate."""
    name = op_name.lower()
    if name in ("rzz", "rxx", "ryy"):
        if not params:
            raise ValueError(f"Gate '{name}' requires an angle parameter.")
        theta = float(params[0])
        return 1.0 + 2.0 * abs(math.sin(theta))
    if name in ("cz", "cx"):
        return 3.0
    raise ValueError(f"Unsupported gate for QPD cutting: '{op_name}'")


def gate_log_cut_cost(op_name: str, params: Sequence[float] = ()) -> float:
    """Additive log-space QPD shot-overhead cost: 2 * ln(gamma(g))."""
    return 2.0 * math.log(gate_qpd_gamma(op_name, params))


def naive_post_decomp_gamma_sq(gates: Sequence[Tuple[str, Sequence[float]]]) -> float:
    """Compare against naively lowering parameterized 2Q gates to 2x CZ before cutting.

    A single Rzz/Rxx/Ryy gate lowers to 2 native CZ/CX gates, each with gamma = 3
    (gamma^2 = 9), so cutting post-decomposition costs 9^2 = 81x shots per gate.
    """
    gamma_sq = 1.0
    for name, _ in gates:
        n = name.lower()
        if n in ("rzz", "rxx", "ryy"):
            gamma_sq *= 81.0
        elif n in ("cz", "cx"):
            gamma_sq *= 9.0
        else:
            raise ValueError(f"Unsupported gate: '{name}'")
    return gamma_sq


def rzz_qpd_terms(theta: float) -> Tuple[List[QpdTerm], float]:
    """Exact 6-channel LO QPD for Rzz(theta) = exp(-i * (theta/2) * Z (x) Z)."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    cs = c * s
    raw = [
        QpdTerm(c * c, "I", "I"),
        QpdTerm(s * s, "Z", "Z"),
        QpdTerm(+cs, "SZ", "MZ"),
        QpdTerm(-cs, "SdgZ", "MZ"),
        QpdTerm(+cs, "MZ", "SZ"),
        QpdTerm(-cs, "MZ", "SdgZ"),
    ]
    terms = [t for t in raw if abs(t.coeff) > 1e-14]
    gamma = sum(abs(t.coeff) for t in terms)
    return terms, gamma


def rxx_qpd_terms(theta: float) -> Tuple[List[QpdTerm], float]:
    """Exact 6-channel LO QPD for Rxx(theta) = (H x H) Rzz(theta) (H x H)."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    cs = c * s
    raw = [
        QpdTerm(c * c, "I", "I"),
        QpdTerm(s * s, "X", "X"),
        QpdTerm(+cs, "SX", "MX"),
        QpdTerm(-cs, "SdgX", "MX"),
        QpdTerm(+cs, "MX", "SX"),
        QpdTerm(-cs, "MX", "SdgX"),
    ]
    terms = [t for t in raw if abs(t.coeff) > 1e-14]
    gamma = sum(abs(t.coeff) for t in terms)
    return terms, gamma


def ryy_qpd_terms(theta: float) -> Tuple[List[QpdTerm], float]:
    """Exact 6-channel LO QPD for Ryy(theta) via local Y-basis conjugation."""
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    cs = c * s
    raw = [
        QpdTerm(c * c, "I", "I"),
        QpdTerm(s * s, "Y", "Y"),
        QpdTerm(+cs, "SY", "MY"),
        QpdTerm(-cs, "SdgY", "MY"),
        QpdTerm(+cs, "MY", "SY"),
        QpdTerm(-cs, "MY", "SdgY"),
    ]
    terms = [t for t in raw if abs(t.coeff) > 1e-14]
    gamma = sum(abs(t.coeff) for t in terms)
    return terms, gamma


def cz_qpd_terms() -> Tuple[List[QpdTerm], float]:
    """Exact 6-channel LO QPD for CZ = e^{i*pi/4} (Rz(pi/2) x Rz(pi/2)) Rzz(-pi/2)."""
    base, gamma = rzz_qpd_terms(-math.pi / 2.0)
    terms = [QpdTerm(t.coeff, f"{t.op_a}|postS", f"{t.op_b}|postS") for t in base]
    return terms, gamma


def cx_qpd_terms() -> Tuple[List[QpdTerm], float]:
    """Exact 6-channel LO QPD for CX = (I x H) CZ (I x H)."""
    base, gamma = rzz_qpd_terms(-math.pi / 2.0)
    terms = [QpdTerm(t.coeff, f"{t.op_a}|postS", f"H|{t.op_b}|postS|H") for t in base]
    return terms, gamma


def gate_qpd_terms(op_name: str, params: Sequence[float] = ()) -> Tuple[List[QpdTerm], float]:
    """Dispatch QPD term list and 1-norm gamma for any supported 2Q gate."""
    name = op_name.lower()
    if name == "rzz":
        return rzz_qpd_terms(float(params[0]))
    if name == "rxx":
        return rxx_qpd_terms(float(params[0]))
    if name == "ryy":
        return ryy_qpd_terms(float(params[0]))
    if name == "cz":
        return cz_qpd_terms()
    if name == "cx":
        return cx_qpd_terms()
    raise ValueError(f"Unsupported gate for QPD cutting: '{op_name}'")


def apply_qpd_op(
    qc: QuantumCircuit,
    qubit: int,
    op: str,
    cbit: int | None = None,
) -> None:
    """Emit local gate(s) or mid-circuit measurement for a QPD channel token.

    Compound tokens separated by '|' are executed left-to-right in circuit order.
    """
    if "|" in op:
        for token in op.split("|"):
            apply_qpd_op(qc, qubit, token, cbit=cbit)
        return

    if op == "I":
        return
    if op == "Z":
        qc.z(qubit)
    elif op == "X":
        qc.x(qubit)
    elif op == "Y":
        qc.y(qubit)
    elif op == "H":
        qc.h(qubit)
    elif op in ("S", "SZ", "postS"):
        qc.rz(math.pi / 2.0, qubit)
    elif op in ("Sdg", "SdgZ"):
        qc.rz(-math.pi / 2.0, qubit)
    elif op == "SX":
        qc.rx(math.pi / 2.0, qubit)
    elif op == "SdgX":
        qc.rx(-math.pi / 2.0, qubit)
    elif op == "SY":
        qc.ry(math.pi / 2.0, qubit)
    elif op == "SdgY":
        qc.ry(-math.pi / 2.0, qubit)
    elif op == "MZ":
        if cbit is None:
            raise ValueError("Mid-circuit measurement token 'MZ' requires a classical bit index.")
        qc.measure(qubit, cbit)
    elif op == "MX":
        if cbit is None:
            raise ValueError("Mid-circuit measurement token 'MX' requires a classical bit index.")
        qc.h(qubit)
        qc.measure(qubit, cbit)
        qc.h(qubit)
    elif op == "MY":
        if cbit is None:
            raise ValueError("Mid-circuit measurement token 'MY' requires a classical bit index.")
        qc.sdg(qubit)
        qc.h(qubit)
        qc.measure(qubit, cbit)
        qc.h(qubit)
        qc.s(qubit)
    else:
        raise ValueError(f"Unknown QPD local op token: '{op}'")


def _apply_local_channel_to_dm(dm: np.ndarray, qubit: int, op: str) -> np.ndarray:
    """Exact superoperator evaluation of a single-qubit QPD token on a 2-qubit density matrix."""
    if "|" in op:
        out = dm
        for token in op.split("|"):
            out = _apply_local_channel_to_dm(out, qubit, token)
        return out

    if op in ("MZ", "MX", "MY"):
        # Measure in Pauli basis B in {Z, X, Y}: M_B(rho) = P_+ rho P_+ - P_- rho P_-
        if op == "MZ":
            p0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
            p1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        elif op == "MX":
            p0 = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
            p1 = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128)
        else:  # MY
            p0 = 0.5 * np.array([[1.0, -1.0j], [1.0j, 1.0]], dtype=np.complex128)
            p1 = 0.5 * np.array([[1.0, 1.0j], [-1.0j, 1.0]], dtype=np.complex128)
        eye = np.eye(2, dtype=np.complex128)
        k0 = np.kron(eye, p0) if qubit == 0 else np.kron(p0, eye)
        k1 = np.kron(eye, p1) if qubit == 0 else np.kron(p1, eye)
        return k0 @ dm @ k0.conj().T - k1 @ dm @ k1.conj().T

    qc = QuantumCircuit(2)
    apply_qpd_op(qc, qubit, op)
    u = Operator(qc).data
    return u @ dm @ u.conj().T


def verify_qpd_identity(
    op_name: str,
    theta: float = 0.25,
    seed: int = 42,
) -> float:
    """Return max absolute entrywise error between exact gate channel and its 6-term QPD.

    Evaluated on a random 2-qubit density matrix (pure + entangled superposition).
    Machine-precision correctness yields error < 1e-15.
    """
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=4) + 1.0j * rng.normal(size=4)
    vec /= np.linalg.norm(vec)
    rho = np.outer(vec, vec.conj())

    qc_exact = QuantumCircuit(2)
    name = op_name.lower()
    if name == "rzz":
        qc_exact.rzz(theta, 0, 1)
        terms, _ = rzz_qpd_terms(theta)
    elif name == "rxx":
        qc_exact.rxx(theta, 0, 1)
        terms, _ = rxx_qpd_terms(theta)
    elif name == "ryy":
        qc_exact.ryy(theta, 0, 1)
        terms, _ = ryy_qpd_terms(theta)
    elif name == "cz":
        qc_exact.cz(0, 1)
        terms, _ = cz_qpd_terms()
    elif name == "cx":
        qc_exact.cx(0, 1)
        terms, _ = cx_qpd_terms()
    else:
        raise ValueError(f"Unsupported gate: '{op_name}'")

    exact_dm = DensityMatrix(rho).evolve(qc_exact).data
    qpd_dm = np.zeros_like(exact_dm)
    for term in terms:
        branch = _apply_local_channel_to_dm(rho, 0, term.op_a)
        branch = _apply_local_channel_to_dm(branch, 1, term.op_b)
        qpd_dm += term.coeff * branch

    return float(np.max(np.abs(exact_dm - qpd_dm)))
