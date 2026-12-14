"""Minimal Quickstart: Automatic Mode B + Mode A Route-or-Cut LightSABRE on IBM FakeTorino."""

from qiskit_ibm_runtime.fake_provider import FakeTorino

from route_or_cut import (
    ModeAInlineRouter,
    RouteOrCutCompiler,
    build_clustered_qaoa,
    exact_expectation,
    simulate_qpd_noiseless,
)


def main() -> None:
    backend = FakeTorino()
    bundle = build_clustered_qaoa(p_layers=2, bridge_angle=0.20)

    print(f"Workload: {bundle.name}")
    print(f"Backend : {backend.name} ({backend.num_qubits}q heavy-hex)\n")

    # 1. Mode B: Automatic bridge discovery + disjoint heavy-hex patch routing
    compiler = RouteOrCutCompiler(backend=backend, gamma_max=10.0)
    plan = compiler.compile(bundle.circuit)

    print("=== Mode B: Automatic Cut-and-Split LightSABRE ===")
    print(f"Decision      : {plan.reason}")
    print(
        f"Cut gates     : "
        + ", ".join(f"{cg.op_name}({cg.params[0]:.2f}) on ({cg.qubit_a},{cg.qubit_b})" for cg in plan.cut_gates)
    )
    print(
        f"QPD overhead  : Gamma = {plan.gamma_sq:.2f}x "
        f"(vs. naive post-CZ {plan.naive_post_decomp_gamma_sq:,.0f}x)"
    )
    print(
        f"Monolithic L3 : {plan.monolithic_stats['cz']} CZ | "
        f"2Q depth {plan.monolithic_stats['depth_2q']} | "
        f"Est. Fidelity {plan.monolithic_est_fidelity*100:.2f}%"
    )
    print(
        f"Route-or-Cut  : {plan.total_cz} CZ | "
        f"Max 2Q depth {plan.max_2q_depth} | "
        f"Combined Est. Fidelity {plan.combined_est_fidelity*100:.2f}%"
    )
    for isl in plan.islands:
        print(f"  Island {isl.island_id}: logical {isl.global_qubits} -> physical {isl.phys_qubits}")

    # Verify exact unbiasedness in noiseless simulation
    exact_h = exact_expectation(bundle.circuit, bundle.observable)
    qpd_h = simulate_qpd_noiseless(plan, bundle.observable, shots_per_subcircuit=8192)
    print(f"\nExact <H> = {exact_h:+.5f} | Noiseless QPD <H> = {qpd_h:+.5f}")

    # 2. Mode A: Inline opportunistic Route-or-Cut inside SABRE micro-loop
    router = ModeAInlineRouter(backend=backend)
    base = router.route(bundle.circuit, gamma_max=1.0)
    inline = router.route(bundle.circuit, gamma_max=10.0, min_cut_hops=3, threshold_tau=0.06)
    print("\n=== Mode A: Inline Opportunistic SABRE ===")
    print(f"No cuts (Gamma=1.0x) : {base.swaps_inserted} SWAPs")
    print(
        f"Inline RoC (Gamma={inline.gamma_sq:.2f}x): {inline.swaps_inserted} SWAPs "
        f"({inline.cuts_emitted} cut(s) at inst {inline.cut_gate_indices})"
    )


if __name__ == "__main__":
    main()
