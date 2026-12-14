"""Bridge-Angle Phase Transition Sweep on IBM FakeTorino (133q Heron r1).

Honest stress test sweeping the inter-cluster bridge rotation angle theta in
[0.10, 0.20, 0.35, 0.55, 0.85, 1.57] at a fixed realistic NISQ shot budget
(N = 4,000 shots), mapping where pre-decomposition Route-or-Cut wins via
noise-bias reduction vs. where QPD shot overhead Gamma(theta) overtakes it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from qiskit_ibm_runtime.fake_provider import FakeTorino

from route_or_cut import (
    RouteOrCutCompiler,
    build_clustered_qaoa,
    run_shot_matched_benchmark,
)
from route_or_cut.plotting import generate_angle_sweep_svg


def main() -> None:
    backend = FakeTorino()
    shot_budget = 4000
    angles = [0.10, 0.20, 0.35, 0.55, 0.85, round(math.pi / 2.0, 4)]

    print("=" * 84)
    print(f"  BRIDGE-ANGLE PHASE TRANSITION SWEEP — IBM FakeTorino (N = {shot_budget:,} shots)")
    print("=" * 84)
    print(f"{'Theta':>7} | {'Gamma':>7} | {'L3 RMSE':>8} | {'RoC RMSE':>8} | {'Speedup':>8} | {'Winner':>14}")
    print("-" * 84)

    sweep_rows = []
    for theta in angles:
        bundle = build_clustered_qaoa(p_layers=2, bridge_angle=theta)
        # Allow high gamma_max so we observe the real crossover at large theta
        compiler = RouteOrCutCompiler(backend=backend, gamma_max=100.0, seeds=(42,))
        plan = compiler.compile(bundle.circuit)

        summary = run_shot_matched_benchmark(
            plan=plan,
            observable=bundle.observable,
            backend=backend,
            shot_budgets=(shot_budget,),
            num_trials=150,
            mono_aer_shots=8000,
            island_aer_shots=4000,
            seed=2026,
            workload_name=bundle.name,
            verbose=False,
        )
        row = summary["results"][0]  # type: ignore[index]
        entry = {
            "bridge_angle": theta,
            "gamma_sq": summary["qpd_gamma_sq"],
            "mono_rmse": row["mono_rmse"],
            "mono_bias": row["mono_bias"],
            "mono_std": row["mono_std"],
            "roc_rmse": row["roc_rmse"],
            "roc_bias": row["roc_bias"],
            "roc_std": row["roc_std"],
            "rmse_speedup": row["rmse_speedup"],
            "winner": row["winner"],
        }
        sweep_rows.append(entry)
        print(
            f"{theta:>7.2f} | {float(entry['gamma_sq']):>6.2f}x | "
            f"{float(entry['mono_rmse']):>8.4f} | {float(entry['roc_rmse']):>8.4f} | "
            f"{float(entry['rmse_speedup']):>7.2f}x | {entry['winner']:>14}"
        )

    print("-" * 84)

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "angle_sweep.json"
    out_svg = out_dir / "angle_sweep.svg"

    out_json.write_text(json.dumps({"shot_budget": shot_budget, "sweep": sweep_rows}, indent=2))
    generate_angle_sweep_svg(sweep_rows, shot_budget=shot_budget, out_path=out_svg)
    print(f"Saved angle sweep JSON : {out_json}")
    print(f"Saved angle sweep SVG  : {out_svg}")


if __name__ == "__main__":
    main()
