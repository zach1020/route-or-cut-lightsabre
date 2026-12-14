"""Reproduce the IBM FakeTorino (133q Heron r1) Shot-Matched RMSE Benchmark.

Uses the fully automatic Mode B RouteOrCutCompiler (no hardcoded cut list) and
outputs `results/faketorino_benchmark.json` and `results/route_or_cut_rmse.svg`.
"""

from __future__ import annotations

import json
from pathlib import Path

from qiskit_ibm_runtime.fake_provider import FakeTorino

from route_or_cut import (
    RouteOrCutCompiler,
    build_clustered_qaoa,
    run_shot_matched_benchmark,
)
from route_or_cut.plotting import generate_rmse_svg


def main() -> None:
    backend = FakeTorino()
    bundle = build_clustered_qaoa(p_layers=2, bridge_angle=0.20)

    compiler = RouteOrCutCompiler(
        backend=backend,
        gamma_max=10.0,
        seeds=(42, 43, 44),
        optimization_level=3,
    )
    plan = compiler.compile(bundle.circuit)

    summary = run_shot_matched_benchmark(
        plan=plan,
        observable=bundle.observable,
        backend=backend,
        shot_budgets=(500, 1000, 2000, 4000, 10000, 25000, 64000, 200000),
        num_trials=200,
        mono_aer_shots=12000,
        island_aer_shots=6000,
        seed=2026,
        workload_name=bundle.name,
        verbose=True,
    )

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "faketorino_benchmark.json"
    out_svg = out_dir / "route_or_cut_rmse.svg"

    out_json.write_text(json.dumps(summary, indent=2))
    generate_rmse_svg(summary, out_svg)
    print(f"Saved JSON results : {out_json}")
    print(f"Saved SVG chart    : {out_svg}")


if __name__ == "__main__":
    main()
