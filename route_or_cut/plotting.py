"""Zero-dependency publication-grade SVG chart generators for Route-or-Cut benchmarks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List


def generate_rmse_svg(summary: Dict[str, object], out_path: Path) -> None:
    """Render a crisp matte-obsidian SVG comparing Shot-Matched RMSE and Hardware Scorecard."""
    rows: List[Dict[str, object]] = summary["results"]  # type: ignore[assignment]
    W, H = 980, 440

    px0, py0, pw, ph = 72, 68, 490, 295
    xs = [float(r["shots"]) for r in rows]
    min_x, max_x = math.log10(min(xs)), math.log10(max(xs))
    all_y = [float(r["mono_rmse"]) for r in rows] + [float(r["roc_rmse"]) for r in rows]
    min_y = math.log10(max(0.005, min(all_y) * 0.72))
    max_y = math.log10(max(all_y) * 1.25)

    def sx(n: float) -> float:
        return px0 + (math.log10(n) - min_x) / max(1e-9, max_x - min_x) * pw

    def sy(v: float) -> float:
        return py0 + ph - (math.log10(max(1e-5, v)) - min_y) / max(1e-9, max_y - min_y) * ph

    mono_pts = " ".join(f"{sx(float(r['shots'])):.1f},{sy(float(r['mono_rmse'])):.1f}" for r in rows)
    roc_pts = " ".join(f"{sx(float(r['shots'])):.1f},{sy(float(r['roc_rmse'])):.1f}" for r in rows)

    y_ticks = [t for t in (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80) if min_y <= math.log10(t) <= max_y]

    grid_svg = []
    for yt in y_ticks:
        yy = sy(yt)
        grid_svg.append(
            f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" '
            f'stroke="rgba(255,255,255,0.07)" stroke-dasharray="3 4"/>'
        )
        grid_svg.append(
            f'<text x="{px0-10}" y="{yy+4:.1f}" text-anchor="end" fill="#9aa1ab" '
            f'font-size="10.5" font-family="ui-monospace,Menlo,monospace">{yt:.2f}</text>'
        )

    for r in rows:
        n_val = int(r["shots"])
        xx = sx(n_val)
        lbl = f"{n_val//1000}k" if n_val >= 1000 else str(n_val)
        grid_svg.append(
            f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" '
            f'stroke="rgba(255,255,255,0.05)"/>'
        )
        grid_svg.append(
            f'<text x="{xx:.1f}" y="{py0+ph+18}" text-anchor="middle" fill="#9aa1ab" '
            f'font-size="10.5" font-family="ui-monospace,Menlo,monospace">{lbl}</text>'
        )

    dots_svg = []
    for r in rows:
        xm, ym = sx(float(r["shots"])), sy(float(r["mono_rmse"]))
        xr, yr = sx(float(r["shots"])), sy(float(r["roc_rmse"]))
        dots_svg.append(f'<circle cx="{xm:.1f}" cy="{ym:.1f}" r="4.2" fill="#e2a93b"/>')
        dots_svg.append(f'<circle cx="{xr:.1f}" cy="{yr:.1f}" r="4.2" fill="#4cc38a"/>')

    rx0, ry0, rw = 602, 68, 348
    mono: Dict[str, object] = summary["monolithic_l3"]  # type: ignore[assignment]
    roc: Dict[str, object] = summary["route_or_cut"]  # type: ignore[assignment]
    r_10k = next((r for r in rows if int(r["shots"]) == 10000), rows[len(rows) // 2])
    r_hi = next((r for r in rows if int(r["shots"]) == 64000), rows[-1])

    mono_cz = int(mono["cz"])
    roc_cz = int(roc["total_cz"])
    mono_d2 = int(mono["depth_2q"])
    roc_d2 = int(roc["max_2q_depth"])

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#0a0b0d"/>
  <rect x="16" y="16" width="{W-32}" height="{H-32}" rx="12" fill="#0e1013" stroke="rgba(255,255,255,0.08)"/>

  <text x="36" y="46" fill="#eceef1" font-size="15" font-weight="600" font-family="Inter,system-ui,sans-serif">
    Route-or-Cut LightSABRE vs. Qiskit LightSABRE L3 — {summary['backend']}
  </text>
  <text x="{W-36}" y="46" text-anchor="end" fill="#9aa1ab" font-size="11.5" font-family="ui-monospace,Menlo,monospace">
    {summary['workload']} · Γ = {float(summary['qpd_gamma_sq']):.2f}×
  </text>

  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="#0b0d0f" stroke="rgba(255,255,255,0.08)"/>
  {''.join(grid_svg)}

  <line x1="{px0}" y1="{sy(abs(float(r_hi['mono_bias']))):.1f}" x2="{px0+pw}" y2="{sy(abs(float(r_hi['mono_bias']))):.1f}" stroke="rgba(226,169,59,0.4)" stroke-dasharray="5 4"/>
  <line x1="{px0}" y1="{sy(abs(float(r_hi['roc_bias']))):.1f}" x2="{px0+pw}" y2="{sy(abs(float(r_hi['roc_bias']))):.1f}" stroke="rgba(76,195,138,0.4)" stroke-dasharray="5 4"/>

  <polyline fill="none" stroke="#e2a93b" stroke-width="2.5" points="{mono_pts}"/>
  <polyline fill="none" stroke="#4cc38a" stroke-width="2.5" points="{roc_pts}"/>
  {''.join(dots_svg)}

  <text x="{px0 + pw/2:.1f}" y="{py0+ph+42}" text-anchor="middle" fill="#9aa1ab" font-size="11.5" font-family="Inter,system-ui,sans-serif">
    Total Shot Budget N (Fair Shot-Matched, log scale)
  </text>
  <text x="24" y="{py0 + ph/2:.1f}" text-anchor="middle" fill="#9aa1ab" font-size="11.5" font-family="Inter,system-ui,sans-serif" transform="rotate(-90 24 {py0 + ph/2:.1f})">
    Expectation-Value RMSE (lower is better)
  </text>

  <rect x="{px0+14}" y="{py0+12}" width="275" height="50" rx="8" fill="#15171b" stroke="rgba(255,255,255,0.1)"/>
  <circle cx="{px0+28}" cy="{py0+28}" r="4.5" fill="#e2a93b"/>
  <text x="{px0+40}" y="{py0+32}" fill="#eceef1" font-size="11.5" font-family="Inter,system-ui,sans-serif">Qiskit LightSABRE L3 (monolithic)</text>
  <circle cx="{px0+28}" cy="{py0+48}" r="4.5" fill="#4cc38a"/>
  <text x="{px0+40}" y="{py0+52}" fill="#eceef1" font-size="11.5" font-family="Inter,system-ui,sans-serif">Auto Route-or-Cut (disjoint patches)</text>

  <rect x="{rx0}" y="{ry0}" width="{rw}" height="295" rx="10" fill="#111316" stroke="rgba(255,255,255,0.08)"/>
  <text x="{rx0+16}" y="{ry0+28}" fill="#eceef1" font-size="13" font-weight="600" font-family="Inter,system-ui,sans-serif">
    Hardware &amp; Shot-Matched Scorecard
  </text>

  <g font-family="ui-monospace,Menlo,monospace" font-size="11.5">
    <text x="{rx0+16}" y="{ry0+58}" fill="#9aa1ab">Exact &lt;H&gt;</text>
    <text x="{rx0+rw-16}" y="{ry0+58}" text-anchor="end" fill="#5ad1e6">{float(summary['exact_expectation']):+.4f}</text>

    <line x1="{rx0+16}" y1="{ry0+70}" x2="{rx0+rw-16}" y2="{ry0+70}" stroke="rgba(255,255,255,0.08)"/>

    <text x="{rx0+16}" y="{ry0+92}" fill="#9aa1ab">Native CZ (L3 → RoC)</text>
    <text x="{rx0+rw-16}" y="{ry0+92}" text-anchor="end" fill="#eceef1">{mono_cz} → {roc_cz} ({roc_cz - mono_cz:+d})</text>

    <text x="{rx0+16}" y="{ry0+114}" fill="#9aa1ab">Max 2Q Depth</text>
    <text x="{rx0+rw-16}" y="{ry0+114}" text-anchor="end" fill="#4cc38a">{mono_d2} → {roc_d2} ({roc_d2 - mono_d2:+d})</text>

    <text x="{rx0+16}" y="{ry0+136}" fill="#9aa1ab">Est. Survival Fidelity</text>
    <text x="{rx0+rw-16}" y="{ry0+136}" text-anchor="end" fill="#4cc38a">{float(mono['est_fidelity'])*100:.2f}% → {float(roc['combined_est_fidelity'])*100:.2f}%</text>

    <line x1="{rx0+16}" y1="{ry0+150}" x2="{rx0+rw-16}" y2="{ry0+150}" stroke="rgba(255,255,255,0.08)"/>

    <text x="{rx0+16}" y="{ry0+172}" fill="#9aa1ab">QPD Overhead (Pre-Decomp)</text>
    <text x="{rx0+rw-16}" y="{ry0+172}" text-anchor="end" fill="#5ad1e6">Γ = {float(summary['qpd_gamma_sq']):.2f}×</text>

    <text x="{rx0+16}" y="{ry0+194}" fill="#9aa1ab">Naive Post-CZ Cut Cost</text>
    <text x="{rx0+rw-16}" y="{ry0+194}" text-anchor="end" fill="#f0717f">Γ = {int(summary['naive_post_cz_gamma_sq']):,}×</text>

    <line x1="{rx0+16}" y1="{ry0+208}" x2="{rx0+rw-16}" y2="{ry0+208}" stroke="rgba(255,255,255,0.08)"/>

    <text x="{rx0+16}" y="{ry0+230}" fill="#9aa1ab">RMSE @ 10k shots</text>
    <text x="{rx0+rw-16}" y="{ry0+230}" text-anchor="end" fill="#4cc38a">{float(r_10k['mono_rmse']):.3f} → {float(r_10k['roc_rmse']):.3f} ({float(r_10k['rmse_speedup']):.2f}×)</text>

    <text x="{rx0+16}" y="{ry0+252}" fill="#9aa1ab">RMSE @ 64k shots</text>
    <text x="{rx0+rw-16}" y="{ry0+252}" text-anchor="end" fill="#4cc38a">{float(r_hi['mono_rmse']):.3f} → {float(r_hi['roc_rmse']):.3f} ({float(r_hi['rmse_speedup']):.2f}×)</text>

    <text x="{rx0+16}" y="{ry0+274}" fill="#9aa1ab">Asymptotic Noise Bias</text>
    <text x="{rx0+rw-16}" y="{ry0+274}" text-anchor="end" fill="#eceef1">{abs(float(r_hi['mono_bias'])):.3f} → {abs(float(r_hi['roc_bias'])):.3f}</text>
  </g>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg)


def generate_angle_sweep_svg(sweep_rows: List[Dict[str, object]], shot_budget: int, out_path: Path) -> None:
    """Render bridge-angle theta phase transition plot showing RMSE vs theta and QPD Gamma."""
    W, H = 940, 400
    px0, py0, pw, ph = 72, 68, 560, 260
    thetas = [float(r["bridge_angle"]) for r in sweep_rows]
    min_t, max_t = min(thetas), max(thetas)
    all_rmse = [float(r["mono_rmse"]) for r in sweep_rows] + [float(r["roc_rmse"]) for r in sweep_rows]
    max_y = max(all_rmse) * 1.18

    def sx(t: float) -> float:
        return px0 + (t - min_t) / max(1e-9, max_t - min_t) * pw

    def sy(v: float) -> float:
        return py0 + ph - (v / max(1e-9, max_y)) * ph

    mono_pts = " ".join(f"{sx(float(r['bridge_angle'])):.1f},{sy(float(r['mono_rmse'])):.1f}" for r in sweep_rows)
    roc_pts = " ".join(f"{sx(float(r['bridge_angle'])):.1f},{sy(float(r['roc_rmse'])):.1f}" for r in sweep_rows)

    grid = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        val = max_y * frac
        yy = sy(val)
        grid.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="rgba(255,255,255,0.07)" stroke-dasharray="3 4"/>')
        grid.append(f'<text x="{px0-10}" y="{yy+4:.1f}" text-anchor="end" fill="#9aa1ab" font-size="10.5" font-family="ui-monospace,Menlo,monospace">{val:.2f}</text>')

    dots = []
    table_lines = []
    rx0, ry0, rw = 656, 68, 256
    for idx, r in enumerate(sweep_rows):
        th = float(r["bridge_angle"])
        xx = sx(th)
        grid.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="rgba(255,255,255,0.05)"/>')
        grid.append(f'<text x="{xx:.1f}" y="{py0+ph+18}" text-anchor="middle" fill="#9aa1ab" font-size="10.5" font-family="ui-monospace,Menlo,monospace">{th:.2f}</text>')
        dots.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["mono_rmse"])):.1f}" r="4.2" fill="#e2a93b"/>')
        dots.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["roc_rmse"])):.1f}" r="4.2" fill="#4cc38a"/>')

        ty = ry0 + 62 + idx * 30
        win_col = "#4cc38a" if r["winner"] == "ROUTE-OR-CUT" else "#e2a93b"
        table_lines.append(
            f'<text x="{rx0+14}" y="{ty}" fill="#eceef1">θ={th:.2f}</text>'
            f'<text x="{rx0+90}" y="{ty}" fill="#5ad1e6">Γ={float(r["gamma_sq"]):.1f}×</text>'
            f'<text x="{rx0+rw-14}" y="{ty}" text-anchor="end" fill="{win_col}">{float(r["rmse_speedup"]):.2f}×</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" fill="#0a0b0d"/>
  <rect x="16" y="16" width="{W-32}" height="{H-32}" rx="12" fill="#0e1013" stroke="rgba(255,255,255,0.08)"/>

  <text x="36" y="46" fill="#eceef1" font-size="15" font-weight="600" font-family="Inter,system-ui,sans-serif">
    Bias–Variance Phase Transition vs. Bridge Angle θ — IBM FakeTorino (N = {shot_budget:,} shots)
  </text>

  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="#0b0d0f" stroke="rgba(255,255,255,0.08)"/>
  {''.join(grid)}
  <polyline fill="none" stroke="#e2a93b" stroke-width="2.5" points="{mono_pts}"/>
  <polyline fill="none" stroke="#4cc38a" stroke-width="2.5" points="{roc_pts}"/>
  {''.join(dots)}

  <text x="{px0 + pw/2:.1f}" y="{py0+ph+42}" text-anchor="middle" fill="#9aa1ab" font-size="11.5" font-family="Inter,system-ui,sans-serif">
    Inter-Cluster Bridge Angle θ (radians, Rzz(θ))
  </text>
  <text x="24" y="{py0 + ph/2:.1f}" text-anchor="middle" fill="#9aa1ab" font-size="11.5" font-family="Inter,system-ui,sans-serif" transform="rotate(-90 24 {py0 + ph/2:.1f})">
    Shot-Matched RMSE @ {shot_budget:,} shots
  </text>

  <rect x="{px0+14}" y="{py0+12}" width="248" height="48" rx="8" fill="#15171b" stroke="rgba(255,255,255,0.1)"/>
  <circle cx="{px0+28}" cy="{py0+28}" r="4.5" fill="#e2a93b"/>
  <text x="{px0+40}" y="{py0+32}" fill="#eceef1" font-size="11.5" font-family="Inter,system-ui,sans-serif">Qiskit LightSABRE L3</text>
  <circle cx="{px0+28}" cy="{py0+46}" r="4.5" fill="#4cc38a"/>
  <text x="{px0+40}" y="{py0+50}" fill="#eceef1" font-size="11.5" font-family="Inter,system-ui,sans-serif">Route-or-Cut LightSABRE</text>

  <rect x="{rx0}" y="{ry0}" width="{rw}" height="{ph}" rx="10" fill="#111316" stroke="rgba(255,255,255,0.08)"/>
  <text x="{rx0+14}" y="{ry0+26}" fill="#eceef1" font-size="12.5" font-weight="600" font-family="Inter,system-ui,sans-serif">
    θ Sweep (Speedup &gt; 1 = RoC)
  </text>
  <line x1="{rx0+14}" y1="{ry0+38}" x2="{rx0+rw-14}" y2="{ry0+38}" stroke="rgba(255,255,255,0.08)"/>
  <g font-family="ui-monospace,Menlo,monospace" font-size="11.5">
    {''.join(table_lines)}
  </g>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg)
