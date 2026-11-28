from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pdg.closedloop import FlightConfig, TouchdownLimits
from pdg.montecarlo import DispersionModel
from pdg.params import Vehicle
from pdg.truth import NavErrorModel

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
DEG = 180.0 / np.pi

SCENARIO = {
    "nominal": "nominal",
    "crossrange": "cross-range divert",
    "high_tilt": "high initial tilt",
    "out_of_plane": "out-of-plane",
}
CONFIGS = [
    ("aero", "reguide", "Re-guidance + TVLQR, guidance model with aero"),
    ("aero", "oneshot", "One-shot + TVLQR, guidance model with aero"),
    ("vacuum", "reguide", "Re-guidance + TVLQR, vacuum guidance model"),
    ("vacuum", "oneshot", "One-shot + TVLQR, vacuum guidance model"),
]


def _load(results: Path, name: str):
    path = results / name
    return json.loads(path.read_text()) if path.exists() else None


def _table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---" if a == "l" else "---:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _pct(stats: dict) -> str:
    lo, hi = stats["success_rate_ci95"]
    return f"{100 * stats['success_rate']:.1f} % ({stats['successes']}/{stats['runs']}; 95 % CI {100 * lo:.1f}-{100 * hi:.1f})"


def _guidance(g: dict) -> str:
    sc = g["scenarios"]
    cfg = g["config"]
    rows = []
    for name, s in sc.items():
        bound = s["lcvx_bound"]["fuel_kg"]
        like = s["lcvx_like_for_like"]["fuel_kg"]
        rows.append(
            [
                SCENARIO[name],
                f"{s['iterations_warm']} / {s['iterations_cold']}",
                f"{s['tf_s']:.2f}",
                f"{s['fuel_kg']:.1f}",
                f"{bound:.1f}",
                f"+{100 * (s['fuel_kg'] / bound - 1):.2f} %",
                f"{like:.1f}",
                f"+{100 * (s['fuel_kg'] / like - 1):.2f} %",
            ]
        )
    t1 = _table(
        [
            "Scenario",
            "PTR iterations (3-DOF warm start / straight-line guess)",
            "$t_f$ (s)",
            "6-DOF fuel (kg)",
            "3-DOF bound (kg)",
            "gap",
            "3-DOF, same tilt limit (kg)",
            "gap",
        ],
        rows,
    )

    rows = []
    for name, s in sc.items():
        ol = s["open_loop"]
        rows.append(
            [
                SCENARIO[name],
                f"{1e3 * ol['position_m']:.2f}",
                f"{1e3 * ol['max_position_m']:.2f}",
                f"{1e3 * ol['velocity_mps']:.3f}",
                f"{ol['attitude_deg']:.1e}",
                f"{s['final_defect_scaled']:.1e}",
                f"{ol['quat_norm_err']:.1e}",
                f"{max(s['max_path_slack'], 0.0):.0e} / {max(s['max_thrust_over'], 0.0):.0e}",
            ]
        )
    t2 = _table(
        [
            "Scenario",
            "Final position error (mm)",
            "Largest position error at any node (mm)",
            "Final velocity error (mm/s)",
            "Final attitude error (deg)",
            "Multiple-shooting defect (scaled)",
            "max \\|\\|q\\| - 1\\|",
            "Largest path-constraint slack / thrust above the preferred bound (normalized)",
        ],
        rows,
    )

    k_nodes = cfg["K"]
    rows = [
        [
            SCENARIO[name],
            f"{s['lcvx_bound']['tightness']:.1e}",
            f"{s['lcvx_bound']['loose_nodes']} of {k_nodes}",
            f"{s['lcvx_like_for_like']['tightness']:.1e}",
            f"{s['lcvx_like_for_like']['loose_nodes']} of {k_nodes}",
            f"{s['lcvx_bound']['tf_s']:.2f}",
            f"{s['lcvx_bound']['n_socp']}",
        ]
        for name, s in sc.items()
    ]
    t3 = _table(
        [
            "Scenario",
            "max (Γ - \\|T\\|)/Γ, 26° cone",
            "nodes with gap > 1e-4",
            "max (Γ - \\|T\\|)/Γ, 20° cone",
            "nodes with gap > 1e-4",
            "$t_f$ (s)",
            "SOCPs in the $t_f$ search",
        ],
        rows,
    )
    n_loose = sum(
        s[key]["loose_nodes"] for s in sc.values() for key in ("lcvx_bound", "lcvx_like_for_like")
    )

    rows = []
    for name, s in sc.items():
        rows.append(
            [
                SCENARIO[name],
                f"{s['fuel_kg']:.1f}",
                f"{s['fuel_long_run_kg']:.1f}",
                f"{s['fuel_kg'] - s['fuel_long_run_kg']:+.2f}",
                f"{s['fuel_unregularized_kg']:.1f}",
                f"{100 * (s['fuel_kg'] / s['fuel_unregularized_kg'] - 1):+.2f} %",
                f"{s['fuel_cold_kg'] - s['fuel_kg']:+.2f}",
                f"{s['position_diff_cold_warm_m']:.2f}",
            ]
        )
    t4 = _table(
        [
            "Scenario",
            "Reported (kg)",
            "Run to step < 1e-5 (kg)",
            "Stopping-tolerance effect (kg)",
            "Unregularized, run long (kg)",
            "Cost of regularization",
            "Straight-line guess vs warm start (kg)",
            "Largest node position difference between those two solutions (m)",
        ],
        rows,
    )

    rows = []
    for name, s in sc.items():
        a = s["aero_model"]
        rows.append(
            [
                SCENARIO[name],
                f"{a['iterations']}",
                f"{a['tf_s']:.2f}",
                f"{a['fuel_kg']:.1f}",
                f"{a['fuel_kg'] - s['fuel_kg']:+.1f}",
                f"{1e3 * a['open_loop_position_m']:.2f}",
                f"{a['fuel_cold_kg'] - a['fuel_kg']:+.2f}",
                f"{a['position_diff_cold_warm_m']:.2f}",
            ]
        )
    t5 = _table(
        [
            "Scenario",
            "PTR iterations",
            "$t_f$ (s)",
            "Fuel with aero (kg)",
            "vs vacuum model (kg)",
            "Open-loop final position error (mm)",
            "Straight-line guess vs warm start (kg)",
            "Largest node position difference between those two solutions (m)",
        ],
        rows,
    )

    t = g["timing"]
    t6 = _table(
        ["Quantity", "Value"],
        [
            [
                "Per PTR iteration: mean / median / p95 / max",
                f"{t['per_iteration_ms']['mean']:.1f} / {t['per_iteration_ms']['p50']:.1f} / "
                f"{t['per_iteration_ms']['p95']:.1f} / {t['per_iteration_ms']['max']:.1f} ms",
            ],
            ["of which linearization + discretization (mean)", f"{t['discretize_ms']:.1f} ms"],
            [
                "of which subproblem: parameter update + Clarabel (mean)",
                f"{t['subproblem_ms']:.1f} ms",
            ],
            [
                "Full solve from the 3-DOF warm start: mean / p95 / max",
                f"{t['total_warm_ms']['mean']:.0f} / {t['total_warm_ms']['p95']:.0f} / "
                f"{t['total_warm_ms']['max']:.0f} ms",
            ],
            [
                "Full solve from a straight-line guess: mean / p95 / max",
                f"{t['total_cold_ms']['mean']:.0f} / {t['total_cold_ms']['p95']:.0f} / "
                f"{t['total_cold_ms']['max']:.0f} ms",
            ],
            ["PTR iterations timed", f"{t['iterations_timed']}"],
        ],
        "ll",
    )

    return f"""## 1. Guidance: 6-DOF SCvx against the 3-DOF baseline

`uv run pdg solve` · {cfg["K"]} nodes, first-order hold, free final time, PTR with
$w_{{vc}}$ = {cfg["w_vc"]:g}, $w_{{tr}}$ = {cfg["w_tr"]:g}. Stopping test: virtual control ≤ {cfg["eps_vc"]:g}
and largest scaled state step ≤ {cfg["eps_tr"]:g}. Tables 1-4 use the vacuum guidance model, for which
the 3-DOF fuel is a lower bound (theory.md, section 3.6).

**Table 1. Fuel and convergence.**

{t1}

The 3-DOF bound uses a 26° thrust-pointing cone (20° tilt + 6° gimbal), which is what makes
it a relaxation of the 6-DOF problem. The same-tilt-limit column uses a 20° cone and is the
like-for-like comparison: what remains is the cost of having attitude dynamics at all
(a 15°/s rate limit and finite gimbal torque when the thrust direction has to swing).

![Trajectories](figures/trajectories.png)

![Nominal solution](figures/nominal_profiles.png)

**Table 2. Open-loop verification.** The converged controls are replayed through the
continuous nonlinear dynamics (DOP853, rtol 1e-11) in one shot from the first node; errors are
propagated state minus SCvx node state.

{t2}

**Table 3. Tightness of the lossless convexification.** Relative gap between the slack Γ and
the thrust magnitude at the nodes of the optimal 3-DOF solution. Across the eight solves,
{n_loose} of {8 * k_nodes} nodes have a gap above 1e-4; they are isolated nodes at an instant
where the pointing constraint switches between active and inactive, which the theory permits
(equality holds almost everywhere, theory.md section 3.3). The relaxed optimum is a valid
lower bound regardless.

{t3}

![3-DOF baseline](figures/lcvx.png)

**Table 4. What the stopping tolerance and the regularization cost.**

{t4}

The fuel is reproducible to about a kilogram across initial guesses and stopping tolerances;
the trajectory itself is not unique to the same degree, because the cost is nearly flat along
some directions (theory.md section 7.4).

![Convergence](figures/convergence.png)

The convergence figure starts from a straight-line guess with a {g["poor_tf_guess_s"]:.0f} s final time, too short
to brake in, so that the first linearizations need virtual control; it converged in all four
scenarios ({", ".join(str(len(s["history_poor_guess"])) for s in sc.values())} iterations).

**Table 5. Guidance model with aerodynamics** (the model flown closed loop). Drag shortens the
braking; the normal force opposes lateral diverts, so the two divert scenarios cost more. The
last two columns repeat the initial-guess comparison of table 4 for this model.

{t5}

**Table 6. Solve time** (single process, {t["repeats"]} repetitions per scenario and initial
guess, guidance model with aerodynamics; Apple M5 Pro, shared with other jobs).

{t6}
"""


def _dispersion_tables() -> str:
    d = DispersionModel()
    nav = NavErrorModel()
    rows = [
        ["Initial position, each horizontal axis / vertical", f"{d.pos_lateral:g} m / {d.pos_vertical:g} m"],
        ["Initial velocity, each horizontal axis / vertical", f"{d.vel_lateral:g} m/s / {d.vel_vertical:g} m/s"],
        ["Initial attitude, each axis", f"{d.attitude * DEG:g}°"],
        ["Initial body rate, each axis", f"{d.body_rate * DEG:g}°/s"],
        ["Initial mass", f"{100 * d.mass:g} %"],
        ["Specific impulse", f"{100 * d.isp:g} %"],
        ["Thrust scale factor", f"{100 * d.thrust_scale:g} %"],
        ["Thrust misalignment, each axis", f"{d.thrust_misalign * DEG:g}°"],
        ["Engine time constant", f"uniform {d.tau_engine[0]:g}-{d.tau_engine[1]:g} s"],
        ["Principal inertias, each", f"{100 * d.inertia:g} %"],
        ["CG offset, lateral each axis / axial", f"{100 * d.cg_lateral:g} cm / {100 * d.cg_axial:g} cm"],
        ["Drag areas, axial and normal independently", f"{100 * d.drag_area:g} %"],
        ["Centre of pressure, axial", f"{d.cp_position:g} m"],
        ["Air density", f"{100 * d.density:g} %"],
        ["Steady wind, each horizontal axis", f"{d.wind:g} m/s"],
        ["Gust intensity (1σ per axis, time constant 3 s)", f"uniform {d.gust_sigma[0]:g}-{d.gust_sigma[1]:g} m/s"],
    ]  # fmt: skip
    t_disp = _table(["Dispersion", "3σ (zero-mean Gaussian unless noted)"], rows, "ll")
    rows = [
        ["Position", f"{nav.pos_bias:g} m + {100 * nav.pos_bias_per_m:g} % of altitude", f"{nav.pos_noise:g} m"],
        ["Velocity", f"{nav.vel_bias:g} m/s", f"{nav.vel_noise:g} m/s"],
        ["Attitude", f"{nav.att_bias * DEG:.2g}°", f"{nav.att_noise * DEG:.2g}°"],
        ["Body rate", f"{nav.gyro_bias * DEG:.2g}°/s", f"{nav.gyro_noise * DEG:.2g}°/s"],
        ["Mass", f"{100 * nav.mass_bias:g} %", "none"],
    ]  # fmt: skip
    t_nav = _table(
        ["Navigation error (1σ)", "Bias, fixed per run", "White noise, per sample"], rows, "lll"
    )
    return t_disp, t_nav


def _mc_row(label: str, st: dict) -> list[str]:
    return [
        label,
        _pct(st),
        f"{st['cep50_m']:.2f} / {st['cep95_m']:.2f} / {st['miss_max_m']:.2f}",
        f"{st['vertical_speed']['p50']:.2f} / {st['vertical_speed']['p99']:.2f} / {st['vertical_speed']['max']:.2f}",
        f"{st['lateral_speed']['p99']:.2f} / {st['lateral_speed']['max']:.2f}",
        f"{st['tilt']['p99'] * DEG:.2f} / {st['tilt']['max'] * DEG:.2f}",
        f"{st['angular_rate']['p99'] * DEG:.2f} / {st['angular_rate']['max'] * DEG:.2f}",
    ]  # fmt: skip


def _monte_carlo(mc: dict, stress: list | None) -> str:
    lim = TouchdownLimits()
    flight = FlightConfig()
    t_lim = _table(
        ["Touchdown criterion", "Limit"],
        [
            ["Lateral position error from the pad centre", f"{lim.lateral_position:g} m"],
            ["Vertical speed", f"{lim.vertical_speed:g} m/s"],
            ["Lateral speed", f"{lim.lateral_speed:g} m/s"],
            ["Tilt from vertical", f"{lim.tilt * DEG:g}°"],
            ["Angular rate", f"{lim.angular_rate * DEG:g}°/s"],
            ["Propellant", "mass at touchdown ≥ dry mass"],
        ],
        "ll",
    )
    t_disp, t_nav = _dispersion_tables()

    present = [(m, mode, label) for m, mode, label in CONFIGS if (m, mode) in mc]
    rows = [_mc_row(label, mc[(m, mode)]["stats"]) for m, mode, label in present]
    t_main = _table(
        [
            "Configuration",
            "Landed within all limits",
            "Miss: CEP50 / CEP95 / max (m)",
            "Vertical speed: median / p99 / max (m/s)",
            "Lateral speed: p99 / max (m/s)",
            "Tilt: p99 / max (deg)",
            "Rate: p99 / max (deg/s)",
        ],
        rows,
    )

    rows = []
    for m, mode, label in present:
        st = mc[(m, mode)]["stats"]
        rows.append(
            [
                label,
                f"{st['max_tilt']['p50'] * DEG:.1f} / {st['max_tilt']['p99'] * DEG:.1f} / {st['max_tilt']['max'] * DEG:.1f}",
                f"{st['max_rate']['p99'] * DEG:.1f} / {st['max_rate']['max'] * DEG:.1f}",
                f"{st['max_position_error']['p50']:.1f} / {st['max_position_error']['p99']:.1f}",
                f"{st['fuel_plan_mean_kg']:.0f}",
                f"{st['fuel_used_mean_kg']:.0f}",
                f"{st['fuel_excess_mean_kg']:+.0f} / {st['fuel_excess_p95_kg']:+.0f}",
            ]
        )  # fmt: skip
    t_flight = _table(
        [
            "Configuration",
            "Largest tilt in flight: median / p99 / max (deg)",
            "Largest body rate: p99 / max (deg/s)",
            "Largest position error to the active plan: median / p99 (m)",
            "Planned optimum at ignition, mean (kg)",
            "Propellant used, mean (kg)",
            "Used - planned: mean / p95 (kg)",
        ],
        rows,
    )

    rows = []
    for m, mode, label in present:
        st = mc[(m, mode)]["stats"]
        n_re = st["solves_total"] - st["runs"]
        re = st["resolve_wall_ms"]
        rows.append(
            [
                label,
                f"{st['solves_total']}",
                f"{st['solves_failed']}" + (f" ({100 * st['solves_failed'] / max(n_re, 1):.2f} % of re-solves)" if n_re else ""),
                f"{st['solve_wall_ms']['p50']:.0f} / {st['solve_wall_ms']['p99']:.0f} / {st['solve_wall_ms']['max']:.0f}",
                (f"{re['p50']:.0f} / {re['p95']:.0f} / {re['p99']:.0f} / {re['max']:.0f}" if n_re else "n/a"),
                (f"{st['resolves_over_budget']} of {n_re}" if n_re else "n/a"),
            ]
        )  # fmt: skip
    t_solve = _table(
        [
            "Configuration",
            "Solves",
            "Not converged (previous plan kept)",
            "All solves, wall: median / p99 / max (ms)",
            "In-flight re-solves, wall: median / p95 / p99 / max (ms)",
            f"Re-solves over the {1e3 * flight.compute_delay:.0f} ms budget",
        ],
        rows,
    )

    failures = []
    for m, mode, label in present:
        st = mc[(m, mode)]["stats"]
        if st["successes"] == st["runs"]:
            failures.append(f"* **{label}:** no failures in {st['runs']} runs.")
            continue
        viol = ", ".join(
            f"{k.replace('_', ' ')} ×{v}"
            for k, v in sorted(st["violations"].items(), key=lambda kv: -kv[1])
        )
        drivers = ", ".join(f"`{k}` ({v:.2f})" for k, v in st["failure_drivers"][:5])
        failures.append(
            f"* **{label}:** {st['runs'] - st['successes']} failures. Criteria violated: {viol}. "
            f"Dispersions that separate failures from successes (standardized mean difference): {drivers}."
        )  # fmt: skip
    failures = "\n".join(failures)

    head = mc.get(("aero", "reguide"))
    seed = head["stats"]["seed"] if head else "?"
    wall = f"{head['stats']['wall_time_s'] / 60:.1f}" if head else "?"

    stress_md = ""
    if stress:
        scales = sorted({s["scale"] for s in stress})
        rows = []
        for k in scales:
            row = [f"{k:g}×"]
            for mode in ("oneshot", "reguide"):
                st = next(s for s in stress if s["scale"] == k and s["mode"] == mode)
                row += [_pct(st), f"{st['cep95_m']:.2f}"]
            rows.append(row)
        t_stress = _table(
            [
                "Scale",
                "One-shot: landed within limits",
                "CEP95 (m)",
                "Re-guidance: landed within limits",
                "CEP95 (m)",
            ],
            rows,
        )
        notes = []
        for mode, name in (("oneshot", "One-shot"), ("reguide", "Re-guidance")):
            worst = max((s for s in stress if s["mode"] == mode), key=lambda s: s["scale"])
            if worst["successes"] < worst["runs"]:
                viol = ", ".join(
                    f"{k.replace('_', ' ')} ×{v}"
                    for k, v in sorted(worst["violations"].items(), key=lambda kv: -kv[1])
                )
                drivers = ", ".join(f"`{k}` ({v:.2f})" for k, v in worst["failure_drivers"][:5])
                notes.append(
                    f"* **{name} at {worst['scale']:g}×:** {worst['runs'] - worst['successes']} of {worst['runs']} failed. "
                    f"Violations: {viol}. Strongest separating dispersions: {drivers}."
                )  # fmt: skip
            else:
                notes.append(f"* **{name} at {worst['scale']:g}×:** no failures.")
        notes = "\n".join(notes)
        runs = stress[0]["runs"]
        stress_md = f"""
### 3.5 Where it breaks: stress sweep

`uv run pdg stress` · Everything guidance cannot know at ignition (vehicle, propulsion,
aerodynamic, wind and navigation dispersions, initial attitude and rate) is multiplied by a
scale factor; {runs} runs per point, guidance model with aerodynamics.

{t_stress}

![Stress sweep](figures/stress.png)

{notes}
"""

    return f"""## 2. Closed loop: one flight

`uv run pdg fly` · Nominal scenario in the truth simulation with nominal parameters (drag,
engine lag, gimbal servo, navigation noise; no wind), guidance model with aerodynamics.

![Closed loop](figures/closed_loop.png)

## 3. Monte Carlo

`uv run pdg mc` and `uv run pdg mc --model vacuum` · 1000 runs per configuration, base seed
{seed}; every run is a deterministic function of (seed, run index). The headline campaign took
{wall} min on 5 processes.

### 3.1 Touchdown criteria

A run succeeds only if it meets all of these at ground contact. They were fixed before the
first closed-loop run and not changed afterwards. They are engineering judgement for a legged
VTVL vehicle, not taken from a particular vehicle's specification.

{t_lim}

### 3.2 Dispersions

{t_disp}

{t_nav}

The navigation model is an error model, not a filter (theory.md, section 9).

### 3.3 Results

Four configurations on the same {head["stats"]["runs"] if head else 1000} dispersed cases: with and without re-guidance, and with the
guidance model either including the nominal aerodynamics or ignoring them (the truth always
has dispersed aerodynamics and wind).

**Table 7. Touchdown.**

{t_main}

![Touchdown scatter](figures/mc_scatter.png)

![Touchdown histograms](figures/mc_touchdown.png)

**Table 8. In flight, and propellant.** "Planned optimum" is the fuel of the SCvx solution
computed at ignition from the estimated state, to the 2 m gate; the constant-rate terminal
descent that follows is the main part of the difference.

{t_flight}

![Propellant and solve time](figures/mc_fuel_time.png)

![Guidance model ablation](figures/mc_guidance_model.png)

**Table 9. Solves.** Wall time is measured per solve (SCvx iterations + TVLQR synthesis) with
5 runs executing in parallel on a machine shared with other jobs. The re-plan becomes active a
fixed {1e3 * flight.compute_delay:.0f} ms after its state was sampled (theory.md, section 10).

{t_solve}

### 3.4 What drives the failures

{failures}

Reading across the four configurations:

* With a guidance model that ignores aerodynamics, the plan asks for lateral acceleration the
  vehicle cannot deliver at the planned tilt (the normal force opposes it). The tracker's
  position-loop authority is deliberately bounded (theory.md, section 8.4), so without
  re-planning the error is never recovered: misses are tens of metres. Re-planning every 2 s
  absorbs it, but the vehicle spends the flight several degrees beyond the tilt limit the
  plan was built for.
* With the nominal aerodynamics in the guidance model, what is left is the dispersion about
  nominal plus wind. The tracker alone then lands most cases; re-guidance removes the tail.
{stress_md}"""


def _envelope(results: Path) -> str:
    path = results / "envelope.npz"
    if not path.exists():
        return ""
    env = np.load(path)
    vehicle = Vehicle()
    fuel_cap = vehicle.m_wet - vehicle.m_dry
    lines = []
    for key, label in (("ground", "ground plane"), ("vertical", "vertical plane")):
        code = env[key][..., 0]
        fuel = env[key][..., 1][code == 2]
        lines.append(
            f"| {label} | {code.size} | {int((code == 2).sum())} | {int((code == 1).sum())} | "
            f"{int((code == 0).sum())} | {fuel.min():.0f}-{fuel.max():.0f} |"
        )
    table = (
        "| Slice | Grid points | 6-DOF solution found | Relaxation feasible, no 6-DOF solution found | "
        "Relaxation infeasible | Fuel over the feasible set (kg) |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(lines)
    )
    return f"""## 4. Divert envelope

`uv run pdg envelope` · Initial positions on two planes, at the nominal initial velocity and
retrograde attitude, each solved with the 6-DOF vacuum model. A point counts as feasible if
SCvx returns a trajectory with zero virtual control, zero path-constraint slack, thrust within
the preferred bounds and a nonlinear defect below 1e-5 (two attempts: 3-DOF warm start, then a
straight-line guess, 40 iterations each). Points where the 3-DOF relaxation is infeasible are infeasible for the 6-DOF problem
by construction and are not solved.

{table}

![Divert envelope](figures/envelope.png)

The outer boundary is where the {fuel_cap:.0f} kg of usable propellant runs out (the darkest
contour); it is close to circular and displaced slightly upstream of the initial velocity. The
lower boundary in the vertical plane is set by braking distance under the pad (not enough
altitude to stop {abs(float(env["v0"][2])):.0f} m/s) and further out runs above the glide-slope cone. In the
band between the two boundaries the point-mass relaxation (same thrust, 26° pointing cone, no
rotational dynamics) has a solution and SCvx found none within the limits; that is evidence,
not proof, that the 6-DOF problem is infeasible there.
"""


def _readme_block(g: dict | None, mc: dict, stress: list | None) -> str:
    lines = []
    head = mc.get(("aero", "reguide"))
    if head:
        st = head["stats"]
        lo, hi = st["success_rate_ci95"]
        re = st["resolve_wall_ms"]
        lines += [
            f"| Monte Carlo landings within all touchdown limits (re-guidance + TVLQR, 1000 dispersed runs) | **{st['successes']} / {st['runs']}** (95 % CI {100 * lo:.1f}-{100 * hi:.1f} %) |",
            f"| Touchdown miss, CEP50 / CEP95 / worst | {st['cep50_m']:.2f} m / {st['cep95_m']:.2f} m / {st['miss_max_m']:.2f} m |",
            f"| Touchdown vertical speed, median / worst (limit 2.5) | {st['vertical_speed']['p50']:.2f} / {st['vertical_speed']['max']:.2f} m/s |",
            f"| Touchdown tilt, p99 / worst (limit 5°) | {st['tilt']['p99'] * DEG:.2f}° / {st['tilt']['max'] * DEG:.2f}° |",
            f"| In-flight re-solve wall time, median / p99 / worst | {re['p50']:.0f} / {re['p99']:.0f} / {re['max']:.0f} ms ({st['resolves_over_budget']} of {st['solves_total'] - st['runs']} over the 1 s budget) |",
        ]  # fmt: skip
    base = mc.get(("aero", "oneshot"))
    if base:
        st = base["stats"]
        lines.append(
            f"| Same cases without re-guidance (one-shot + TVLQR) | {st['successes']} / {st['runs']}, CEP95 {st['cep95_m']:.2f} m |"
        )  # fmt: skip
    vac = mc.get(("vacuum", "reguide"))
    if vac and head:
        lines.append(
            "| Largest in-flight tilt, p99: guidance model with aero / vacuum (plan limit 20°) | "
            f"{head['stats']['max_tilt']['p99'] * DEG:.1f}° / {vac['stats']['max_tilt']['p99'] * DEG:.1f}° |"
        )
    if stress:
        top = max(s["scale"] for s in stress)
        a = next(s for s in stress if s["scale"] == top and s["mode"] == "reguide")
        b = next(s for s in stress if s["scale"] == top and s["mode"] == "oneshot")
        lines.append(
            f"| At {top:g}× the documented dispersions ({a['runs']} runs): re-guidance / one-shot | "
            f"{100 * a['success_rate']:.1f} % / {100 * b['success_rate']:.1f} % |"
        )
    if g:
        sc = g["scenarios"]
        gaps = [100 * (s["fuel_kg"] / s["lcvx_bound"]["fuel_kg"] - 1) for s in sc.values()]
        pos = [1e3 * s["open_loop"]["position_m"] for s in sc.values()]
        both = [s[k] for s in sc.values() for k in ("lcvx_bound", "lcvx_like_for_like")]
        tight = [b["tightness"] for b in both]
        loose = sum(b["loose_nodes"] for b in both)
        iters = [s["iterations_warm"] for s in sc.values()]
        t = g["timing"]
        lines += [
            f"| Open-loop propagation of the SCvx solution, final position error (4 scenarios) | {min(pos):.2f}-{max(pos):.2f} mm |",
            f"| 6-DOF fuel above the 3-DOF lossless-convexification bound (4 scenarios) | {min(gaps):.1f}-{max(gaps):.1f} % |",
            f"| Lossless convexification: nodes where the relaxation is not tight (gap > 1e-4), 8 solves | {loose} of {8 * g['config']['K']} (median gap {np.median(tight):.0e}) |",
            f"| PTR iterations to converge from the 3-DOF warm start | {min(iters)}-{max(iters)} |",
            f"| Solve time: per PTR iteration / full solve, mean | {t['per_iteration_ms']['mean']:.0f} ms / {t['total_warm_ms']['mean']:.0f} ms |",
        ]  # fmt: skip
    return "| Result | Measured |\n| --- | --- |\n" + "\n".join(lines)


def write(root: Path, results: Path) -> None:
    g = _load(results, "guidance.json")
    mc = {
        (m, mode): d
        for m, mode, _ in CONFIGS
        if (d := _load(results, f"mc_{m}_{mode}.json")) is not None
    }
    stress = _load(results, "stress.json")
    vehicle = Vehicle()

    parts = [
        "# Results\n",
        "Generated by `uv run pdg report` from the files in `results/`; do not edit by hand. "
        "Theory and notation: [theory.md](theory.md).\n",
        f"Vehicle: {vehicle.m_wet / 1e3:.0f} t at ignition, {vehicle.m_dry / 1e3:.0f} t dry, "
        f"{vehicle.thrust_max / 1e3:.0f} kN engine throttling {100 * vehicle.throttle_engine[0]:.0f}-100 %. "
        "Reproduce everything with `make all`.\n",
    ]
    if g:
        parts.append(_guidance(g))
    if mc:
        parts.append(_monte_carlo(mc, stress))
    parts.append(_envelope(results))
    out = root / "docs" / "results.md"
    out.write_text("\n".join(p for p in parts if p))
    print(f"wrote {out.relative_to(root)}")

    readme = root / "README.md"
    text = readme.read_text()
    if BEGIN in text and END in text:
        block = _readme_block(g, mc, stress)
        head, rest = text.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        readme.write_text(f"{head}{BEGIN}\n{block}\n{END}{tail}")
        print("updated README.md results block")
