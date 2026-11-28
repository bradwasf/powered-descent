from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
DESCRIPTION = """Command-line entry point: `uv run pdg <command>`.

Every number and figure in README.md and docs/results.md is produced by one of these
commands; `make all` runs them in order.
"""


def _dump(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o: object) -> object:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    path.write_text(json.dumps(data, indent=1, default=default))
    print(f"wrote {path.relative_to(ROOT)}")


def cmd_solve(args: argparse.Namespace) -> None:
    from pdg.params import Vehicle
    from pdg.study import guidance_study

    out, arrays = guidance_study(Vehicle(), repeats=args.repeats)
    _dump(RESULTS / "guidance.json", out)
    np.savez_compressed(RESULTS / "guidance_trajectories.npz", **arrays)
    print(
        f"{'scenario':14s} {'iters':>5s} {'fuel kg':>9s} {'3-DOF bound':>11s} {'with aero':>9s} "
        f"{'tf s':>6s} {'open-loop pos err m':>20s}"
    )
    for name, s in out["scenarios"].items():
        print(
            f"{name:14s} {s['iterations_warm']:5d} {s['fuel_kg']:9.1f} "
            f"{s['lcvx_bound']['fuel_kg']:11.1f} {s['aero_model']['fuel_kg']:9.1f} "
            f"{s['tf_s']:6.2f} {s['open_loop']['position_m']:20.2e}"
        )
    t = out["timing"]
    print(
        f"per PTR iteration: {t['per_iteration_ms']['mean']:.1f} ms mean "
        f"(discretize {t['discretize_ms']:.1f}, subproblem {t['subproblem_ms']:.1f}, "
        f"of which Clarabel {t['cone_solver_ms']:.1f}); "
        f"total {t['total_warm_ms']['mean']:.0f} ms warm / {t['total_cold_ms']['mean']:.0f} ms cold"
    )


def cmd_fly(args: argparse.Namespace) -> None:
    from pdg.closedloop import FlightConfig, Guidance, fly
    from pdg.params import Vehicle
    from pdg.scenarios import scenarios
    from pdg.truth import Environment

    vehicle = Vehicle(aero_in_guidance=args.model == "aero")
    env = Environment.ideal() if args.ideal else Environment()
    log = fly(
        Guidance(vehicle),
        env,
        scenarios(vehicle)[args.scenario],
        np.random.default_rng(args.seed),
        FlightConfig(reguide=not args.oneshot),
    )
    td = log.touchdown
    print(f"outcome: {log.outcome}, success: {log.success}, violations: {list(log.violations)}")
    print(
        f"touchdown t = {td['time']:.2f} s | miss {td['lateral_position']:.2f} m | "
        f"vz {td['vertical_speed']:.2f} m/s | v_lat {td['lateral_speed']:.2f} m/s | "
        f"tilt {np.rad2deg(td['tilt']):.2f} deg | rate {np.rad2deg(td['angular_rate']):.2f} deg/s"
    )
    for s in log.solves:
        print(
            f"  solve at t = {s.t_start:5.1f} s: {s.iterations:2d} iterations, "
            f"converged = {s.converged}, {1e3 * s.wall_time:.0f} ms"
        )


def cmd_mc(args: argparse.Namespace) -> None:
    from pdg import montecarlo
    from pdg.closedloop import FlightConfig
    from pdg.params import Vehicle

    vehicle = Vehicle(aero_in_guidance=args.model == "aero")
    modes = ["reguide", "oneshot"] if args.mode == "both" else [args.mode]
    for mode in modes:
        flight = FlightConfig(reguide=mode == "reguide")
        mc = montecarlo.MonteCarloConfig(runs=args.runs, seed=args.seed, workers=args.workers)
        t0 = time.perf_counter()
        print(
            f"Monte Carlo: {args.runs} runs, guidance model = {args.model}, mode = {mode}, "
            f"seed = {args.seed}"
        )
        rows = montecarlo.run(vehicle, mc, flight)
        stats = montecarlo.statistics(rows, flight)
        stats["wall_time_s"] = time.perf_counter() - t0
        stats["seed"] = args.seed
        stats["failure_drivers"] = montecarlo.failure_drivers(rows)[:10]
        stats["dispersions_3sigma"] = dict(montecarlo.dispersion_table(mc.dispersions))
        stats["guidance_model"] = args.model
        _dump(RESULTS / f"mc_{args.model}_{mode}.json", {"stats": stats, "rows": rows})
        lo, hi = stats["success_rate_ci95"]
        print(
            f"  success {stats['successes']}/{stats['runs']} = {100 * stats['success_rate']:.2f} % "
            f"(95 % CI {100 * lo:.2f}-{100 * hi:.2f} %), CEP50 {stats['cep50_m']:.2f} m, "
            f"CEP95 {stats['cep95_m']:.2f} m, violations {stats['violations']}"
        )


def cmd_stress(args: argparse.Namespace) -> None:
    from pdg.params import Vehicle
    from pdg.study import stress_study

    out = stress_study(Vehicle(), args.scales, args.runs, args.workers, args.seed)
    _dump(RESULTS / "stress.json", out)


def cmd_envelope(args: argparse.Namespace) -> None:
    from pdg.params import Vehicle
    from pdg.study import envelope_study

    t0 = time.perf_counter()
    out = envelope_study(Vehicle(), workers=args.workers, density=args.density)
    np.savez_compressed(RESULTS / "envelope.npz", **out)
    n = out["ground"][..., 0].size + out["vertical"][..., 0].size
    print(f"wrote results/envelope.npz ({n} solves in {time.perf_counter() - t0:.0f} s)")


def cmd_plots(_: argparse.Namespace) -> None:
    from pdg import plots

    plots.make_all(RESULTS, FIGURES)


def cmd_report(_: argparse.Namespace) -> None:
    from pdg import report

    report.write(ROOT, RESULTS)


def cmd_viewer_data(args: argparse.Namespace) -> None:
    from pdg import export

    export.write(RESULTS, ROOT / "viewer" / "src" / "flights.json", seed=args.seed)


def main() -> None:
    warnings.filterwarnings("ignore", message="Solution may be inaccurate")
    parser = argparse.ArgumentParser(prog="pdg", description=DESCRIPTION)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "solve", help="Tier 1: guidance scenarios, 3-DOF baseline, verification, timing"
    )
    p.add_argument("--repeats", type=int, default=20, help="timing repetitions per scenario")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("fly", help="one closed-loop landing in the truth simulation")
    p.add_argument("--scenario", default="nominal")
    p.add_argument("--oneshot", action="store_true", help="no re-guidance")
    p.add_argument("--ideal", action="store_true", help="truth = vacuum guidance model")
    p.add_argument("--model", choices=["aero", "vacuum"], default="aero", help="guidance model")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_fly)

    p = sub.add_parser("mc", help="Monte Carlo campaign")
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--mode", choices=["both", "reguide", "oneshot"], default="both")
    p.add_argument(
        "--model",
        choices=["aero", "vacuum"],
        default="aero",
        help="guidance model: with nominal aerodynamics, or vacuum",
    )
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--workers", type=int, default=5)
    p.set_defaults(func=cmd_mc)

    p = sub.add_parser("stress", help="success rate vs scale of the unmodelled dispersions")
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0])
    p.add_argument("--runs", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=5)
    p.set_defaults(func=cmd_stress)

    p = sub.add_parser("envelope", help="divert envelope sweep")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--density", type=int, default=1, help="grid refinement factor")
    p.set_defaults(func=cmd_envelope)

    sub.add_parser("plots", help="regenerate every figure from results/").set_defaults(
        func=cmd_plots
    )
    sub.add_parser(
        "report", help="regenerate docs/results.md and the README results block"
    ).set_defaults(func=cmd_report)

    p = sub.add_parser("viewer-data", help="export flights for the 3-D viewer")
    p.add_argument("--seed", type=int, default=2024)
    p.set_defaults(func=cmd_viewer_data)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
