from __future__ import annotations

import os
import warnings
from dataclasses import asdict, replace
from multiprocessing import get_context

import numpy as np
from numpy.typing import NDArray

from pdg import montecarlo, quat
from pdg.closedloop import FlightConfig
from pdg.lcvx import LcvxSolver, warm_start
from pdg.params import Vehicle, make_state
from pdg.scenarios import NOMINAL, retrograde, scenarios
from pdg.scvx import IterationLog, SCvxResult, SCvxSolver
from pdg.verify import propagate_open_loop

Array = NDArray[np.floating]

POOR_TF_GUESS = 15.0


def _history(res: SCvxResult) -> list[dict]:
    return [asdict(h) for h in res.history]


def _timing(history: list[IterationLog]) -> dict[str, float]:
    return {
        "discretize_ms": 1e3 * float(np.mean([h.t_discretize for h in history])),
        "subproblem_ms": 1e3 * float(np.mean([h.t_solve for h in history])),
        "cone_solver_ms": 1e3 * float(np.mean([h.t_solver for h in history])),
    }


def guidance_study(vehicle: Vehicle, repeats: int = 20) -> tuple[dict, dict[str, Array]]:
    vacuum = vehicle.with_(aero_in_guidance=False)
    solver = SCvxSolver(vacuum)
    solver_aero = SCvxSolver(vehicle.with_(aero_in_guidance=True))
    K = solver.cfg.K
    lcvx_bound = LcvxSolver(vacuum, K)
    lcvx_like = LcvxSolver(vacuum, K, pointing_max=vacuum.tilt_max)
    long_run = SCvxSolver(vacuum, replace(solver.cfg, eps_tr=1e-5, max_iter=80))
    unregularized = SCvxSolver(vacuum, replace(solver.cfg, w_gimbal=0.0, eps_tr=1e-5, max_iter=80))

    out: dict = {"config": asdict(solver.cfg), "poor_tf_guess_s": POOR_TF_GUESS, "scenarios": {}}
    arrays: dict[str, Array] = {}
    all_iters: list[IterationLog] = []
    totals_warm: list[float] = []
    totals_cold: list[float] = []
    for name, x0 in scenarios(vehicle).items():
        sol_b = lcvx_bound.solve(x0)
        sol_l = lcvx_like.solve(x0)
        guess = warm_start(sol_b, x0, vacuum)
        warm = solver.solve(x0, guess=guess)
        cold = solver.solve(x0)
        poor = solver.solve(x0, tf_guess=POOR_TF_GUESS)
        check = propagate_open_loop(warm.trajectory, vacuum)
        aero = solver_aero.solve(x0, guess=guess)
        aero_cold = solver_aero.solve(x0)
        check_aero = propagate_open_loop(aero.trajectory, solver_aero.vehicle)
        asym = long_run.solve(x0, guess=guess)
        unreg = unregularized.solve(x0, guess=guess)
        for _ in range(repeats):
            rw = solver_aero.solve(x0, guess=guess)
            rc = solver_aero.solve(x0)
            all_iters += rw.history + rc.history
            totals_warm.append(rw.solve_time)
            totals_cold.append(rc.solve_time)

        traj = warm.trajectory
        thrust = np.linalg.norm(traj.U[:, :3], axis=1)
        out["scenarios"][name] = {
            "x0": x0.tolist(),
            "converged": warm.converged,
            "iterations_warm": warm.iterations,
            "iterations_cold": cold.iterations,
            "converged_cold": cold.converged,
            "fuel_kg": traj.fuel,
            "fuel_cold_kg": cold.trajectory.fuel,
            "position_diff_cold_warm_m": float(
                np.linalg.norm(cold.trajectory.X[:, 1:4] - traj.X[:, 1:4], axis=1).max()
            ),
            "fuel_long_run_kg": asym.trajectory.fuel,
            "iterations_long_run": asym.iterations,
            "fuel_unregularized_kg": unreg.trajectory.fuel,
            "tf_s": traj.tf,
            "final_defect_scaled": warm.final_defect,
            "max_path_slack": warm.history[-1].path_slack,
            "max_thrust_over": warm.history[-1].thrust_over,
            "throttle_range": [
                float(thrust.min() / vehicle.thrust_max),
                float(thrust.max() / vehicle.thrust_max),
            ],
            "max_tilt_deg": float(np.rad2deg(quat.tilt_angle(traj.X[1:, 7:11]).max())),
            "max_rate_dps": float(np.rad2deg(np.linalg.norm(traj.X[1:, 11:14], axis=1).max())),
            "open_loop": {
                **check.final,
                "max_position_m": float(check.pos_err.max()),
                "quat_norm_err": check.quat_norm_err,
            },
            "aero_model": {
                "converged": aero.converged,
                "iterations": aero.iterations,
                "fuel_kg": aero.trajectory.fuel,
                "fuel_cold_kg": aero_cold.trajectory.fuel,
                "converged_cold": aero_cold.converged,
                "position_diff_cold_warm_m": float(
                    np.linalg.norm(
                        aero_cold.trajectory.X[:, 1:4] - aero.trajectory.X[:, 1:4], axis=1
                    ).max()
                ),
                "tf_s": aero.trajectory.tf,
                "max_path_slack": aero.history[-1].path_slack,
                "open_loop_position_m": check_aero.final["position_m"],
                "open_loop_max_position_m": float(check_aero.pos_err.max()),
            },
            "lcvx_bound": {
                "pointing_deg": float(np.rad2deg(lcvx_bound.pointing_max)),
                "fuel_kg": sol_b.fuel,
                "tf_s": sol_b.tf,
                "tightness": sol_b.tightness,
                "loose_nodes": int(np.sum(sol_b.gap > 1e-4)),
                "n_socp": sol_b.n_solves,
            },
            "lcvx_like_for_like": {
                "pointing_deg": float(np.rad2deg(lcvx_like.pointing_max)),
                "fuel_kg": sol_l.fuel,
                "tf_s": sol_l.tf,
                "tightness": sol_l.tightness,
                "loose_nodes": int(np.sum(sol_l.gap > 1e-4)),
            },
            "history_warm": _history(warm),
            "history_cold": _history(cold),
            "history_poor_guess": _history(poor),
            "converged_poor_guess": poor.converged,
            "fuel_poor_guess_kg": poor.trajectory.fuel,
        }
        arrays[f"{name}_t"], arrays[f"{name}_X"], arrays[f"{name}_U"] = traj.t, traj.X, traj.U
        arrays[f"{name}_Xprop"] = check.X
        arrays[f"{name}_aero_t"], arrays[f"{name}_aero_X"] = aero.trajectory.t, aero.trajectory.X
        arrays[f"{name}_aero_U"] = aero.trajectory.U
        arrays[f"{name}_lcvx_t"], arrays[f"{name}_lcvx_T"] = sol_b.t, sol_b.T
        arrays[f"{name}_lcvx_gamma"], arrays[f"{name}_lcvx_r"] = sol_b.gamma, sol_b.r

    x0 = scenarios(vehicle)[NOMINAL]
    tf_grid = np.linspace(15.0, 45.0, 61)
    arrays["lcvx_curve_tf"] = tf_grid
    arrays["lcvx_curve_fuel"] = lcvx_bound.fuel_curve(x0, tf_grid)

    per_iter = np.array([h.t_discretize + h.t_solve for h in all_iters])
    out["timing"] = {
        "repeats": repeats,
        "iterations_timed": len(all_iters),
        **_timing(all_iters),
        "per_iteration_ms": {
            "mean": 1e3 * float(per_iter.mean()),
            "p50": 1e3 * float(np.percentile(per_iter, 50)),
            "p95": 1e3 * float(np.percentile(per_iter, 95)),
            "max": 1e3 * float(per_iter.max()),
        },
        "total_warm_ms": {
            "mean": 1e3 * float(np.mean(totals_warm)),
            "p95": 1e3 * float(np.percentile(totals_warm, 95)),
            "max": 1e3 * float(np.max(totals_warm)),
        },
        "total_cold_ms": {
            "mean": 1e3 * float(np.mean(totals_cold)),
            "p95": 1e3 * float(np.percentile(totals_cold, 95)),
            "max": 1e3 * float(np.max(totals_cold)),
        },
    }
    return out, arrays


_env: dict = {}


def _init_envelope(vehicle: Vehicle) -> None:
    vehicle = vehicle.with_(aero_in_guidance=False)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    warnings.filterwarnings("ignore", message="Solution may be inaccurate")
    solver = SCvxSolver(vehicle)
    _env.update(vehicle=vehicle, scvx=solver, lcvx=LcvxSolver(vehicle, solver.cfg.K))


def _envelope_point(args: tuple[int, float, float, float]) -> tuple[int, int, float, float, int]:
    i, x, y, h = args
    vehicle: Vehicle = _env["vehicle"]
    v0 = scenarios(vehicle)[NOMINAL][4:7]
    x0 = make_state(vehicle.m_wet, [x, y, h], v0, retrograde(v0))
    sol = _env["lcvx"].solve(x0)
    if sol is None:
        return i, 0, np.nan, np.nan, 0
    eps_vc = _env["scvx"].cfg.eps_vc
    for guess in (warm_start(sol, x0, vehicle), None):
        res = _env["scvx"].solve(x0, guess=guess, max_iter=40)
        last = res.history[-1]
        if (
            last.virtual_control <= eps_vc
            and last.path_slack <= 1e-6
            and last.thrust_over <= 1e-6
            and res.final_defect <= 1e-5
        ):
            return i, 2, res.trajectory.fuel, res.trajectory.tf, res.iterations
    return i, 1, np.nan, np.nan, res.iterations


def envelope_study(vehicle: Vehicle, workers: int = 5, density: int = 1) -> dict[str, Array]:
    h_nom = float(scenarios(vehicle)[NOMINAL][3])
    gx = np.linspace(-1800.0, 2200.0, 40 * density + 1)
    gy = np.linspace(0.0, 2000.0, 20 * density + 1)
    vx = np.linspace(-1800.0, 2200.0, 40 * density + 1)
    vh = np.linspace(100.0, 2900.0, 28 * density + 1)
    pts = [(x, y, h_nom) for y in gy for x in gx] + [(x, 0.0, h) for h in vh for x in vx]
    jobs = [(i, *p) for i, p in enumerate(pts)]
    res = np.full((len(jobs), 4), np.nan)
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init_envelope, initargs=(vehicle,)) as pool:
        for i, code, fuel, tf, iters in pool.imap_unordered(_envelope_point, jobs, chunksize=8):
            res[i] = (code, fuel, tf, iters)
    n_g = len(gx) * len(gy)
    return {
        "ground_x": gx,
        "ground_y": gy,
        "ground": res[:n_g].reshape(len(gy), len(gx), 4),
        "vertical_x": vx,
        "vertical_h": vh,
        "vertical": res[n_g:].reshape(len(vh), len(vx), 4),
        "h_nominal": np.array(h_nom),
        "v0": scenarios(vehicle)[NOMINAL][4:7],
    }


def stress_study(
    vehicle: Vehicle, scales: list[float], runs: int, workers: int, seed: int
) -> list[dict]:
    out = []
    base = montecarlo.DispersionModel()
    for k in scales:
        for reguide in (False, True):
            flight = FlightConfig(reguide=reguide)
            mc = montecarlo.MonteCarloConfig(
                runs=runs, seed=seed, workers=workers, dispersions=base.stressed(k)
            )
            rows = montecarlo.run(vehicle, mc, flight, progress=False)
            stats = montecarlo.statistics(rows, flight)
            stats.update(
                scale=k,
                mode="reguide" if reguide else "oneshot",
                failure_drivers=montecarlo.failure_drivers(rows)[:10],
                failures=[
                    {
                        key: r[key]
                        for key in ("index", "outcome", "violations", *montecarlo.CRITERIA)
                    }
                    for r in rows
                    if not r["success"]
                ],
            )
            out.append(stats)
            print(f"  scale {k:.2f} {stats['mode']:8s} {stats['successes']}/{runs}", flush=True)
    return out
