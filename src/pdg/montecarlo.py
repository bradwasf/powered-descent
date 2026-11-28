from __future__ import annotations

import os
import warnings
from dataclasses import asdict, dataclass, fields, replace
from multiprocessing import get_context

import numpy as np
from numpy.typing import NDArray

from pdg import quat
from pdg.closedloop import FlightConfig, FlightLog, Guidance, fly
from pdg.params import IM, IQ, IR, IV, IW, Vehicle
from pdg.scenarios import NOMINAL, scenarios
from pdg.truth import Environment, NavErrorModel

Array = NDArray[np.floating]

CRITERIA = ("lateral_position", "vertical_speed", "lateral_speed", "tilt", "angular_rate")


@dataclass(frozen=True)
class DispersionModel:
    pos_lateral: float = 150.0
    pos_vertical: float = 100.0
    vel_lateral: float = 6.0
    vel_vertical: float = 6.0
    attitude: float = np.deg2rad(3.0)
    body_rate: float = np.deg2rad(1.5)
    mass: float = 0.02
    isp: float = 0.01
    thrust_scale: float = 0.015
    thrust_misalign: float = np.deg2rad(0.25)
    tau_engine: tuple[float, float] = (0.10, 0.20)
    inertia: float = 0.05
    cg_lateral: float = 0.03
    cg_axial: float = 0.20
    drag_area: float = 0.20
    cp_position: float = 1.0
    density: float = 0.05
    wind: float = 12.0
    gust_sigma: tuple[float, float] = (0.5, 2.0)
    nav_scale: float = 1.0

    def stressed(self, k: float) -> DispersionModel:
        keep = {"pos_lateral", "pos_vertical", "vel_lateral", "vel_vertical", "mass"}
        changes: dict[str, object] = {}
        for f in fields(self):
            if f.name in keep:
                continue
            v = getattr(self, f.name)
            if f.name == "tau_engine":
                mid, half = 0.5 * (v[0] + v[1]), 0.5 * (v[1] - v[0])
                changes[f.name] = (max(mid - k * half, 0.02), mid + k * half)
            elif isinstance(v, tuple):
                changes[f.name] = (v[0] * k, v[1] * k)
            else:
                changes[f.name] = v * k
        return replace(self, **changes)


def sample(
    model: DispersionModel, vehicle: Vehicle, x_nominal: Array, rng: np.random.Generator
) -> tuple[Array, Environment, dict[str, float]]:
    d: dict[str, float] = {}

    def normal(name: str, three_sigma: float, n: int = 1) -> Array:
        draws = rng.normal(size=n) * (three_sigma / 3.0)
        for i, v in enumerate(draws):
            d[name if n == 1 else f"{name}_{'xyz'[i]}"] = float(v)
        return draws

    def uniform(name: str, lo_hi: tuple[float, float]) -> float:
        d[name] = float(rng.uniform(*lo_hi))
        return d[name]

    x0 = x_nominal.copy()
    x0[IR] += np.concatenate(
        [normal("pos", model.pos_lateral, 2), normal("pos_z", model.pos_vertical)]
    )
    x0[IV] += np.concatenate(
        [normal("vel", model.vel_lateral, 2), normal("vel_z", model.vel_vertical)]
    )
    x0[IQ] = quat.mul(x_nominal[IQ], quat.exp(normal("att", model.attitude, 3)))
    x0[IW] += normal("rate", model.body_rate, 3)
    x0[IM] *= 1.0 + normal("mass", model.mass)[0]

    nominal = Environment()
    env = Environment(
        isp=nominal.isp * (1.0 + normal("isp", model.isp)[0]),
        J=np.diag(np.asarray(vehicle.J_diag) * (1.0 + normal("inertia", model.inertia, 3))),
        cg_offset=np.concatenate(
            [normal("cg", model.cg_lateral, 2), normal("cg_z", model.cg_axial)]
        ),
        thrust_scale=1.0 + normal("thrust_scale", model.thrust_scale)[0],
        thrust_misalign=normal("misalign", model.thrust_misalign, 2),
        tau_engine=uniform("tau_engine", model.tau_engine),
        cda_axial=nominal.cda_axial * (1.0 + normal("cda_axial", model.drag_area)[0]),
        cda_normal=nominal.cda_normal * (1.0 + normal("cda_normal", model.drag_area)[0]),
        cp_above_cg=nominal.cp_above_cg + normal("cp", model.cp_position)[0],
        rho0=nominal.rho0 * (1.0 + normal("density", model.density)[0]),
        wind=np.concatenate([normal("wind", model.wind, 2), [0.0]]),
        gust_sigma=uniform("gust_sigma", model.gust_sigma),
        nav_bias=rng.normal(size=13),
        nav=NavErrorModel(
            **{
                f.name: getattr(NavErrorModel(), f.name) * model.nav_scale
                for f in fields(NavErrorModel)
            }
        ),
    )
    for i, name in enumerate(
        [
            "nav_pos_x",
            "nav_pos_y",
            "nav_pos_z",
            "nav_vel_x",
            "nav_vel_y",
            "nav_vel_z",
            "nav_att_x",
            "nav_att_y",
            "nav_att_z",
            "nav_gyro_x",
            "nav_gyro_y",
            "nav_gyro_z",
            "nav_mass",
        ]
    ):
        d[name] = float(env.nav_bias[i])
    return x0, env, d


@dataclass(frozen=True)
class MonteCarloConfig:
    runs: int = 1000
    seed: int = 2024
    scenario: str = NOMINAL
    workers: int = 5
    dispersions: DispersionModel = DispersionModel()


def run_case(
    guidance: Guidance, mc: MonteCarloConfig, flight: FlightConfig, index: int, record: bool = False
) -> tuple[FlightLog, dict[str, float], Array]:
    vehicle = guidance.vehicle
    rng = np.random.default_rng([mc.seed, index])
    x0, env, draws = sample(mc.dispersions, vehicle, scenarios(vehicle)[mc.scenario], rng)
    return fly(guidance, env, x0, rng, flight, record=record), draws, x0


def _summarize(index: int, log: FlightLog, draws: dict[str, float], x0: Array) -> dict:
    td = log.touchdown
    solves = log.solves
    row = {
        "index": index,
        "success": log.success,
        "outcome": log.outcome,
        "violations": ",".join(log.violations),
        "m0": float(x0[IM]),
        "fuel_used": float(x0[IM] - td["mass"]) if td else np.nan,
        "fuel_plan": solves[0].fuel if solves else np.nan,
        "n_solves": len(solves),
        "n_failed_solves": sum(not s.converged for s in solves),
        "solve_wall": [s.wall_time for s in solves],
        "solve_iters": [s.iterations for s in solves],
        "max_tilt": log.max_tilt,
        "max_rate": log.max_rate,
        "max_position_error": log.max_position_error,
        "draws": draws,
    }
    for key in (*CRITERIA, "x", "y", "time", "mass"):
        row[key] = td.get(key, np.nan)
    return row


_worker: dict = {}


def _init_worker(vehicle: Vehicle, mc: MonteCarloConfig, flight: FlightConfig) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    warnings.filterwarnings("ignore", message="Solution may be inaccurate")
    _worker.update(guidance=Guidance(vehicle), mc=mc, flight=flight)


def _run_index(index: int) -> dict:
    log, draws, x0 = run_case(_worker["guidance"], _worker["mc"], _worker["flight"], index)
    return _summarize(index, log, draws, x0)


def run(
    vehicle: Vehicle, mc: MonteCarloConfig, flight: FlightConfig, progress: bool = True
) -> list[dict]:
    rows: list[dict] = []
    ctx = get_context("spawn")
    with ctx.Pool(mc.workers, initializer=_init_worker, initargs=(vehicle, mc, flight)) as pool:
        for i, row in enumerate(pool.imap_unordered(_run_index, range(mc.runs), chunksize=4)):
            rows.append(row)
            if progress and (i + 1) % 50 == 0:
                ok = sum(r["success"] for r in rows)
                print(f"  {i + 1:5d}/{mc.runs}  success {ok}/{i + 1}", flush=True)
    return sorted(rows, key=lambda r: r["index"])


def statistics(rows: list[dict], flight: FlightConfig) -> dict:
    n = len(rows)
    landed = [r for r in rows if r["outcome"] == "landed"]
    ok = [r for r in rows if r["success"]]
    miss = np.array([r["lateral_position"] for r in landed])
    wall = np.concatenate([r["solve_wall"] for r in rows]) if rows else np.zeros(0)
    resolve_wall = np.concatenate([r["solve_wall"][1:] for r in rows]) if rows else np.zeros(0)
    excess = np.array([r["fuel_used"] - r["fuel_plan"] for r in landed])
    violations: dict[str, int] = {}
    for r in rows:
        for v in filter(None, r["violations"].split(",")):
            violations[v] = violations.get(v, 0) + 1

    def pct(a: Array, q: float) -> float:
        return float(np.percentile(a, q)) if len(a) else float("nan")

    z = 1.96
    p_hat = len(ok) / n
    centre = (p_hat + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    stats = {
        "runs": n,
        "successes": len(ok),
        "success_rate": p_hat,
        "success_rate_ci95": [float(centre - half), float(centre + half)],
        "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in {r["outcome"] for r in rows}},
        "violations": violations,
        "cep50_m": pct(miss, 50),
        "cep95_m": pct(miss, 95),
        "miss_max_m": float(miss.max()) if len(miss) else float("nan"),
        "fuel_used_mean_kg": float(np.mean([r["fuel_used"] for r in landed])),
        "fuel_plan_mean_kg": float(np.mean([r["fuel_plan"] for r in landed])),
        "fuel_excess_mean_kg": float(excess.mean()),
        "fuel_excess_p95_kg": pct(excess, 95),
        "solves_total": int(sum(r["n_solves"] for r in rows)),
        "solves_failed": int(sum(r["n_failed_solves"] for r in rows)),
        "solve_wall_ms": {
            q: pct(wall, v) * 1e3 for q, v in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
        },
        "resolve_wall_ms": {
            q: pct(resolve_wall, v) * 1e3
            for q, v in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
        },
        "resolves_over_budget": int((resolve_wall > flight.compute_delay).sum()),
        "limits": asdict(flight.limits),
    }
    for key in (*CRITERIA, "max_tilt", "max_rate", "max_position_error"):
        vals = np.array([r[key] for r in landed])
        stats[key] = {
            "mean": float(vals.mean()),
            "p50": pct(vals, 50),
            "p99": pct(vals, 99),
            "max": float(vals.max()),
        }
    return stats


def failure_drivers(rows: list[dict]) -> list[tuple[str, float]]:
    fail = [r for r in rows if not r["success"]]
    if not fail:
        return []
    names = list(rows[0]["draws"])
    out = []
    for name in names:
        allv = np.array([r["draws"][name] for r in rows])
        mask = np.array([not r["success"] for r in rows])
        score = 0.0
        for vals in (allv, np.abs(allv - allv.mean())):
            sd = vals.std()
            if sd > 0:
                score = max(score, abs(vals[mask].mean() - vals[~mask].mean()) / sd)
        out.append((name, float(score)))
    return sorted(out, key=lambda kv: -kv[1])


def dispersion_table(model: DispersionModel) -> list[tuple[str, object]]:
    return [(f.name, getattr(model, f.name)) for f in fields(model)]
