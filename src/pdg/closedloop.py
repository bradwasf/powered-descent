from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from pdg import quat
from pdg.dynamics import dynamics
from pdg.lcvx import LcvxSolver, warm_start
from pdg.params import IM, IQ, IR, IW, NX, SI, Vehicle
from pdg.scvx import SCvxResult, SCvxSolver, Trajectory
from pdg.truth import Environment, TruthSim
from pdg.tvlqr import LqrWeights, Tracker, TrackingPlan, build_plan

Array = NDArray[np.floating]


@dataclass(frozen=True)
class TouchdownLimits:
    lateral_position: float = 5.0
    vertical_speed: float = 2.5
    lateral_speed: float = 1.0
    tilt: float = np.deg2rad(5.0)
    angular_rate: float = np.deg2rad(5.0)


@dataclass(frozen=True)
class FlightConfig:
    reguide: bool = True
    control_dt: float = 0.02
    reguide_period: float = 2.0
    compute_delay: float = 1.0
    min_time_to_go: float = 4.0
    resolve_max_iter: int = 12
    max_overtime: float = 15.0
    weights: LqrWeights = field(default_factory=LqrWeights)
    limits: TouchdownLimits = field(default_factory=TouchdownLimits)


@dataclass(frozen=True)
class SolveRecord:
    t_start: float
    wall_time: float
    iterations: int
    converged: bool
    fuel: float


@dataclass
class FlightLog:
    outcome: str
    success: bool = False
    violations: tuple[str, ...] = ()
    touchdown: dict[str, float] = field(default_factory=dict)
    solves: list[SolveRecord] = field(default_factory=list)
    plans: list[TrackingPlan] = field(default_factory=list)
    t: Array = field(default_factory=lambda: np.zeros(0))
    x: Array = field(default_factory=lambda: np.zeros((0, NX)))
    x_ref: Array = field(default_factory=lambda: np.zeros((0, NX)))
    u_cmd: Array = field(default_factory=lambda: np.zeros((0, 4)))
    thrust: Array = field(default_factory=lambda: np.zeros((0, 3)))
    max_tilt: float = 0.0
    max_rate: float = 0.0
    max_position_error: float = 0.0


class Guidance:
    def __init__(self, vehicle: Vehicle, scvx: SCvxSolver | None = None) -> None:
        self.vehicle = vehicle
        self.scvx = scvx or SCvxSolver(vehicle)
        self.lcvx = LcvxSolver(vehicle, self.scvx.cfg.K)

    def initial(self, x0: Array) -> SCvxResult:
        sol = self.lcvx.solve(x0)
        guess = warm_start(sol, x0, self.vehicle) if sol is not None else None
        return self.scvx.solve(x0, guess=guess)


def predict(
    x: Array, plan: TrackingPlan, tracker: Tracker, t: float, horizon: float, dt: float
) -> Array:
    model = tracker.vehicle.model(SI)
    x = x.copy()
    for i in range(max(round(horizon / dt), 1)):
        u = tracker.command(plan, t + i * dt, x)
        k1 = dynamics(x, u, model)
        k2 = dynamics(x + 0.5 * dt * k1, u, model)
        k3 = dynamics(x + 0.5 * dt * k2, u, model)
        k4 = dynamics(x + dt * k3, u, model)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x[IQ] = quat.normalize(x[IQ])
    return x


def shifted_guess(plan: TrackingPlan, t_activate: float, K: int) -> Trajectory:
    tau = np.linspace(t_activate - plan.t0, plan.traj.tf, K)
    X = np.stack([np.interp(tau, plan.tg, plan.Xg[:, j]) for j in range(NX)], axis=1)
    X[:, IQ] = quat.normalize(X[:, IQ])
    return Trajectory(t=tau - tau[0], X=X, U=plan.traj.control(tau))


def assess(
    x: Array, limits: TouchdownLimits, m_dry: float
) -> tuple[dict[str, float], tuple[str, ...]]:
    td = {
        "lateral_position": float(np.hypot(x[1], x[2])),
        "vertical_speed": float(abs(x[6])),
        "lateral_speed": float(np.hypot(x[4], x[5])),
        "tilt": float(quat.tilt_angle(x[IQ])),
        "angular_rate": float(np.linalg.norm(x[IW])),
        "mass": float(x[IM]),
        "x": float(x[1]),
        "y": float(x[2]),
    }
    bad = [
        k
        for k in ("lateral_position", "vertical_speed", "lateral_speed", "tilt", "angular_rate")
        if td[k] > getattr(limits, k)
    ]
    if x[IM] < m_dry:
        bad.append("propellant")
    return td, tuple(bad)


def fly(
    guidance: Guidance,
    env: Environment,
    x0: Array,
    rng: np.random.Generator,
    cfg: FlightConfig | None = None,
    record: bool = True,
) -> FlightLog:
    cfg = cfg or FlightConfig()
    vehicle = guidance.vehicle
    tracker = Tracker(vehicle, cfg.weights)
    K = guidance.scvx.cfg.K

    sim = TruthSim(vehicle, env, x0, rng, dt=cfg.control_dt / 4, substeps=4)
    x_est = sim.estimate()
    t0 = time.perf_counter()
    res = guidance.initial(x_est)
    log = FlightLog(outcome="landed")
    if not res.converged:
        log.outcome = "no_initial_solution"
        log.solves.append(SolveRecord(0.0, time.perf_counter() - t0, res.iterations, False, np.nan))
        return log
    plan = build_plan(res.trajectory, vehicle, cfg.weights, 0.0, cfg.control_dt)
    log.solves.append(
        SolveRecord(0.0, time.perf_counter() - t0, res.iterations, True, res.trajectory.fuel)
    )
    log.plans.append(plan)
    sim.ignite(plan.traj.U[0])

    pending: TrackingPlan | None = None
    next_solve = cfg.reguide_period
    rows: list[tuple] = []
    while True:
        t = sim.t
        x_est = sim.estimate()

        if pending is not None and t >= pending.t0 - 1e-9:
            plan, pending = pending, None
            log.plans.append(plan)

        if cfg.reguide and pending is None and t >= next_solve - 1e-9:
            next_solve += cfg.reguide_period
            t_act = t + cfg.compute_delay
            if plan.t_end - t_act >= cfg.min_time_to_go:
                t0 = time.perf_counter()
                x_pred = predict(x_est, plan, tracker, t, cfg.compute_delay, cfg.control_dt)
                res = guidance.scvx.solve(
                    x_pred, guess=shifted_guess(plan, t_act, K), max_iter=cfg.resolve_max_iter
                )
                if res.converged:
                    pending = build_plan(
                        res.trajectory, vehicle, cfg.weights, t_act, cfg.control_dt
                    )
                log.solves.append(
                    SolveRecord(
                        t,
                        time.perf_counter() - t0,
                        res.iterations,
                        res.converged,
                        res.trajectory.fuel if res.converged else np.nan,
                    )
                )

        u = tracker.command(plan, t, x_est)
        x_ref = tracker.reference(plan, t)[0]
        log.max_tilt = max(log.max_tilt, float(quat.tilt_angle(sim.x[IQ])))
        log.max_rate = max(log.max_rate, float(np.linalg.norm(sim.x[IW])))
        log.max_position_error = max(
            log.max_position_error, float(np.linalg.norm(sim.x[IR] - x_ref[IR]))
        )
        if record:
            rows.append((t, sim.x.copy(), x_ref, u, sim.thrust_vector))
        sim.step(u)
        if sim.landed:
            break
        if sim.t > plan.t_end + cfg.max_overtime:
            log.outcome = "no_touchdown"
            break

    if record:
        x_ref = tracker.reference(plan, sim.t)[0]
        rows.append((sim.t, sim.x.copy(), x_ref, u, sim.thrust_vector))
        log.t = np.array([r[0] for r in rows])
        log.x = np.array([r[1] for r in rows])
        log.x_ref = np.array([r[2] for r in rows])
        log.u_cmd = np.array([r[3] for r in rows])
        log.thrust = np.array([r[4] for r in rows])

    log.touchdown, violations = assess(sim.x, cfg.limits, vehicle.m_dry)
    log.touchdown["time"] = float(sim.t)
    if log.outcome == "landed":
        log.violations = violations
        log.success = not violations
    else:
        log.violations = (log.outcome,)
    return log
