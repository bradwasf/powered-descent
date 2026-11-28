import numpy as np
import pytest

from pdg import quat
from pdg.closedloop import FlightConfig, Guidance, fly
from pdg.dynamics import dynamics
from pdg.montecarlo import MonteCarloConfig, run_case
from pdg.params import NX, SI
from pdg.truth import Environment, TruthSim
from pdg.tvlqr import (
    NE,
    LqrWeights,
    _discretize_error_dynamics,
    _error_maps,
    build_plan,
    hover_regulator,
)


def test_truth_with_ideal_environment_is_the_guidance_model(vehicle) -> None:
    rng = np.random.default_rng(0)
    x0 = np.zeros(NX)
    x0[0] = 44_000.0
    x0[1:4] = [100.0, -50.0, 800.0]
    x0[4:7] = [-5.0, 3.0, -40.0]
    x0[7:11] = quat.exp(np.array([0.05, -0.1, 0.02]))
    x0[11:14] = [0.02, -0.03, 0.01]
    u = np.array([15e3, -10e3, 5.0e5, 2e3])
    sim = TruthSim(vehicle, Environment.ideal(), x0, rng)
    sim.ignite(u)
    for _ in range(50):
        sim.step(u)

    assert sim.t == pytest.approx(1.0)
    assert np.allclose(
        sim.x, _rk4(x0, u, vehicle.with_(aero_in_guidance=False).model(SI)), rtol=1e-10, atol=1e-8
    )


def test_truth_aerodynamics_match_the_guidance_aero_model(vehicle) -> None:
    nominal = Environment()
    assert (
        nominal.cda_axial,
        nominal.cda_normal,
        nominal.cp_above_cg,
        nominal.rho0,
        nominal.scale_height,
    ) == (
        vehicle.cda_axial,
        vehicle.cda_normal,
        vehicle.cp_above_cg,
        vehicle.rho0,
        vehicle.scale_height,
    )
    x0 = np.r_[
        44e3,
        100.0,
        -50.0,
        800.0,
        -15.0,
        8.0,
        -70.0,
        quat.exp(np.array([0.1, -0.2, 0.05])),
        0.02,
        -0.03,
        0.01,
    ]
    u = np.array([15e3, -10e3, 5.0e5, 2e3])
    env = Environment(tau_engine=0.0, tau_gimbal=0.0, nav_noise=False)
    sim = TruthSim(vehicle, env, x0, np.random.default_rng(0))
    sim.ignite(u)
    for _ in range(50):
        sim.step(u)
    x = _rk4(x0, u, vehicle.with_(aero_in_guidance=True).model(SI))
    assert np.allclose(sim.x, x, rtol=1e-9, atol=1e-7)
    x_vac = _rk4(x0, u, vehicle.with_(aero_in_guidance=False).model(SI))
    assert np.linalg.norm(x[4:7] - x_vac[4:7]) > 0.3


def _rk4(x0, u, model, h: float = 0.005, steps: int = 200):
    x = x0.copy()
    for _ in range(steps):
        k1 = dynamics(x, u, model)
        k2 = dynamics(x + 0.5 * h * k1, u, model)
        k3 = dynamics(x + 0.5 * h * k2, u, model)
        k4 = dynamics(x + h * k3, u, model)
        x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        x[7:11] = quat.normalize(x[7:11])
    return x


def test_actuator_limits_are_enforced(vehicle) -> None:
    sim = TruthSim(
        vehicle,
        Environment(),
        np.r_[44e3, 0, 0, 500, 0, 0, -20, 1, 0, 0, 0, 0, 0, 0],
        np.random.default_rng(0),
    )
    sim.ignite(np.array([0.0, 0.0, 5e5, 0.0]))
    for _ in range(100):
        sim.step(np.array([3e5, 0.0, 2e6, 1e6]))
    thrust = sim.thrust_vector
    assert np.linalg.norm(thrust) <= vehicle.thrust_max * 1.0001
    assert (
        np.arctan2(np.hypot(thrust[0], thrust[1]), thrust[2])
        <= vehicle.gimbal_max_actuator * 1.0001
    )
    for _ in range(100):
        sim.step(np.array([0.0, 0.0, 1.0, 0.0]))
    assert (
        np.linalg.norm(sim.thrust_vector) >= vehicle.throttle_engine[0] * vehicle.thrust_max * 0.999
    )


def test_error_state_maps(vehicle) -> None:
    rng = np.random.default_rng(1)
    q = quat.normalize(rng.normal(size=(3, 4)))
    E, Einv = _error_maps(q)
    assert E.shape == (3, NX, NE) and Einv.shape == (3, NE, NX)
    assert np.allclose(Einv @ E, np.eye(NE))
    assert np.allclose(np.einsum("ni,nij->nj", q, E[:, 7:11, :]), 0.0, atol=1e-14)
    assert np.allclose(E[:, 0, :], 0.0)


def test_error_dynamics_match_a_perturbed_propagation(vehicle) -> None:
    units = vehicle.units
    model = vehicle.model(units)
    rng = np.random.default_rng(2)
    x0 = np.r_[
        0.95,
        0.3,
        -0.2,
        0.8,
        -0.1,
        0.05,
        -0.6,
        quat.exp(np.array([0.1, -0.15, 0.05])),
        0.3,
        -0.2,
        0.1,
    ]
    u = np.array([0.02, -0.03, 1.1, 0.0])
    h = 0.02 / units.time

    def step(x):
        k1 = dynamics(x, u, model)
        k2 = dynamics(x + 0.5 * h * k1, u, model)
        k3 = dynamics(x + 0.5 * h * k2, u, model)
        k4 = dynamics(x + h * k3, u, model)
        return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    x1 = step(x0)
    A, _ = _discretize_error_dynamics(x0[None], x1[None], u[None], h, vehicle)

    def perturb(x, xi):
        out = x.copy()
        out[1:7] += xi[0:6]
        out[7:11] = quat.mul(x[7:11], quat.exp(xi[6:9]))
        out[11:14] += xi[9:12]
        return out

    def error(x_ref, x):
        return np.r_[
            x[1:7] - x_ref[1:7], quat.error_rotvec(x_ref[7:11], x[7:11]), x[11:14] - x_ref[11:14]
        ]

    eps = 1e-6
    for j in range(NE):
        xi = np.zeros(NE)
        xi[j] = eps
        fd = (error(x1, step(perturb(x0, xi))) - error(x1, step(perturb(x0, -xi)))) / (2 * eps)
        assert np.allclose(A[0][:, j], fd, atol=5e-6), f"column {j}"
    del rng


def test_hover_regulator_is_stabilizing(vehicle) -> None:
    units = vehicle.units
    K_si, _ = hover_regulator(vehicle, LqrWeights(), 41_000.0)
    x = np.zeros((1, NX))
    x[0, 0], x[0, 7] = 41_000.0 / units.mass, 1.0
    u = np.array([[0.0, 0.0, 41_000.0 * vehicle.g / units.force, 0.0]])
    A, B = _discretize_error_dynamics(x, x, u, 0.02 / units.time, vehicle)
    s_err = np.r_[
        np.full(3, units.length), np.full(3, units.speed), np.ones(3), np.full(3, 1 / units.time)
    ]
    K = K_si / (units.control[:, None] / s_err[None, :])
    assert np.abs(np.linalg.eigvals(A[0] - B[0] @ K)).max() < 1.0


def test_plan_reference_passes_through_the_nodes(nominal_solution, vehicle) -> None:
    traj = nominal_solution.trajectory
    plan = build_plan(traj, vehicle, LqrWeights())
    n = (len(plan.tg) - 1) // (len(traj.t) - 1)
    assert np.allclose(plan.tg[::n], traj.t)
    assert np.allclose(plan.Xg[::n, 1:7], traj.X[:, 1:7], atol=1e-6)
    assert plan.tg[1] <= 0.02 + 1e-12
    assert np.all(np.isfinite(plan.K))


def test_ideal_closed_loop_lands_on_the_plan(nominal_x0, vehicle) -> None:
    vacuum = Guidance(vehicle.with_(aero_in_guidance=False))
    log = fly(
        vacuum,
        Environment.ideal(),
        nominal_x0,
        np.random.default_rng(0),
        FlightConfig(reguide=False),
    )
    assert log.success
    assert log.touchdown["lateral_position"] < 0.05
    assert log.touchdown["vertical_speed"] == pytest.approx(vehicle.v_touchdown, abs=0.05)
    assert log.max_position_error < 0.2


def test_nominal_closed_loop_landing_meets_touchdown_criteria(guidance, nominal_x0) -> None:
    cfg = FlightConfig(reguide=True)
    log = fly(guidance, Environment(), nominal_x0, np.random.default_rng(0), cfg)
    assert log.outcome == "landed" and log.success, log.violations
    td, lim = log.touchdown, cfg.limits
    assert td["lateral_position"] < lim.lateral_position
    assert td["vertical_speed"] < lim.vertical_speed
    assert td["lateral_speed"] < lim.lateral_speed
    assert td["tilt"] < lim.tilt
    assert td["angular_rate"] < lim.angular_rate
    assert len(log.plans) >= 5
    assert all(s.converged for s in log.solves[:1])


def test_seed_determinism(guidance) -> None:
    mc, cfg = MonteCarloConfig(seed=11), FlightConfig()
    a, draws_a, x0_a = run_case(guidance, mc, cfg, 4)
    b, draws_b, x0_b = run_case(guidance, mc, cfg, 4)
    assert draws_a == draws_b and np.array_equal(x0_a, x0_b)
    for key in (
        "x",
        "y",
        "time",
        "mass",
        "vertical_speed",
        "lateral_speed",
        "tilt",
        "angular_rate",
    ):
        assert a.touchdown[key] == b.touchdown[key]
    assert [s.iterations for s in a.solves] == [s.iterations for s in b.solves]
    c, _, _ = run_case(guidance, mc, cfg, 5)
    assert c.touchdown["x"] != a.touchdown["x"]


@pytest.mark.slow
def test_small_monte_carlo_all_land(guidance) -> None:
    mc, cfg = MonteCarloConfig(seed=5), FlightConfig()
    results = [run_case(guidance, mc, cfg, i)[0] for i in range(12)]
    assert all(r.success for r in results), [r.violations for r in results]
