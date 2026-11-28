import numpy as np

from pdg.lcvx import LcvxSolver, warm_start
from pdg.params import IM, IR, IV


def test_relaxation_is_tight_and_constraints_hold(vehicle, guidance, nominal_x0) -> None:
    sol = guidance.lcvx.solve(nominal_x0)
    assert sol is not None
    thrust = np.linalg.norm(sol.T, axis=1)

    assert sol.tightness < 1e-5

    lo, hi = (k * vehicle.thrust_max for k in vehicle.throttle_guidance)
    assert thrust.min() >= lo * (1 - 1e-6)
    assert thrust.max() <= hi * (1 + 1e-6)
    assert thrust.min() < lo * 1.001 and thrust.max() > hi * 0.999

    cos_point = sol.T[:, 2] / thrust
    assert cos_point.min() >= np.cos(guidance.lcvx.pointing_max) - 1e-6
    rng = np.hypot(sol.r[1:, 0], sol.r[1:, 1])
    assert np.all(rng <= sol.r[1:, 2] / np.tan(vehicle.glide_slope) + 1e-3)

    assert np.allclose(sol.r[0], nominal_x0[IR]) and np.allclose(sol.v[0], nominal_x0[IV])
    assert np.allclose(sol.r[-1], [0.0, 0.0, vehicle.h_gate], atol=1e-3)
    assert np.allclose(sol.v[-1], [0.0, 0.0, -vehicle.v_touchdown], atol=1e-4)
    assert np.isclose(sol.m[0], nominal_x0[IM], rtol=1e-8) and sol.m[-1] >= vehicle.m_dry


def test_mass_history_is_consistent_with_thrust(vehicle, guidance, nominal_x0) -> None:
    sol = guidance.lcvx.solve(nominal_x0)
    s = sol.gamma / sol.m
    dt = np.diff(sol.t)
    log_m = np.log(sol.m[0]) - vehicle.alpha * np.concatenate(
        [[0.0], np.cumsum(0.5 * dt * (s[:-1] + s[1:]))]
    )
    assert np.allclose(np.log(sol.m), log_m, atol=1e-9)


def test_infeasible_start_returns_none(vehicle) -> None:
    solver = LcvxSolver(vehicle, K=20)
    x0 = np.zeros(14)
    x0[IM], x0[IR], x0[IV], x0[7] = vehicle.m_wet, [0.0, 0.0, 60.0], [0.0, 0.0, -150.0], 1.0
    assert solver.solve(x0) is None


def test_warm_start_respects_the_tilt_cone(vehicle, guidance, nominal_x0) -> None:
    from pdg import quat

    guess = warm_start(guidance.lcvx.solve(nominal_x0), nominal_x0, vehicle)
    assert np.allclose(guess.X[0], nominal_x0)
    assert quat.tilt_angle(guess.X[1:, 7:11]).max() <= vehicle.tilt_max
    assert np.allclose(np.linalg.norm(guess.X[:, 7:11], axis=1), 1.0)
