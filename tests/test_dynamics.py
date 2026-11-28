import numpy as np
import pytest

from pdg import quat
from pdg.dynamics import dynamics, jacobians
from pdg.params import NU, NX, SI, Vehicle


def random_point(rng: np.random.Generator, model) -> tuple[np.ndarray, np.ndarray]:
    x = np.empty(NX)
    x[0] = rng.uniform(model.m_dry, model.m_wet)
    x[1:4] = rng.normal(size=3)
    x[4:7] = rng.normal(size=3)
    x[7:11] = quat.normalize(rng.normal(size=4)) * rng.uniform(0.9, 1.1)
    x[11:14] = rng.normal(size=3)
    u = np.empty(NU)
    u[0:3] = rng.normal(size=3) * model.T_max
    u[3] = rng.normal() * model.tau_max
    return x, u


@pytest.mark.parametrize("units", ["si", "nondim"])
@pytest.mark.parametrize("aero", [True, False])
def test_jacobians_match_complex_step(units: str, aero: bool) -> None:
    vehicle = Vehicle(aero_in_guidance=aero)
    model = vehicle.model(SI if units == "si" else vehicle.units)
    rng = np.random.default_rng(0)
    eps = 1e-30
    for _ in range(25):
        x, u = random_point(rng, model)
        A, B = jacobians(x, u, model)
        A_cs = np.empty((NX, NX))
        B_cs = np.empty((NX, NU))
        for j in range(NX):
            xp = x.astype(complex)
            xp[j] += 1j * eps
            A_cs[:, j] = dynamics(xp, u.astype(complex), model).imag / eps
        for j in range(NU):
            up = u.astype(complex)
            up[j] += 1j * eps
            B_cs[:, j] = dynamics(x.astype(complex), up, model).imag / eps
        assert np.allclose(A, A_cs, rtol=1e-11, atol=1e-13 * np.abs(A_cs).max())
        assert np.allclose(B, B_cs, rtol=1e-11, atol=1e-13 * np.abs(B_cs).max())


def test_jacobians_match_central_differences() -> None:
    vehicle = Vehicle()
    model = vehicle.model(vehicle.units)
    rng = np.random.default_rng(1)
    h = 1e-6
    for _ in range(10):
        x, u = random_point(rng, model)
        A, B = jacobians(x, u, model)
        for j in range(NX):
            d = np.zeros(NX)
            d[j] = h
            fd = (dynamics(x + d, u, model) - dynamics(x - d, u, model)) / (2 * h)
            assert np.allclose(A[:, j], fd, rtol=1e-6, atol=1e-7)
        for j in range(NU):
            d = np.zeros(NU)
            d[j] = h * abs(u[j]) if u[j] != 0 else h
            fd = (dynamics(x, u + d, model) - dynamics(x, u - d, model)) / (2 * d[j])
            assert np.allclose(B[:, j], fd, rtol=1e-6, atol=1e-7)


def test_jacobians_broadcast_over_batch() -> None:
    vehicle = Vehicle()
    model = vehicle.model(vehicle.units)
    rng = np.random.default_rng(2)
    pts = [random_point(rng, model) for _ in range(6)]
    X = np.stack([p[0] for p in pts])
    U = np.stack([p[1] for p in pts])
    A, B = jacobians(X, U, model)
    F = dynamics(X, U, model)
    for i, (x, u) in enumerate(pts):
        a, b = jacobians(x, u, model)
        assert np.allclose(A[i], a) and np.allclose(B[i], b)
        assert np.allclose(F[i], dynamics(x, u, model))


def test_hover_is_an_equilibrium_of_translation_and_rotation() -> None:
    vehicle = Vehicle()
    model = vehicle.model(SI)
    x = np.zeros(NX)
    x[0] = 40_000.0
    x[7] = 1.0
    u = np.array([0.0, 0.0, x[0] * vehicle.g, 0.0])
    xdot = dynamics(x, u, model)
    assert np.allclose(xdot[1:], 0.0, atol=1e-12)
    assert xdot[0] == pytest.approx(-x[0] * vehicle.g / (vehicle.isp * 9.80665))


def test_nondimensional_dynamics_are_consistent_with_si() -> None:
    vehicle = Vehicle()
    units = vehicle.units
    si, nd = vehicle.model(SI), vehicle.model(units)
    rng = np.random.default_rng(3)
    for _ in range(10):
        x, u = random_point(rng, si)
        x[1:4] *= 500.0
        x[4:7] *= 50.0
        x[11:14] *= 0.2
        xdot_si = dynamics(x, u, si)
        xdot_nd = dynamics(x / units.state, u / units.control, nd)
        assert np.allclose(xdot_nd * units.state / units.time, xdot_si, rtol=1e-12, atol=1e-12)


def test_gimbal_deflection_produces_the_expected_torque_sign() -> None:
    vehicle = Vehicle()
    model = vehicle.model(SI)
    x = np.zeros(NX)
    x[0], x[7] = 40_000.0, 1.0
    u = np.array([1e4, 0.0, 4e5, 0.0])
    wdot = dynamics(x, u, model)[11:14]
    assert wdot[1] < 0 and wdot[0] == 0 and wdot[2] == 0


def test_aerodynamic_force_opposes_motion_and_restores_attitude() -> None:
    aero, vacuum = Vehicle().model(SI), Vehicle(aero_in_guidance=False).model(SI)
    x = np.zeros(NX)
    x[0] = 44_000.0
    x[3] = 1000.0
    x[4:7] = [0.0, 0.0, -80.0]
    x[7:11] = quat.exp(np.array([0.0, np.deg2rad(15.0), 0.0]))
    u = np.array([0.0, 0.0, 4e5, 0.0])
    delta = dynamics(x, u, aero) - dynamics(x, u, vacuum)
    assert delta[6] > 0.0
    assert delta[12] < 0.0
    assert np.allclose(delta[[0, 1, 2, 3, 7, 8, 9, 10]], 0.0)
    rho = 1.225 * np.exp(-1000.0 / 8500.0)
    v_b = quat.rotate_inv(x[7:11], x[4:7])
    F_b = -0.5 * rho * 80.0 * np.array([25.0, 25.0, 8.0]) * v_b
    assert np.allclose(delta[4:7], quat.rotate(x[7:11], F_b) / x[0], rtol=1e-12)


def test_zero_velocity_is_differentiable() -> None:
    model = Vehicle().model(Vehicle().units)
    x = np.zeros(NX)
    x[0], x[7] = 0.9, 1.0
    A, B = jacobians(x, np.array([0.0, 0.0, 1.0, 0.0]), model)
    assert np.all(np.isfinite(A)) and np.all(np.isfinite(B))
