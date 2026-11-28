import numpy as np
from scipy.integrate import solve_ivp

from pdg import quat
from pdg.discretize import discretize
from pdg.dynamics import dynamics
from pdg.params import NU, NX


def reference(model, K: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.zeros((K, NX))
    X[:, 0] = np.linspace(model.m_wet, 0.95 * model.m_wet, K)
    X[:, 1:4] = rng.normal(size=(K, 3))
    X[:, 4:7] = 0.5 * rng.normal(size=(K, 3))
    X[:, 7:11] = quat.exp(0.2 * rng.normal(size=(K, 3)))
    X[:, 11:14] = 0.5 * rng.normal(size=(K, 3))
    U = np.zeros((K, NU))
    U[:, 0:2] = 0.05 * rng.normal(size=(K, 2))
    U[:, 2] = rng.uniform(model.T_min, model.T_max, size=K)
    U[:, 3] = model.tau_max * rng.uniform(-1, 1, size=K)
    return X, U, 0.08 * (K - 1)


def propagate(x0, u0, u1, sigma, dtau, model, rtol=1e-12):
    def rhs(tau, x):
        lam = tau / dtau
        return sigma * dynamics(x, (1 - lam) * u0 + lam * u1, model)

    return solve_ivp(rhs, (0.0, dtau), x0, method="DOP853", rtol=rtol, atol=1e-14).y[:, -1]


def test_propagated_state_matches_tight_integrator(vehicle) -> None:
    model = vehicle.model(vehicle.units)
    X, U, sigma = reference(model)
    d = discretize(X, U, sigma, model, n_sub=10)
    dtau = 1.0 / (len(X) - 1)
    for k in range(len(X) - 1):
        exact = propagate(X[k], U[k], U[k + 1], sigma, dtau, model)
        rk4 = X[k + 1] - d.defect[k]
        assert np.max(np.abs(rk4 - exact)) < 1e-6


def test_discrete_map_reproduces_the_reference(vehicle) -> None:
    model = vehicle.model(vehicle.units)
    X, U, sigma = reference(model, seed=1)
    d = discretize(X, U, sigma, model)
    lin = (
        np.einsum("kij,kj->ki", d.A, X[:-1])
        + np.einsum("kij,kj->ki", d.Bm, U[:-1])
        + np.einsum("kij,kj->ki", d.Bp, U[1:])
        + d.S * sigma
        + d.z
    )
    assert np.allclose(lin, X[1:] - d.defect, atol=1e-12)


def test_sensitivities_match_finite_differences(vehicle) -> None:
    model = vehicle.model(vehicle.units)
    X, U, sigma = reference(model, seed=2)
    d = discretize(X, U, sigma, model, n_sub=20)
    dtau = 1.0 / (len(X) - 1)
    k, h = 2, 1e-6

    def f(x, u0, u1, s):
        return propagate(x, u0, u1, s, dtau, model)

    for j in range(NX):
        e = np.zeros(NX)
        e[j] = h
        fd = (f(X[k] + e, U[k], U[k + 1], sigma) - f(X[k] - e, U[k], U[k + 1], sigma)) / (2 * h)
        assert np.allclose(d.A[k][:, j], fd, atol=2e-6), f"A column {j}"
    for j in range(NU):
        e = np.zeros(NU)
        e[j] = h * (model.tau_max if j == 3 else 1.0)
        fd_m = (f(X[k], U[k] + e, U[k + 1], sigma) - f(X[k], U[k] - e, U[k + 1], sigma)) / (
            2 * e[j]
        )
        fd_p = (f(X[k], U[k], U[k + 1] + e, sigma) - f(X[k], U[k], U[k + 1] - e, sigma)) / (
            2 * e[j]
        )
        scale = max(np.abs(fd_m).max(), 1.0)
        assert np.allclose(d.Bm[k][:, j], fd_m, atol=2e-6 * scale), f"B- column {j}"
        assert np.allclose(d.Bp[k][:, j], fd_p, atol=2e-6 * scale), f"B+ column {j}"
    fd = (f(X[k], U[k], U[k + 1], sigma + h) - f(X[k], U[k], U[k + 1], sigma - h)) / (2 * h)
    assert np.allclose(d.S[k], fd, atol=2e-6)


def test_defect_vanishes_on_a_dynamically_consistent_trajectory(vehicle) -> None:
    model = vehicle.model(vehicle.units)
    X, U, sigma = reference(model, seed=3)
    dtau = 1.0 / (len(X) - 1)
    for k in range(len(X) - 1):
        X[k + 1] = propagate(X[k], U[k], U[k + 1], sigma, dtau, model)
    d = discretize(X, U, sigma, model, n_sub=10)
    assert np.abs(d.defect).max() < 1e-6
