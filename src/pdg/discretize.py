from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pdg.dynamics import dynamics, jacobians
from pdg.params import NU, NX, Model

Array = NDArray[np.floating]


@dataclass(frozen=True)
class Discretization:
    A: Array
    Bm: Array
    Bp: Array
    S: Array
    z: Array
    defect: Array


def _rhs(x: Array, M: Array, u: Array, lam_m: float, sigma: float, p: Model) -> tuple[Array, Array]:
    f = dynamics(x, u, p)
    A, B = jacobians(x, u, p)
    dM = sigma * (A @ M)
    dM[..., NX : NX + NU] += (sigma * lam_m) * B
    dM[..., NX + NU : NX + 2 * NU] += (sigma * (1.0 - lam_m)) * B
    dM[..., -1] += f
    return sigma * f, dM


def discretize(X: Array, U: Array, sigma: float, p: Model, n_sub: int = 10) -> Discretization:
    K = X.shape[0]
    dtau = 1.0 / (K - 1)
    h = dtau / n_sub
    u0, u1 = U[:-1], U[1:]

    x = X[:-1].copy()
    M = np.zeros((K - 1, NX, NX + 2 * NU + 1))
    M[:, :, :NX] = np.eye(NX)

    def control(s: float) -> tuple[Array, float]:
        lam_m = 1.0 - s / dtau
        return lam_m * u0 + (1.0 - lam_m) * u1, lam_m

    for i in range(n_sub):
        s0 = i * h
        ua, la = control(s0)
        ub, lb = control(s0 + 0.5 * h)
        uc, lc = control(s0 + h)
        k1x, k1M = _rhs(x, M, ua, la, sigma, p)
        k2x, k2M = _rhs(x + 0.5 * h * k1x, M + 0.5 * h * k1M, ub, lb, sigma, p)
        k3x, k3M = _rhs(x + 0.5 * h * k2x, M + 0.5 * h * k2M, ub, lb, sigma, p)
        k4x, k4M = _rhs(x + h * k3x, M + h * k3M, uc, lc, sigma, p)
        x = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        M = M + (h / 6.0) * (k1M + 2.0 * k2M + 2.0 * k3M + k4M)

    A = M[:, :, :NX]
    Bm = M[:, :, NX : NX + NU]
    Bp = M[:, :, NX + NU : NX + 2 * NU]
    S = M[:, :, -1]
    z = (
        x
        - np.einsum("kij,kj->ki", A, X[:-1])
        - np.einsum("kij,kj->ki", Bm, u0)
        - np.einsum("kij,kj->ki", Bp, u1)
        - S * sigma
    )
    return Discretization(A=A, Bm=Bm, Bp=Bp, S=S, z=z, defect=X[1:] - x)
