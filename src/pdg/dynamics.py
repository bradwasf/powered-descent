from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pdg.params import NU, NX, Model

Array = NDArray[np.floating]

_SPEED_EPS2 = 1e-16


def _rot(q: Array) -> Array:
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty((*q.shape[:-1], 3, 3), dtype=q.dtype)
    R[..., 0, 0] = 1 - 2 * (q2 * q2 + q3 * q3)
    R[..., 0, 1] = 2 * (q1 * q2 - q0 * q3)
    R[..., 0, 2] = 2 * (q1 * q3 + q0 * q2)
    R[..., 1, 0] = 2 * (q1 * q2 + q0 * q3)
    R[..., 1, 1] = 1 - 2 * (q1 * q1 + q3 * q3)
    R[..., 1, 2] = 2 * (q2 * q3 - q0 * q1)
    R[..., 2, 0] = 2 * (q1 * q3 - q0 * q2)
    R[..., 2, 1] = 2 * (q2 * q3 + q0 * q1)
    R[..., 2, 2] = 1 - 2 * (q1 * q1 + q2 * q2)
    return R


def _rot_jac(q: Array, w: Array) -> Array:
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    G = np.empty(
        (*np.broadcast_shapes(q.shape[:-1], w.shape[:-1]), 3, 4), dtype=np.result_type(q, w)
    )
    G[..., 0, 0] = 2 * (-q3 * wy + q2 * wz)
    G[..., 1, 0] = 2 * (q3 * wx - q1 * wz)
    G[..., 2, 0] = 2 * (-q2 * wx + q1 * wy)
    G[..., 0, 1] = 2 * (q2 * wy + q3 * wz)
    G[..., 1, 1] = 2 * (q2 * wx - 2 * q1 * wy - q0 * wz)
    G[..., 2, 1] = 2 * (q3 * wx + q0 * wy - 2 * q1 * wz)
    G[..., 0, 2] = 2 * (-2 * q2 * wx + q1 * wy + q0 * wz)
    G[..., 1, 2] = 2 * (q1 * wx + q3 * wz)
    G[..., 2, 2] = 2 * (-q0 * wx + q3 * wy - 2 * q2 * wz)
    G[..., 0, 3] = 2 * (-2 * q3 * wx - q0 * wy + q1 * wz)
    G[..., 1, 3] = 2 * (q0 * wx - 2 * q3 * wy + q2 * wz)
    G[..., 2, 3] = 2 * (q1 * wx + q2 * wy)
    return G


def _rot_t_jac(q: Array, w: Array) -> Array:
    q_flip = q.copy()
    q_flip[..., 0] = -q_flip[..., 0]
    G = _rot_jac(q_flip, w)
    G[..., 0] = -G[..., 0]
    return G


def _skew(v: Array) -> Array:
    out = np.zeros((*v.shape[:-1], 3, 3), dtype=v.dtype)
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def _mv(M: Array, v: Array) -> Array:
    return np.einsum("...ij,...j->...i", M, v)


def _aero_force(x: Array, R: Array, p: Model) -> tuple[Array, Array, Array, Array]:
    v = x[..., 4:7]
    v_b = np.einsum("...ji,...j->...i", R, v)
    speed = np.sqrt(np.sum(v * v, axis=-1) + _SPEED_EPS2)
    k = 0.5 * p.rho0 * np.exp(-x[..., 3] / p.h_scale)
    return -(k * speed)[..., None] * (p.cda * v_b), v_b, speed, k


def dynamics(x: Array, u: Array, p: Model) -> Array:
    m = x[..., 0]
    q = x[..., 7:11]
    w = x[..., 11:14]
    T = u[..., 0:3]
    thrust = np.sqrt(np.sum(T * T, axis=-1))
    R = _rot(q)

    force_b = T
    torque = np.cross(p.r_T, T)
    if p.aero:
        F_a = _aero_force(x, R, p)[0]
        force_b = T + F_a
        torque = torque + np.cross(p.r_cp, F_a)
    torque[..., 2] = torque[..., 2] + u[..., 3]
    torque = torque - np.cross(w, w @ p.J.T)

    xdot = np.empty(np.broadcast_shapes(x.shape, (*u.shape[:-1], NX)), dtype=np.result_type(x, u))
    xdot[..., 0] = -p.alpha * thrust
    xdot[..., 1:4] = x[..., 4:7]
    xdot[..., 4:7] = _mv(R, force_b) / m[..., None] + p.g
    q0, qv = q[..., 0:1], q[..., 1:4]
    xdot[..., 7:8] = -0.5 * np.sum(qv * w, axis=-1, keepdims=True)
    xdot[..., 8:11] = 0.5 * (q0 * w + np.cross(qv, w))
    xdot[..., 11:14] = torque @ p.J_inv.T
    return xdot


def jacobians(x: Array, u: Array, p: Model) -> tuple[Array, Array]:
    m = x[..., 0]
    q = x[..., 7:11]
    w = x[..., 11:14]
    T = u[..., 0:3]
    thrust = np.sqrt(np.sum(T * T, axis=-1))
    batch = np.broadcast_shapes(x.shape[:-1], u.shape[:-1])
    dtype = np.result_type(x, u)
    inv_m = (1.0 / m)[..., None]
    R = _rot(q)

    A = np.zeros((*batch, NX, NX), dtype=dtype)
    B = np.zeros((*batch, NX, NU), dtype=dtype)

    B[..., 0, 0:3] = -p.alpha * T / thrust[..., None]

    A[..., 1, 4] = A[..., 2, 5] = A[..., 3, 6] = 1.0

    force_b = T
    if p.aero:
        F_a, v_b, speed, k = _aero_force(x, R, p)
        force_b = T + F_a
        v = x[..., 4:7]
        ks = (k * speed)[..., None, None]
        Rt = np.swapaxes(R, -1, -2)
        dF_dv = -(
            k[..., None, None] * (p.cda * v_b)[..., :, None] * (v / speed[..., None])[..., None, :]
            + ks * p.cda[:, None] * Rt
        )
        dF_dq = -ks * p.cda[:, None] * _rot_t_jac(q, v)
        dF_dz = -F_a / p.h_scale
        A[..., 4:7, 3] = _mv(R, dF_dz) * inv_m
        A[..., 4:7, 4:7] = (R @ dF_dv) * inv_m[..., None]
        A[..., 4:7, 7:11] = (R @ dF_dq) * inv_m[..., None]
        lever = p.J_inv @ _skew(np.asarray(p.r_cp, dtype=dtype))
        A[..., 11:14, 3] = _mv(lever, dF_dz)
        A[..., 11:14, 4:7] = lever @ dF_dv
        A[..., 11:14, 7:11] = lever @ dF_dq
    A[..., 4:7, 0] = -_mv(R, force_b) * (inv_m * inv_m)
    A[..., 4:7, 7:11] += _rot_jac(q, force_b) * inv_m[..., None]
    B[..., 4:7, 0:3] = R * inv_m[..., None]

    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    zero = np.zeros_like(wx)
    omega = np.stack(
        [
            np.stack([zero, -wx, -wy, -wz], -1),
            np.stack([wx, zero, wz, -wy], -1),
            np.stack([wy, -wz, zero, wx], -1),
            np.stack([wz, wy, -wx, zero], -1),
        ],
        axis=-2,
    )
    A[..., 7:11, 7:11] = 0.5 * omega
    A[..., 7, 11], A[..., 7, 12], A[..., 7, 13] = -0.5 * q1, -0.5 * q2, -0.5 * q3
    A[..., 8, 11], A[..., 8, 12], A[..., 8, 13] = 0.5 * q0, -0.5 * q3, 0.5 * q2
    A[..., 9, 11], A[..., 9, 12], A[..., 9, 13] = 0.5 * q3, 0.5 * q0, -0.5 * q1
    A[..., 10, 11], A[..., 10, 12], A[..., 10, 13] = -0.5 * q2, 0.5 * q1, 0.5 * q0

    A[..., 11:14, 11:14] = -p.J_inv @ (_skew(w) @ p.J - _skew(w @ p.J.T))
    B[..., 11:14, 0:3] = p.J_inv @ _skew(np.asarray(p.r_T, dtype=dtype))
    B[..., 11:14, 3] = p.J_inv[:, 2]
    return A, B
