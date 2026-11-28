from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]

IDENTITY: Array = np.array([1.0, 0.0, 0.0, 0.0])


def normalize(q: Array) -> Array:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def conj(q: Array) -> Array:
    out = np.array(q, dtype=float, copy=True)
    out[..., 1:] *= -1.0
    return out


def mul(p: Array, q: Array) -> Array:
    p0, p1, p2, p3 = np.moveaxis(np.asarray(p), -1, 0)
    q0, q1, q2, q3 = np.moveaxis(np.asarray(q), -1, 0)
    return np.stack(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ],
        axis=-1,
    )


def dcm_ib(q: Array) -> Array:
    q0, q1, q2, q3 = np.moveaxis(np.asarray(q), -1, 0)
    row0 = np.stack(
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)], -1
    )
    row1 = np.stack(
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)], -1
    )
    row2 = np.stack(
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)], -1
    )
    return np.stack([row0, row1, row2], axis=-2)


def rotate(q: Array, v_body: Array) -> Array:
    return np.einsum("...ij,...j->...i", dcm_ib(q), v_body)


def rotate_inv(q: Array, v_inertial: Array) -> Array:
    return np.einsum("...ji,...j->...i", dcm_ib(q), v_inertial)


def xi(q: Array) -> Array:
    q = np.asarray(q)
    q0, q1, q2, q3 = np.moveaxis(q, -1, 0)
    out = np.empty((*q.shape[:-1], 4, 3), dtype=q.dtype)
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = -q1, -q2, -q3
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = q0, -q3, q2
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = q3, q0, -q1
    out[..., 3, 0], out[..., 3, 1], out[..., 3, 2] = -q2, q1, q0
    return out


def exp(rotvec: Array) -> Array:
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle > 1e-12, np.sin(half) / np.where(angle > 1e-12, angle, 1.0), 0.5)
    return np.concatenate([np.cos(half), scale * rotvec], axis=-1)


def log(q: Array) -> Array:
    q = np.asarray(q, dtype=float)
    q = np.where(q[..., :1] < 0.0, -q, q)
    vec_norm = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vec_norm, q[..., :1])
    scale = np.where(vec_norm > 1e-12, angle / np.where(vec_norm > 1e-12, vec_norm, 1.0), 2.0)
    return scale * q[..., 1:]


def error_rotvec(q_ref: Array, q: Array) -> Array:
    return log(mul(conj(q_ref), q))


def slerp(q_a: Array, q_b: Array, s: float | Array) -> Array:
    delta = error_rotvec(q_a, q_b)
    s = np.asarray(s, dtype=float)[..., None]
    return normalize(mul(q_a, exp(s * delta)))


def tilt_angle(q: Array) -> Array:
    q = np.asarray(q)
    cos_tilt = 1.0 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2)
    return np.arccos(np.clip(cos_tilt, -1.0, 1.0))


def from_body_z(z_axis: Array) -> Array:
    z_axis = np.asarray(z_axis, dtype=float)
    z_axis = z_axis / np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, z_axis)
    sin_angle = np.linalg.norm(axis)
    if sin_angle < 1e-12:
        return IDENTITY.copy()
    angle = np.arctan2(sin_angle, z_axis[2])
    return exp(axis / sin_angle * angle)
