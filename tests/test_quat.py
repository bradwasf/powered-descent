import numpy as np
import pytest

from pdg import quat


def random_unit(rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    return quat.normalize(rng.normal(size=(4,) if n is None else (n, 4)))


def test_product_is_associative_and_conj_is_inverse() -> None:
    rng = np.random.default_rng(0)
    p, q, r = random_unit(rng), random_unit(rng), random_unit(rng)
    assert np.allclose(quat.mul(quat.mul(p, q), r), quat.mul(p, quat.mul(q, r)))
    assert np.allclose(quat.mul(q, quat.conj(q)), quat.IDENTITY)


def test_rotate_matches_sandwich_product_and_dcm_is_orthonormal() -> None:
    rng = np.random.default_rng(1)
    q, v = random_unit(rng), rng.normal(size=3)
    sandwich = quat.mul(quat.mul(q, np.r_[0.0, v]), quat.conj(q))
    assert np.allclose(sandwich[0], 0.0, atol=1e-14)
    assert np.allclose(quat.rotate(q, v), sandwich[1:])
    C = quat.dcm_ib(q)
    assert np.allclose(C @ C.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(C) == pytest.approx(1.0)
    assert np.allclose(quat.rotate_inv(q, quat.rotate(q, v)), v)


def test_composition_order() -> None:
    rng = np.random.default_rng(2)
    q1, q2, v = random_unit(rng), random_unit(rng), rng.normal(size=3)
    assert np.allclose(quat.rotate(quat.mul(q1, q2), v), quat.rotate(q1, quat.rotate(q2, v)))


def test_exp_log_roundtrip_including_small_angles() -> None:
    rng = np.random.default_rng(3)
    for scale in (1e-14, 1e-9, 1e-3, 1.0, 3.0):
        rv = rng.normal(size=3)
        rv *= scale / np.linalg.norm(rv)
        q = quat.exp(rv)
        assert np.linalg.norm(q) == pytest.approx(1.0)
        assert np.allclose(quat.log(q), rv, rtol=1e-9, atol=1e-18)


def test_exp_is_a_right_handed_rotation() -> None:
    q = quat.exp(np.array([0.0, 0.0, np.pi / 2]))
    assert np.allclose(quat.rotate(q, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-15)


def test_error_rotvec_recovers_a_body_frame_perturbation() -> None:
    rng = np.random.default_rng(4)
    q_ref = random_unit(rng)
    dtheta = np.array([0.02, -0.05, 0.03])
    assert np.allclose(quat.error_rotvec(q_ref, quat.mul(q_ref, quat.exp(dtheta))), dtheta)
    assert np.allclose(quat.error_rotvec(q_ref, -quat.mul(q_ref, quat.exp(dtheta))), dtheta)


def test_xi_spans_the_tangent_space() -> None:
    rng = np.random.default_rng(5)
    q, w = random_unit(rng), rng.normal(size=3)
    Xi = quat.xi(q)
    assert np.allclose(Xi @ w, quat.mul(q, np.r_[0.0, w]))
    assert np.allclose(Xi.T @ Xi, np.eye(3), atol=1e-14)
    assert np.allclose(Xi.T @ q, 0.0, atol=1e-14)
    d = 1e-6 * rng.normal(size=3)
    assert np.allclose(quat.mul(q, quat.exp(d)) - q, 0.5 * Xi @ d, atol=1e-11)


def test_tilt_and_body_axis() -> None:
    for angle in (0.0, 0.1, 0.4):
        q = quat.exp(np.array([0.0, angle, 0.0]))
        assert quat.tilt_angle(q) == pytest.approx(angle, abs=1e-12)
        assert np.allclose(quat.rotate(q, [0.0, 0.0, 1.0]), [np.sin(angle), 0.0, np.cos(angle)])
    z = np.array([0.3, -0.2, 0.9])
    q = quat.from_body_z(z)
    assert np.allclose(quat.rotate(q, [0.0, 0.0, 1.0]), z / np.linalg.norm(z))
    assert q[3] == pytest.approx(0.0, abs=1e-15)


def test_slerp_endpoints_and_midpoint() -> None:
    rng = np.random.default_rng(6)
    a, b = random_unit(rng), random_unit(rng)
    assert np.allclose(quat.slerp(a, b, 0.0), a)
    assert abs(float(np.dot(quat.slerp(a, b, 1.0), b))) == pytest.approx(1.0)
    mid = quat.slerp(a, b, 0.5)
    assert np.allclose(quat.error_rotvec(a, mid), quat.error_rotvec(mid, b))
