import numpy as np
import pytest

from pdg import quat
from pdg.closedloop import Guidance
from pdg.scenarios import scenarios
from pdg.verify import propagate_open_loop


def test_nominal_converges(nominal_solution, guidance) -> None:
    res = nominal_solution
    cfg = guidance.scvx.cfg
    assert res.converged
    assert res.iterations <= 20
    last = res.history[-1]
    assert last.virtual_control <= cfg.eps_vc
    assert max(last.step_state, last.step_sigma) <= cfg.eps_tr
    assert last.path_slack <= 1e-6 and last.thrust_over <= 1e-6
    assert res.final_defect < 1e-5


def test_solution_satisfies_the_constraints(nominal_solution, vehicle) -> None:
    traj = nominal_solution.trajectory
    X, U = traj.X, traj.U
    tol = 1e-5
    thrust = np.linalg.norm(U[:, :3], axis=1)
    lo, hi = (k * vehicle.thrust_max for k in vehicle.throttle_guidance)
    assert thrust.min() >= lo * (1 - tol) and thrust.max() <= hi * (1 + tol)
    assert np.all(U[:, 2] >= np.cos(vehicle.gimbal_max) * thrust * (1 - tol))
    assert np.abs(U[:, 3]).max() <= vehicle.roll_torque_max * (1 + tol)
    assert quat.tilt_angle(X[1:, 7:11]).max() <= vehicle.tilt_max + 1e-4
    assert np.linalg.norm(X[1:, 11:14], axis=1).max() <= vehicle.rate_max * (1 + tol)
    assert np.all(np.hypot(X[1:, 1], X[1:, 2]) <= X[1:, 3] / np.tan(vehicle.glide_slope) + 1e-2)
    assert X[:, 0].min() >= vehicle.m_dry

    assert np.allclose(X[-1, 1:4], [0.0, 0.0, vehicle.h_gate], atol=1e-3)
    assert np.allclose(X[-1, 4:7], [0.0, 0.0, -vehicle.v_touchdown], atol=1e-4)
    assert quat.tilt_angle(X[-1, 7:11]) < 1e-5
    assert np.allclose(X[-1, 11:14], 0.0, atol=1e-7)
    assert np.allclose(U[-1, :3], [0.0, 0.0, X[-1, 0] * vehicle.g], rtol=1e-6, atol=1e-2)


def test_open_loop_propagation_reproduces_the_nodes(nominal_solution, vehicle) -> None:
    check = propagate_open_loop(nominal_solution.trajectory, vehicle)
    assert check.final["position_m"] < 0.01
    assert check.final["velocity_mps"] < 1e-3
    assert check.final["attitude_deg"] < 1e-3
    assert check.pos_err.max() < 0.01
    assert check.quat_norm_err < 1e-5


def test_fuel_is_bounded_below_by_the_3dof_relaxation(vehicle, nominal_x0) -> None:
    vacuum = Guidance(vehicle.with_(aero_in_guidance=False))
    bound = vacuum.lcvx.solve(nominal_x0).fuel
    fuel = vacuum.initial(nominal_x0).trajectory.fuel
    assert bound < fuel < 1.05 * bound


def test_drag_in_the_guidance_model_saves_propellant(nominal_solution, vehicle, nominal_x0) -> None:
    vacuum = Guidance(vehicle.with_(aero_in_guidance=False)).initial(nominal_x0)
    assert vacuum.converged
    assert nominal_solution.trajectory.fuel < vacuum.trajectory.fuel


def test_straight_line_guess_reaches_the_same_fuel(nominal_solution, guidance, nominal_x0) -> None:
    cold = guidance.scvx.solve(nominal_x0)
    assert cold.converged
    assert cold.trajectory.fuel == pytest.approx(nominal_solution.trajectory.fuel, rel=2e-4)
    assert cold.trajectory.tf == pytest.approx(nominal_solution.trajectory.tf, abs=0.05)


def test_virtual_control_absorbs_an_infeasible_guess_then_vanishes(guidance, nominal_x0) -> None:
    cold = guidance.scvx.solve(nominal_x0, tf_guess=15.0)
    assert cold.converged
    assert max(h.virtual_control for h in cold.history[:3]) > 1e-3
    assert cold.history[-1].virtual_control <= 1e-6


def test_solver_is_deterministic(nominal_solution, guidance, nominal_x0) -> None:
    again = guidance.initial(nominal_x0)
    assert np.array_equal(again.trajectory.X, nominal_solution.trajectory.X)
    assert np.array_equal(again.trajectory.U, nominal_solution.trajectory.U)


def test_virtual_control_flags_an_impossible_problem(guidance, vehicle) -> None:
    x0 = scenarios(vehicle)["nominal"].copy()
    x0[1:4] = [0.0, 0.0, 80.0]
    x0[4:7] = [0.0, 0.0, -120.0]
    x0[7:11] = quat.IDENTITY
    res = guidance.scvx.solve(x0, tf_guess=3.0, max_iter=8)
    assert not res.converged


@pytest.mark.slow
@pytest.mark.parametrize("name", ["crossrange", "high_tilt", "out_of_plane"])
def test_other_scenarios_converge(name, guidance, vehicle) -> None:
    x0 = scenarios(vehicle)[name]
    res = guidance.initial(x0)
    assert res.converged
    assert res.history[-1].path_slack <= 1e-6
    assert propagate_open_loop(res.trajectory, vehicle).final["position_m"] < 0.01
