from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from pdg import quat
from pdg.params import Vehicle

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
CRITICAL = "#d03b3b"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

SCENARIO_LABEL = {
    "nominal": "nominal",
    "crossrange": "cross-range divert",
    "high_tilt": "high initial tilt",
    "out_of_plane": "out-of-plane",
}
MODE_LABEL = {"oneshot": "one-shot + TVLQR", "reguide": "re-guidance + TVLQR"}
MODE_COLOR = {"oneshot": SERIES[1], "reguide": SERIES[0]}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.dpi": 100,
            "savefig.dpi": 170,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
        }
    )


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(path.parents[2])}")


def _limit(ax: Axes, y: float, label: str, va: str = "bottom") -> None:
    ax.axhline(y, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        label,
        xy=(1.0, y),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 2 if va == "bottom" else -2),
        textcoords="offset points",
        ha="right",
        va=va,
        fontsize=8,
        color=INK2,
    )


def _load(results: Path, name: str) -> dict | list | None:
    path = results / name
    return json.loads(path.read_text()) if path.exists() else None


def fig_trajectories(g: dict, traj: dict, vehicle: Vehicle, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax_top, ax_side = axes
    rmax = 0.0
    for i, name in enumerate(g["scenarios"]):
        X = traj[f"{name}_X"]
        c = SERIES[i]
        ax_top.plot(X[:, 1], X[:, 2], color=c, marker="o", ms=3, label=SCENARIO_LABEL[name])
        rng = np.hypot(X[:, 1], X[:, 2])
        rmax = max(rmax, rng.max())
        ax_side.plot(rng, X[:, 3], color=c, marker="o", ms=3, label=SCENARIO_LABEL[name])
        ax_top.annotate(
            SCENARIO_LABEL[name],
            (X[0, 1], X[0, 2]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
            color=INK2,
        )
    ax_top.plot(0, 0, marker="s", ms=8, color=INK, zorder=5)
    ax_top.annotate(
        "pad", (0, 0), xytext=(-8, -14), textcoords="offset points", fontsize=8.5, color=INK2
    )
    ax_top.set(xlabel="x, downrange (m)", ylabel="y, cross-range (m)", title="Ground track")
    ax_top.set_aspect("equal", adjustable="datalim")

    r = np.array([0.0, rmax * 1.08])
    ax_side.fill_between(r, 0.0, r * np.tan(vehicle.glide_slope), color=GRID, zorder=0, lw=0)
    ax_side.annotate(
        f"excluded by {np.rad2deg(vehicle.glide_slope):.0f}° glide slope",
        (rmax * 0.62, rmax * 0.62 * np.tan(vehicle.glide_slope) * 0.38),
        fontsize=8.5,
        color=INK2,
    )
    ax_side.set(
        xlabel="horizontal distance from pad (m)",
        ylabel="altitude (m)",
        title="Altitude vs range",
        xlim=(0, rmax * 1.08),
        ylim=(0, None),
    )
    ax_side.legend(loc="upper left")
    fig.suptitle(
        "6-DOF fuel-optimal trajectories (SCvx, 30 nodes, vacuum guidance model)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, out / "trajectories.png")


def fig_profiles(g: dict, traj: dict, vehicle: Vehicle, out: Path, name: str = "nominal") -> None:
    t, X, U = traj[f"{name}_t"], traj[f"{name}_X"], traj[f"{name}_U"]
    thrust = np.linalg.norm(U[:, :3], axis=1)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.8), sharex=True)
    c = SERIES[0]
    lo, hi = vehicle.throttle_guidance

    ax = axes[0, 0]
    ax.plot(t, 100 * thrust / vehicle.thrust_max, color=c, marker="o", ms=3)
    _limit(ax, 100 * hi, f"preferred max {100 * hi:.0f} %")
    _limit(ax, 100 * lo, f"min {100 * lo:.0f} %", va="top")
    ax.set(title="Throttle (%)", ylim=(35, 100))

    ax = axes[0, 1]
    ax.plot(t, np.rad2deg(np.arccos(np.clip(U[:, 2] / thrust, -1, 1))), color=c, marker="o", ms=3)
    _limit(ax, np.rad2deg(vehicle.gimbal_max), f"limit {np.rad2deg(vehicle.gimbal_max):.0f}°")
    ax.set(title="Gimbal deflection (deg)", ylim=(0, None))

    ax = axes[0, 2]
    ax.plot(t, U[:, 3] / 1e3, color=c, marker="o", ms=3)
    ax.set(title="Roll torque (kN m)")
    lim = vehicle.roll_torque_max / 1e3
    ax.set_ylim(-lim * 1.15, lim * 1.15)
    _limit(ax, lim, f"limit ±{lim:.0f}")

    ax = axes[1, 0]
    ax.plot(t, np.rad2deg(quat.tilt_angle(X[:, 7:11])), color=c, marker="o", ms=3)
    _limit(ax, np.rad2deg(vehicle.tilt_max), f"limit {np.rad2deg(vehicle.tilt_max):.0f}°")
    ax.set(title="Tilt from vertical (deg)", xlabel="time (s)", ylim=(0, None))

    ax = axes[1, 1]
    ax.plot(t, np.rad2deg(np.linalg.norm(X[:, 11:14], axis=1)), color=c, marker="o", ms=3)
    _limit(ax, np.rad2deg(vehicle.rate_max), f"limit {np.rad2deg(vehicle.rate_max):.0f}°/s")
    ax.set(title="Body rate (deg/s)", xlabel="time (s)", ylim=(0, None))

    ax = axes[1, 2]
    ax.plot(t, X[:, 0] / 1e3, color=c, marker="o", ms=3)
    _limit(ax, vehicle.m_dry / 1e3, f"dry mass {vehicle.m_dry / 1e3:.0f} t")
    ax.set(title="Mass (t)", xlabel="time (s)")

    fig.suptitle(
        f"Converged solution, {SCENARIO_LABEL[name]} scenario: "
        "node values, first-order hold between nodes",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, out / "nominal_profiles.png")


def fig_convergence(g: dict, out: Path) -> None:
    cfg = g["config"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    floor = 1e-16
    for i, (name, s) in enumerate(g["scenarios"].items()):
        h = s["history_poor_guess"]
        it = np.arange(1, len(h) + 1)
        c = SERIES[i]
        axes[0].semilogy(
            it,
            np.maximum([x["virtual_control"] for x in h], floor),
            color=c,
            marker="o",
            ms=3.5,
            label=SCENARIO_LABEL[name],
        )
        axes[1].semilogy(
            it, [max(x["step_state"], x["step_sigma"]) for x in h], color=c, marker="o", ms=3.5
        )
        fuel = np.array([x["fuel"] for x in h])
        axes[2].semilogy(it, np.maximum(np.abs(fuel - fuel[-1]), 1e-3), color=c, marker="o", ms=3.5)
    _limit(axes[0], cfg["eps_vc"], f"tolerance {cfg['eps_vc']:.0e}")
    _limit(axes[1], cfg["eps_tr"], f"tolerance {cfg['eps_tr']:.0e}")
    axes[0].set(title="Virtual control, 1-norm (scaled)", xlabel="PTR iteration")
    axes[1].set(title="Trust-region step, max scaled state change", xlabel="PTR iteration")
    axes[2].set(title="Fuel, |difference to final iterate| (kg)", xlabel="PTR iteration")
    axes[0].legend(loc="upper right")
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle(
        "PTR convergence from a straight-line guess with a "
        f"{g['poor_tf_guess_s']:.0f} s final time (too short to be feasible)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, out / "convergence.png")


def fig_lcvx(g: dict, traj: dict, vehicle: Vehicle, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
    t, T, gamma = traj["nominal_lcvx_t"], traj["nominal_lcvx_T"], traj["nominal_lcvx_gamma"]
    ax = axes[0]
    ax.plot(t, gamma / 1e3, color=SERIES[1], lw=5, alpha=0.45, label="slack Γ")
    ax.plot(
        t, np.linalg.norm(T, axis=1) / 1e3, color=SERIES[0], marker="o", ms=3, label="thrust |T|"
    )
    lo, hi = (x * vehicle.thrust_max / 1e3 for x in vehicle.throttle_guidance)
    _limit(ax, hi, "T max")
    _limit(ax, lo, "T min", va="top")
    ax.set(title="Relaxation is tight: |T| = Γ (kN)", xlabel="time (s)")
    ax.legend(loc="center left")

    ax = axes[1]
    tf, fuel = traj["lcvx_curve_tf"], traj["lcvx_curve_fuel"]
    ok = np.isfinite(fuel)
    ax.plot(tf[ok], fuel[ok], color=SERIES[0])
    best = g["scenarios"]["nominal"]["lcvx_bound"]
    ax.plot(best["tf_s"], best["fuel_kg"], marker="o", ms=8, color=SERIES[0], mec=SURFACE, mew=2)
    ax.annotate(
        f"optimum\n{best['tf_s']:.1f} s, {best['fuel_kg']:.0f} kg",
        (best["tf_s"], best["fuel_kg"]),
        xytext=(26, -4),
        textcoords="offset points",
        fontsize=8.5,
        color=INK2,
    )
    if (~ok).any() and ok.any():
        ax.axvspan(tf[0], tf[ok][0], color=GRID, lw=0, zorder=0)
        ax.annotate(
            "infeasible",
            (0.5 * (tf[0] + tf[ok][0]), np.nanmax(fuel[ok])),
            ha="center",
            va="top",
            fontsize=8.5,
            color=INK2,
            rotation=90,
        )
    ax.set(title="Final-time line search, nominal (kg)", xlabel="final time (s)")

    ax = axes[2]
    names = list(g["scenarios"])
    x = np.arange(len(names))
    sc = g["scenarios"]
    series = [
        ("3-DOF bound", [sc[n]["lcvx_bound"]["fuel_kg"] for n in names]),
        ("3-DOF, same tilt limit", [sc[n]["lcvx_like_for_like"]["fuel_kg"] for n in names]),
        ("6-DOF, vacuum model", [sc[n]["fuel_kg"] for n in names]),
        ("6-DOF, with aero", [sc[n]["aero_model"]["fuel_kg"] for n in names]),
    ]
    width = 0.2
    for j, (label, vals) in enumerate(series):
        ax.bar(x + (j - 1.5) * width, vals, width * 0.9, color=SERIES[j], label=label)
    ax.set_xticks(x, [SCENARIO_LABEL[n].replace(" ", "\n", 1) for n in names], fontsize=8.5)
    ax.set(title="Propellant (kg)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.42 * max(max(v) for _, v in series))
    ax.legend(loc="upper left", fontsize=8, ncols=2, columnspacing=1.0, handlelength=1.2)
    fig.suptitle(
        "3-DOF lossless convexification baseline", x=0.01, ha="left", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    _save(fig, out / "lcvx.png")


def fig_closed_loop(vehicle: Vehicle, out: Path) -> None:
    from pdg.closedloop import FlightConfig, Guidance, fly
    from pdg.scenarios import NOMINAL, scenarios
    from pdg.truth import Environment

    guidance = Guidance(vehicle)
    x0 = scenarios(vehicle)[NOMINAL]
    logs = {
        mode: fly(
            guidance,
            Environment(),
            x0,
            np.random.default_rng(0),
            FlightConfig(reguide=mode == "reguide"),
        )
        for mode in ("oneshot", "reguide")
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.6))
    ax = axes[0, 0]
    log = logs["reguide"]
    for i, plan in enumerate(log.plans):
        ax.plot(
            plan.Xg[:, 1],
            plan.Xg[:, 3],
            color=AXIS,
            lw=1.0,
            zorder=1,
            label="plans (initial + re-plans)" if i == 0 else None,
        )
        ax.plot(plan.Xg[0, 1], plan.Xg[0, 3], marker="o", ms=3.5, color=MUTED, zorder=2)
    ax.plot(log.x[:, 1], log.x[:, 3], color=MODE_COLOR["reguide"], label="flown (truth)", zorder=3)
    ax.set(
        title="Re-guided flight: every plan and the flown path",
        xlabel="x (m)",
        ylabel="altitude (m)",
    )
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    for mode, lg in logs.items():
        err = np.linalg.norm(lg.x[:, 1:4] - lg.x_ref[:, 1:4], axis=1)
        ax.plot(lg.t, err, color=MODE_COLOR[mode], label=MODE_LABEL[mode])
    ax.set(title="Position error to the active plan (m)", xlabel="time (s)", ylim=(0, None))
    ax.legend(loc="upper left")

    ax = axes[1, 0]
    for mode, lg in logs.items():
        ax.plot(
            lg.t,
            100 * np.linalg.norm(lg.thrust, axis=1) / vehicle.thrust_max,
            color=MODE_COLOR[mode],
            label=MODE_LABEL[mode],
        )
    _limit(ax, 100 * vehicle.throttle_engine[0], "engine min 40 %", va="top")
    _limit(ax, 100 * vehicle.throttle_engine[1], "engine max 100 %", va="top")
    ax.set(title="Achieved throttle (%)", xlabel="time (s)", ylim=(35, 104))

    ax = axes[1, 1]
    for mode, lg in logs.items():
        ax.plot(
            lg.t,
            np.rad2deg(quat.tilt_angle(lg.x[:, 7:11])),
            color=MODE_COLOR[mode],
            label=MODE_LABEL[mode],
        )
    _limit(ax, np.rad2deg(vehicle.tilt_max), "limit imposed on the plan 20°")
    ax.set(title="Tilt from vertical (deg)", xlabel="time (s)", ylim=(0, None))
    fig.suptitle(
        "Closed loop in the truth simulation, nominal scenario",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, out / "closed_loop.png")


def fig_mc_scatter(mc: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, len(mc), figsize=(5.4 * len(mc), 5.2), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lim = 0.0
    for d in mc.values():
        lim = max(lim, max(abs(r["x"]) for r in d["rows"]), max(abs(r["y"]) for r in d["rows"]))
    lim = min(max(lim * 1.1, 2.0), 8.0)
    for ax, (mode, d) in zip(axes, mc.items(), strict=True):
        st, rows = d["stats"], d["rows"]
        ok = np.array([r["success"] for r in rows])
        x = np.array([r["x"] for r in rows])
        y = np.array([r["y"] for r in rows])
        ax.scatter(x[ok], y[ok], s=9, color=MODE_COLOR[mode], alpha=0.55, lw=0, zorder=3)
        if (~ok).any():
            ax.scatter(
                np.clip(x[~ok], -lim, lim),
                np.clip(y[~ok], -lim, lim),
                s=34,
                marker="x",
                color=CRITICAL,
                lw=1.6,
                zorder=4,
                label="failed touchdown criteria",
            )
            ax.legend(loc="lower left")
        for radius, label, sign in ((st["cep50_m"], "CEP50", -1), (st["cep95_m"], "CEP95", 1)):
            ax.add_patch(Circle((0, 0), radius, fill=False, ec=INK, lw=1.1, zorder=5))
            ax.annotate(
                f"{label} {radius:.2f} m",
                (radius * 0.72, sign * radius * 0.72),
                xytext=(4, 4 * sign),
                textcoords="offset points",
                va="bottom" if sign > 0 else "top",
                fontsize=8.5,
                color=INK,
            )
        pad = st["limits"]["lateral_position"]
        if pad <= lim * 1.3:
            ax.add_patch(Circle((0, 0), pad, fill=False, ec=INK2, lw=0.9, ls=(0, (4, 3)), zorder=2))
            ax.annotate(
                f"limit {pad:.0f} m",
                (0, pad),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=INK2,
            )
        ax.set(
            xlim=(-lim, lim),
            ylim=(-lim, lim),
            xlabel="x (m)",
            title=f"{MODE_LABEL[mode]}: {st['successes']}/{st['runs']} landed within limits",
        )
        ax.set_aspect("equal")
    axes[0].set_ylabel("y (m)")
    fig.suptitle(
        "Touchdown scatter about the pad centre", x=0.01, ha="left", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    _save(fig, out / "mc_scatter.png")


def fig_mc_touchdown(mc: dict[str, dict], out: Path) -> None:
    panels = [
        ("vertical_speed", "Vertical speed (m/s)", 1.0),
        ("lateral_speed", "Lateral speed (m/s)", 1.0),
        ("tilt", "Tilt (deg)", 180 / np.pi),
        ("angular_rate", "Angular rate (deg/s)", 180 / np.pi),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=True)
    for ax, (key, title, k) in zip(axes, panels, strict=True):
        limit = next(iter(mc.values()))["stats"]["limits"][key] * k
        vals = {
            m: k * np.array([r[key] for r in d["rows"] if r["outcome"] == "landed"])
            for m, d in mc.items()
        }
        bins = np.linspace(0.0, limit * 1.05, 43)
        for mode, v in vals.items():
            ax.hist(
                np.clip(v, 0, bins[-1]),
                bins=bins,
                histtype="stepfilled",
                color=MODE_COLOR[mode],
                alpha=0.35,
                lw=0,
            )
            ax.hist(
                np.clip(v, 0, bins[-1]),
                bins=bins,
                histtype="step",
                color=MODE_COLOR[mode],
                lw=1.5,
                label=MODE_LABEL[mode],
            )
        ax.axvline(limit, color=INK2, lw=0.9, ls=(0, (4, 3)))
        ax.annotate(
            f"limit {limit:g}",
            (limit, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(-3, -3),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK2,
        )
        ax.set(title=title)
    axes[0].set_ylabel("runs")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "Touchdown state, all Monte Carlo runs", x=0.01, ha="left", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    _save(fig, out / "mc_touchdown.png")


def fig_mc_fuel_time(mc: dict[str, dict], flight_delay: float, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    ax = axes[0]
    allv = np.concatenate(
        [
            [r["fuel_used"] - r["fuel_plan"] for r in d["rows"] if r["outcome"] == "landed"]
            for d in mc.values()
        ]
    )
    bins = np.linspace(np.percentile(allv, 0.2) - 20, np.percentile(allv, 99.8) + 20, 46)
    for mode, d in mc.items():
        v = np.array(
            [r["fuel_used"] - r["fuel_plan"] for r in d["rows"] if r["outcome"] == "landed"]
        )
        ax.hist(v, bins=bins, histtype="stepfilled", color=MODE_COLOR[mode], alpha=0.35, lw=0)
        ax.hist(
            v, bins=bins, histtype="step", color=MODE_COLOR[mode], lw=1.5, label=MODE_LABEL[mode]
        )
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set(title="Propellant used − planned optimum (kg)", ylabel="runs")
    ax.legend(loc="upper left")

    rows = mc["reguide"]["rows"] if "reguide" in mc else next(iter(mc.values()))["rows"]
    first = 1e3 * np.array([r["solve_wall"][0] for r in rows])
    re = (
        1e3 * np.concatenate([r["solve_wall"][1:] for r in rows])
        if "reguide" in mc
        else np.zeros(0)
    )
    ax = axes[1]
    ax.hist(first, bins=40, color=SERIES[2], histtype="stepfilled", alpha=0.85, lw=0)
    ax.set(title="Initial solve: 3-DOF search + SCvx + TVLQR (ms)", ylabel="solves")
    ax = axes[2]
    if len(re):
        ax.hist(re, bins=50, color=SERIES[0], histtype="stepfilled", alpha=0.85, lw=0)
        ax.axvline(1e3 * flight_delay, color=INK2, lw=0.9, ls=(0, (4, 3)))
        ax.annotate(
            f"compute budget {1e3 * flight_delay:.0f} ms",
            (1e3 * flight_delay, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(-3, -3),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK2,
        )
    ax.set(title="In-flight re-solve: SCvx + TVLQR (ms)", ylabel="solves")
    fig.suptitle(
        "Propellant and measured solve wall time (5 runs in parallel)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, out / "mc_fuel_time.png")


def fig_stress(stress: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for mode in ("oneshot", "reguide"):
        pts = sorted((s for s in stress if s["mode"] == mode), key=lambda s: s["scale"])
        if not pts:
            continue
        k = np.array([s["scale"] for s in pts])
        p = 100 * np.array([s["success_rate"] for s in pts])
        ci = 100 * np.array([s["success_rate_ci95"] for s in pts])
        ax.fill_between(k, ci[:, 0], ci[:, 1], color=MODE_COLOR[mode], alpha=0.15, lw=0)
        ax.plot(
            k,
            p,
            color=MODE_COLOR[mode],
            marker="o",
            ms=6,
            mec=SURFACE,
            mew=1.5,
            label=MODE_LABEL[mode],
        )
        ax.annotate(
            MODE_LABEL[mode],
            (k[-1], p[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK2,
        )
    runs = stress[0]["runs"]
    ax.set(
        xlabel="scale factor on unmodelled dispersions (1 = documented 3σ set)",
        ylabel="landings within limits (%)",
        title=f"Success rate vs dispersion scale ({runs} runs per point, 95 % CI)",
    )
    ax.set_xlim(right=ax.get_xlim()[1] + 0.75)
    ax.set_ylim(top=100.8)
    fig.tight_layout()
    _save(fig, out / "stress.png")


def fig_ablation(mc: dict[str, dict], vehicle: Vehicle, out: Path) -> None:
    label = {"vacuum": "vacuum guidance model", "aero": "guidance model with aero"}
    color = {"vacuum": SERIES[1], "aero": SERIES[0]}
    panels = [
        ("max_tilt", "Largest tilt in flight (deg)", 180 / np.pi),
        ("max_position_error", "Largest position error to the active plan (m)", 1.0),
        ("fuel_used", "Propellant used (kg)", 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), sharey=True)
    for ax, (key, title, k) in zip(axes, panels, strict=True):
        vals = {m: k * np.array([r[key] for r in d["rows"]]) for m, d in mc.items()}
        allv = np.concatenate(list(vals.values()))
        bins = np.linspace(np.percentile(allv, 0.1), np.percentile(allv, 99.9), 46)
        for m, v in vals.items():
            ax.hist(v, bins=bins, histtype="stepfilled", color=color[m], alpha=0.35, lw=0)
            ax.hist(v, bins=bins, histtype="step", color=color[m], lw=1.5, label=label[m])
        ax.set(title=title)
    limit = np.rad2deg(vehicle.tilt_max)
    axes[0].axvline(limit, color=INK2, lw=0.9, ls=(0, (4, 3)))
    axes[0].annotate(
        f"limit on the plan {limit:.0f}°",
        (limit, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(-4, -3),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8.5,
        color=INK2,
    )
    axes[0].set_ylabel("runs")
    axes[2].legend(loc="upper right")
    fig.suptitle(
        "What the guidance model knows: 1000 re-guided runs each, same dispersions",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, out / "mc_guidance_model.png")


def fig_envelope(env: dict, vehicle: Vehicle, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    fuel_max = vehicle.m_wet - vehicle.m_dry
    levels = np.linspace(4000.0, fuel_max, 9)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    v0 = env["v0"]

    def panel(ax: Axes, xs, ys, data, mirror: bool) -> None:
        code, fuel = data[..., 0], data[..., 1]
        feas = code == 2
        z = np.where(feas, fuel, np.nan)
        if mirror:
            ys = np.concatenate([-ys[:0:-1], ys])
            z = np.concatenate([z[:0:-1], z], axis=0)
            code = np.concatenate([code[:0:-1], code], axis=0)
        cf = ax.contourf(xs, ys, z, levels=levels, cmap=cmap, extend="min")
        ax.contour(xs, ys, z, levels=levels, colors=SURFACE, linewidths=0.6)
        ax.contourf(
            xs, ys, (code == 1).astype(float), levels=[0.5, 1.5], colors=[SERIES[1]], alpha=0.28
        )
        ax.contour(
            xs,
            ys,
            (code >= 1).astype(float),
            levels=[0.5],
            colors=[SERIES[1]],
            linewidths=1.2,
            linestyles=[(0, (4, 3))],
        )
        ax.contour(xs, ys, (code == 2).astype(float), levels=[0.5], colors=[INK], linewidths=1.4)
        return cf

    ax = axes[0]
    cf = panel(ax, env["ground_x"], env["ground_y"], env["ground"], mirror=True)
    ax.plot(0, 0, marker="s", ms=8, color=INK, zorder=6)
    ax.annotate("pad", (0, 0), xytext=(8, -4), textcoords="offset points", fontsize=9, color=INK)
    ax.annotate(
        "",
        xy=(v0[0] * 12, v0[1] * 12),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1.2},
    )
    ax.set(
        xlabel="initial x, downrange (m)",
        ylabel="initial y, cross-range (m)",
        title=f"Ground plane, initial altitude {float(env['h_nominal']):.0f} m",
    )
    ax.set_aspect("equal")

    ax = axes[1]
    panel(ax, env["vertical_x"], env["vertical_h"], env["vertical"], mirror=False)
    xs = env["vertical_x"]
    ax.plot(xs, np.abs(xs) * np.tan(vehicle.glide_slope), color=INK2, lw=0.9, ls=(0, (1, 2)))
    ax.annotate(
        "glide-slope cone",
        (xs[-1] * 0.98, abs(xs[-1]) * np.tan(vehicle.glide_slope)),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        color=INK2,
    )
    ax.plot(0, 0, marker="s", ms=8, color=INK, zorder=6, clip_on=False)
    ax.set(
        xlabel="initial x, downrange (m)",
        ylabel="initial altitude (m)",
        title="Vertical plane through the pad (y = 0)",
        ylim=(0, env["vertical_h"][-1]),
    )

    for ax in axes:
        ax.grid(visible=False)
    cbar = fig.colorbar(cf, ax=axes, shrink=0.9, pad=0.02)
    cbar.set_label("propellant to land (kg)", color=INK2)
    cbar.outline.set_visible(False)
    handles = [
        plt.Line2D([], [], color=INK, lw=1.4, label="6-DOF solution found (boundary)"),
        plt.Line2D(
            [],
            [],
            color=SERIES[1],
            lw=1.2,
            ls=(0, (4, 3)),
            label="3-DOF relaxation feasible boundary",
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            color=SERIES[1],
            alpha=0.28,
            lw=0,
            label="relaxation feasible, no 6-DOF solution found",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.45, -0.045))
    fig.suptitle(
        "Divert envelope: initial positions from which a landing exists, "
        f"v₀ = ({v0[0]:.0f}, {v0[1]:.0f}, {v0[2]:.0f}) m/s, "
        f"{fuel_max / 1e3:.0f} t usable propellant",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, out / "envelope.png")


def make_all(results: Path, out: Path) -> None:
    _style()
    vehicle = Vehicle()
    g = _load(results, "guidance.json")
    if g is not None:
        traj = dict(np.load(results / "guidance_trajectories.npz"))
        fig_trajectories(g, traj, vehicle, out)
        fig_profiles(g, traj, vehicle, out)
        fig_convergence(g, out)
        fig_lcvx(g, traj, vehicle, out)
    fig_closed_loop(vehicle, out)
    mc = {
        m: d
        for m in ("oneshot", "reguide")
        if (d := _load(results, f"mc_aero_{m}.json")) is not None
    }
    if mc:
        from pdg.closedloop import FlightConfig

        fig_mc_scatter(mc, out)
        fig_mc_touchdown(mc, out)
        fig_mc_fuel_time(mc, FlightConfig().compute_delay, out)
    ablation = {
        model: d
        for model in ("vacuum", "aero")
        if (d := _load(results, f"mc_{model}_reguide.json")) is not None
    }
    if len(ablation) == 2:
        fig_ablation(ablation, vehicle, out)
    stress = _load(results, "stress.json")
    if stress:
        fig_stress(stress, out)
    if (results / "envelope.npz").exists():
        fig_envelope(dict(np.load(results / "envelope.npz")), vehicle, out)
