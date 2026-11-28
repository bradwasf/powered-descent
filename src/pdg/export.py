from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pdg import montecarlo
from pdg.closedloop import FlightConfig, FlightLog, Guidance, fly
from pdg.params import IM, IQ, IR, IV, Vehicle
from pdg.scenarios import NOMINAL, scenarios
from pdg.truth import Environment

SAMPLE_EVERY = 2


def _flight(
    name: str, note: str, mode: str, log: FlightLog, vehicle: Vehicle, wind: list[float]
) -> dict:
    idx = np.unique(np.r_[np.arange(0, len(log.t), SAMPLE_EVERY), len(log.t) - 1])
    x = log.x[idx]
    thrust = log.thrust[idx]
    mag = np.linalg.norm(thrust, axis=1)
    plans = []
    for plan in log.plans:
        step = max(len(plan.tg) // 60, 1)
        pts = np.vstack([plan.Xg[::step, IR], plan.Xg[-1:, IR]])
        plans.append({"t0": round(plan.t0, 3), "pts": np.round(pts, 1).ravel().tolist()})
    td = log.touchdown
    return {
        "name": name,
        "note": note,
        "mode": mode,
        "success": bool(log.success),
        "violations": list(log.violations),
        "touchdown": {
            "time": round(td["time"], 2),
            "miss": round(td["lateral_position"], 2),
            "vz": round(td["vertical_speed"], 2),
            "vlat": round(td["lateral_speed"], 2),
            "tilt": round(float(np.rad2deg(td["tilt"])), 2),
            "rate": round(float(np.rad2deg(td["angular_rate"])), 2),
        },
        "wind": [round(w, 1) for w in wind],
        "replans": len(log.plans) - 1,
        "plans": plans,
        "t": np.round(log.t[idx], 3).tolist(),
        "pos": np.round(x[:, IR], 2).ravel().tolist(),
        "vel": np.round(x[:, IV], 2).ravel().tolist(),
        "quat": np.round(x[:, IQ], 5).ravel().tolist(),
        "mass": np.round(x[:, IM], 0).tolist(),
        "throttle": np.round(mag / vehicle.thrust_max, 3).tolist(),
        "gimbal": np.round(thrust[:, :2] / mag[:, None], 4).ravel().tolist(),
    }


def write(results: Path, out: Path, seed: int = 2024) -> None:
    vehicle = Vehicle()
    guidance = Guidance(vehicle)
    flights = []

    log = fly(
        guidance,
        Environment(),
        scenarios(vehicle)[NOMINAL],
        np.random.default_rng(0),
        FlightConfig(),
    )
    flights.append(
        _flight(
            "Nominal",
            "Nominal vehicle and atmosphere, no wind",
            "reguide",
            log,
            vehicle,
            [0.0, 0.0],
        )
    )

    def add(mode: str, index: int, name: str, note: str) -> None:
        mc = montecarlo.MonteCarloConfig(seed=seed)
        flight = FlightConfig(reguide=mode == "reguide")
        lg, draws, _ = montecarlo.run_case(guidance, mc, flight, index, record=True)
        flights.append(
            _flight(
                name,
                f"{note} (Monte Carlo run {index})",
                mode,
                lg,
                vehicle,
                [draws["wind_x"], draws["wind_y"]],
            )
        )

    path = results / "mc_aero_reguide.json"
    if path.exists():
        rows = json.loads(path.read_text())["rows"]
        landed = [r for r in rows if r["outcome"] == "landed"]
        miss = np.array([r["lateral_position"] for r in landed])
        typical = landed[int(np.argmin(np.abs(miss - np.median(miss))))]
        divert = max(rows, key=lambda r: np.hypot(r["draws"]["pos_x"], r["draws"]["pos_y"]))
        windy = max(rows, key=lambda r: np.hypot(r["draws"]["wind_x"], r["draws"]["wind_y"]))
        failed = [r for r in rows if not r["success"]]
        worst = failed[0] if failed else max(landed, key=lambda r: r["lateral_position"])
        add(
            "reguide",
            typical["index"],
            "MC: median miss",
            "Dispersed run with the median touchdown miss",
        )
        add(
            "reguide",
            divert["index"],
            "MC: largest initial offset",
            "Largest dispersed initial position",
        )
        worst_note = (
            "A run that failed the touchdown criteria"
            if failed
            else "Largest touchdown miss in the campaign"
        )
        if windy["index"] == worst["index"]:
            worst_note += ", which is also the run with the strongest steady wind"
        else:
            add(
                "reguide",
                windy["index"],
                "MC: strongest wind",
                "Strongest steady wind in the campaign",
            )
        add("reguide", worst["index"], "MC: worst run", worst_note)
        add(
            "oneshot",
            worst["index"],
            "Same case, no re-guidance",
            "The worst run again with one-shot guidance + TVLQR only",
        )

    data = {
        "vehicle": {
            "length": vehicle.length,
            "radius": 0.5 * vehicle.diameter,
            "cg_above_gimbal": vehicle.cg_above_gimbal,
            "glide_slope_deg": float(np.rad2deg(vehicle.glide_slope)),
            "m_dry": vehicle.m_dry,
            "m_wet": vehicle.m_wet,
            "pad_limit": FlightConfig().limits.lateral_position,
        },
        "flights": flights,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB, {len(flights)} flights)")
