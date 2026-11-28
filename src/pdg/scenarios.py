from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pdg import quat
from pdg.params import Vehicle, make_state

Array = NDArray[np.floating]


def retrograde(v: Array) -> Array:
    return quat.from_body_z(-np.asarray(v, dtype=float))


def scenarios(vehicle: Vehicle) -> dict[str, Array]:
    m = vehicle.m_wet
    v_nom = np.array([-15.0, 0.0, -75.0])
    v_cross = np.array([-25.0, 0.0, -70.0])
    v_oop = np.array([0.0, 30.0, -70.0])
    return {
        "nominal": make_state(m, [400.0, 0.0, 1500.0], v_nom, retrograde(v_nom)),
        "crossrange": make_state(m, [300.0, 600.0, 1400.0], v_cross, retrograde(v_cross)),
        "high_tilt": make_state(
            m,
            [200.0, 0.0, 1300.0],
            [-10.0, 0.0, -70.0],
            quat.exp(np.deg2rad([0.0, 18.0, 0.0])),
            np.deg2rad([3.0, -4.0, 2.0]),
        ),
        "out_of_plane": make_state(m, [400.0, 200.0, 1500.0], v_oop, retrograde(v_oop)),
    }


NOMINAL = "nominal"
