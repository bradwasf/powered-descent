import warnings

import pytest

from pdg.closedloop import Guidance
from pdg.params import Vehicle
from pdg.scenarios import scenarios


@pytest.fixture(autouse=True)
def _quiet_solver_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        yield


@pytest.fixture(scope="session")
def vehicle() -> Vehicle:
    return Vehicle()


@pytest.fixture(scope="session")
def guidance(vehicle: Vehicle) -> Guidance:
    return Guidance(vehicle)


@pytest.fixture(scope="session")
def nominal_x0(vehicle: Vehicle):
    return scenarios(vehicle)["nominal"]


@pytest.fixture(scope="session")
def nominal_solution(guidance: Guidance, nominal_x0):
    return guidance.initial(nominal_x0)
