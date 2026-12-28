import pytest

from planner.predictor import DurationPredictor
from planner.stops import load_pool


@pytest.fixture(scope="session")
def predictor():
    return DurationPredictor()


@pytest.fixture(scope="session")
def pool():
    return load_pool()
