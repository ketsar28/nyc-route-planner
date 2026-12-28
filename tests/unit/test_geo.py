import numpy as np
import pytest

from planner.geo import distance_and_bearing, distance_matrix, in_service_area
from planner.places import PLACES


def test_jarak_times_square_ke_jfk():
    start, end = np.array([PLACES["Times Square"]]), np.array([PLACES["Bandara JFK"]])
    distance, _ = distance_and_bearing(start, end)
    assert distance[0] == pytest.approx(21.8, abs=0.3)


@pytest.mark.parametrize(
    ("end", "bearing"), [((41, -74), 0), ((40, -73), 90), ((39, -74), 180), ((40, -75), -90)]
)
def test_arah_mata_angin(end, bearing):
    result = distance_and_bearing(np.array([[40.0, -74.0]]), np.array([end], float))[1][0]
    assert result == pytest.approx(bearing, abs=0.5)


def test_matriks_jarak_simetris():
    matrix = distance_matrix(np.array(list(PLACES.values())))
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 0)


def test_semua_tempat_di_dalam_wilayah():
    assert all(in_service_area(*point) for point in PLACES.values())
    assert not in_service_area(-6.2, 106.8)
    assert not in_service_area(float("nan"), -73.9)
