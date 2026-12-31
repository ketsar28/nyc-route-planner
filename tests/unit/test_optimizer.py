import numpy as np
import pytest

from planner.errors import PlannerError
from planner.optimizer import Settings, build_route, manual_plan, optimize
from planner.service import plan_routes
from planner.stops import sample_stops

# Depot di tengah, dua titik di kiri dan dua di kanan. Satu satuan jarak = 60 detik.
POINTS = np.array([[0, 0], [0, 1], [0, 2], [0, -1], [0, -2]], dtype=float)
MATRIX = (np.abs(POINTS[:, None, 1] - POINTS[None, :, 1]) * 60).astype(int)


def solve(**changes):
    return optimize(MATRIX, Settings(**{"vehicles": 2, "search_seconds": 0.2, **changes}))


def visited(plan):
    return sorted(node for route in plan.routes for node in route.nodes[1:-1])


def test_menemukan_rute_terbaik_yang_sudah_diketahui():
    plan = solve()
    assert {frozenset(route.nodes) for route in plan.routes} == {
        frozenset({0, 1, 2}),
        frozenset({0, 3, 4}),
    }
    assert plan.drive_seconds == 480
    assert plan.finish_seconds == 240


def test_waktu_bongkar_masuk_jadwal_tetapi_bukan_waktu_jalan():
    plan = solve(service_seconds=30)
    assert plan.drive_seconds == 480
    assert plan.finish_seconds == 240 + 2 * 30


def test_jadwal_tiap_titik_berurutan():
    route = build_route(0, [1, 2], MATRIX, 30)
    assert [(v.arrival, v.departure) for v in route.visits] == [(60, 90), (150, 180)]
    assert route.duration == 180 + 120
    assert route.drive_seconds == 240


def test_titik_yang_tidak_muat_dilaporkan():
    plan = solve(vehicles=1, max_stops=3)
    assert len(plan.skipped) == 1
    assert sorted(visited(plan) + plan.skipped) == [1, 2, 3, 4]


def test_batas_jam_kerja_dipatuhi():
    plan = solve(vehicles=1, shift_seconds=240)
    assert plan.finish_seconds <= 240
    assert plan.skipped


def test_setiap_susunan_baru_dilaporkan():
    found = []
    plan = optimize(MATRIX, Settings(2, search_seconds=0.2), on_solution=found.append)
    assert all(sorted(n for nodes in orders for n in nodes) == [1, 2, 3, 4] for orders in found)
    assert [route.nodes[1:-1] for route in plan.routes] in found


def test_kendaraan_kosong_tidak_dihitung():
    plan = solve(vehicles=5, goal="hemat")
    assert all(route.visits for route in plan.routes)
    assert visited(plan) == [1, 2, 3, 4]


def test_cara_manual_melayani_semua_titik():
    plan = manual_plan(MATRIX, POINTS, Settings(vehicles=3))
    assert visited(plan) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "changes",
    [
        {"vehicles": 0},
        {"vehicles": 21},
        {"goal": "acak"},
        {"service_seconds": -1},
        {"shift_seconds": 0},
        {"max_stops": 0},
    ],
)
def test_aturan_yang_salah_ditolak(changes):
    with pytest.raises(PlannerError):
        solve(**changes)


def test_butuh_minimal_satu_titik():
    with pytest.raises(PlannerError):
        optimize(np.zeros((1, 1)), Settings(vehicles=1))


@pytest.mark.parametrize(("count", "vehicles"), [(50, 4), (100, 8)])
def test_lebih_baik_dari_cara_manual(predictor, pool, count, vehicles):
    """100 titik dengan 8 kendaraan pernah kalah dari cara manual karena pencarian terjebak."""
    settings = Settings(vehicles, service_seconds=300, search_seconds=1)
    result = plan_routes(
        predictor, tuple(predictor.zone_centers[10]), sample_stops(pool, count, 42), 9, 1, settings
    )
    assert visited(result.plan) == list(range(1, count + 1))
    assert result.finish_saving > 5
    assert result.drive_saving > 0


def test_mengganti_depot_mengganti_rute(predictor, pool):
    """Aplikasi lama menampilkan rute basi setelah depot diganti."""
    stops, settings = sample_stops(pool, 10, 1), Settings(2, search_seconds=0.2)
    first, second = (
        plan_routes(predictor, tuple(predictor.zone_centers[zone]), stops, 9, 1, settings)
        for zone in (0, 8)
    )
    assert first.plan.drive_seconds != second.plan.drive_seconds


def test_depot_di_luar_kota_ditolak(predictor, pool):
    with pytest.raises(PlannerError, match="Depot"):
        plan_routes(predictor, (0, 0), sample_stops(pool, 3, 1), 9, 1, Settings(1))
