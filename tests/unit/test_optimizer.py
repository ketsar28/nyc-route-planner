import numpy as np
import pytest

from planner.errors import PlannerError
from planner.optimizer import (
    FREE,
    Orders,
    Settings,
    build_route,
    follows_rules,
    manual_plan,
    optimize,
)
from planner.service import plan_routes
from planner.stops import sample_stops

# Depot di tengah, dua titik di kiri dan dua di kanan. Satu satuan jarak = 60 detik.
POINTS = np.array([[0, 0], [0, 1], [0, 2], [0, -1], [0, -2]], dtype=float)
MATRIX = (np.abs(POINTS[:, None, 1] - POINTS[None, :, 1]) * 60).astype(int)


def solve(orders=FREE, **changes):
    settings = Settings(**{"vehicles": 2, "search_seconds": 0.5, **changes})
    return optimize(MATRIX, settings, orders=orders)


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
    plan = optimize(MATRIX, Settings(2, search_seconds=0.5), on_solution=found.append)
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
    assert result.finish_saving > 15
    assert result.drive_saving > 0


def test_mengganti_depot_mengganti_rute(predictor, pool):
    """Aplikasi lama menampilkan rute basi setelah depot diganti."""
    stops, settings = sample_stops(pool, 10, 1), Settings(2, search_seconds=0.5)
    first, second = (
        plan_routes(predictor, tuple(predictor.zone_centers[zone]), stops, 9, 1, settings)
        for zone in (0, 8)
    )
    assert first.plan.drive_seconds != second.plan.drive_seconds


def test_depot_di_luar_kota_ditolak(predictor, pool):
    with pytest.raises(PlannerError, match="Depot"):
        plan_routes(predictor, (0, 0), sample_stops(pool, 3, 1), 9, 1, Settings(1))


def test_kendaraan_menunggu_sampai_titik_buka():
    orders = Orders(windows=(None, (600, 900), None, None))
    plan = solve(orders=orders)
    visit = next(v for route in plan.routes for v in route.visits if v.node == 2)
    assert visit.arrival + visit.wait_seconds >= 600
    assert visit.departure == visit.arrival + visit.wait_seconds
    assert not plan.skipped


def test_jam_tutup_mengubah_urutan():
    """Titik 2 lebih jauh, tetapi harus didatangi lebih dulu daripada titik di sisi lain."""
    orders = Orders(windows=(None, None, None, (0, 130)))
    plan = solve(vehicles=1, orders=orders)
    order = plan.routes[0].nodes[1:-1]
    assert not plan.skipped
    assert order.index(4) < order.index(2)


def test_titik_yang_tidak_terkejar_dilewati():
    plan = solve(orders=Orders(windows=(None, (0, 60), (-120, -60), None)))
    assert plan.skipped == [2, 3]


def test_muatan_tidak_melebihi_kapasitas():
    orders = Orders(loads=(3, 3, 3, 3))
    plan = solve(capacities=(9, 3), orders=orders)
    settings = Settings(2, capacities=(9, 3))
    assert not plan.skipped
    assert follows_rules(plan, settings, orders)
    assert sorted(len(route.visits) for route in plan.routes) == [1, 3]


def test_waktu_tempuh_mengikuti_jam_saat_ruas_dilalui():
    hourly = np.stack([MATRIX, MATRIX * 3])
    route = build_route(0, [2, 1], hourly, 3600)
    assert [visit.drive_seconds for visit in route.visits] == [120, 180]
    assert route.duration == 120 + 3600 + 180 + 3600 + 180


def test_jadwal_tetap_menepati_jam_tutup_saat_jalan_macet(predictor, pool):
    """Perhitungan ulang per jam tidak boleh membuat janji jam terlewat."""
    stops = sample_stops(pool, 25, 3).assign(load=1, opens=None, closes=None)
    stops.loc[:7, "opens"], stops.loc[:7, "closes"] = "10.00", "12.00"
    settings = Settings(3, service_seconds=300, capacities=(10, 10, 10), search_seconds=0.5)
    result = plan_routes(predictor, tuple(predictor.zone_centers[10]), stops, 8, 1, settings)
    orders = Orders((1,) * 25, tuple((7200, 14400) if i < 8 else None for i in range(25)))
    assert not result.plan.skipped
    assert follows_rules(result.plan, settings, orders)


def test_alasan_titik_dilewati(predictor, pool):
    stops = sample_stops(pool, 4, 1).assign(load=[50, 1, 1, 1], opens=None, closes=None)
    stops.loc[1, "closes"] = "08.00"
    stops.loc[2, "opens"] = "23.00"
    settings = Settings(2, capacities=(10, 10), search_seconds=0.5)
    result = plan_routes(predictor, tuple(predictor.zone_centers[10]), stops, 9, 1, settings)
    assert result.skip_reasons == {
        1: "muatannya melebihi kapasitas semua kendaraan",
        2: "jamnya sudah lewat saat armada berangkat",
        3: "baru buka setelah jam kerja selesai",
    }
    assert not result.comparable


def test_kapasitas_harus_sebanyak_kendaraan():
    with pytest.raises(PlannerError, match="kapasitas"):
        solve(capacities=(5,))
