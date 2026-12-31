"""Penyusunan rute armada dengan Google OR-Tools."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from planner.errors import PlannerError

DEPOT = 0
MAX_VEHICLES = 20

# Lebih mahal daripada rute mana pun, jadi titik hanya dilewati bila tidak ada jalan lain.
SKIP_PENALTY = 10_000_000

# Bobot selisih waktu selesai pada tujuan "seimbang".
BALANCE_WEIGHT = 100

GOALS = ("seimbang", "hemat")


@dataclass(frozen=True)
class Settings:
    """Aturan main untuk satu rencana rute. Semua waktu dalam detik."""

    vehicles: int
    service_seconds: int = 0
    shift_seconds: int = 8 * 3600
    max_stops: int | None = None
    goal: str = "seimbang"
    search_seconds: float = 2.0


@dataclass
class Visit:
    """Satu persinggahan. Waktu dihitung sejak kendaraan berangkat dari depot."""

    node: int
    arrival: int
    departure: int
    drive_seconds: int


@dataclass
class Route:
    vehicle: int
    visits: list[Visit] = field(default_factory=list)
    drive_seconds: int = 0
    duration: int = 0

    @property
    def nodes(self) -> list[int]:
        """Urutan node termasuk depot di awal dan akhir."""
        return [DEPOT, *(visit.node for visit in self.visits), DEPOT]


@dataclass
class Plan:
    routes: list[Route]
    skipped: list[int]

    @property
    def drive_seconds(self) -> int:
        """Total waktu di jalan untuk seluruh armada."""
        return sum(route.drive_seconds for route in self.routes)

    @property
    def finish_seconds(self) -> int:
        """Waktu sampai kendaraan terakhir kembali ke depot."""
        return max((route.duration for route in self.routes), default=0)


def build_route(vehicle: int, nodes: list[int], matrix: np.ndarray, service_seconds: int) -> Route:
    """Menghitung jadwal untuk urutan node (tanpa depot)."""
    route = Route(vehicle)
    clock, previous = 0, DEPOT
    for node in nodes:
        drive = int(matrix[previous, node])
        arrival = clock + drive
        route.visits.append(Visit(node, arrival, arrival + service_seconds, drive))
        route.drive_seconds += drive
        clock, previous = arrival + service_seconds, node
    if nodes:
        back = int(matrix[previous, DEPOT])
        route.drive_seconds += back
        route.duration = clock + back
    return route


def _check(matrix: np.ndarray, settings: Settings) -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
        raise PlannerError("Rute membutuhkan depot dan minimal satu titik.")
    if not 1 <= settings.vehicles <= MAX_VEHICLES:
        raise PlannerError(f"Jumlah kendaraan harus 1 sampai {MAX_VEHICLES}.")
    if settings.goal not in GOALS:
        raise PlannerError(f"Tujuan harus salah satu dari: {', '.join(GOALS)}.")
    if settings.service_seconds < 0 or settings.shift_seconds <= 0:
        raise PlannerError("Waktu bongkar dan batas jam kerja tidak boleh negatif.")
    if settings.max_stops is not None and settings.max_stops < 1:
        raise PlannerError("Batas titik per kendaraan minimal satu.")


def optimize(
    matrix: np.ndarray,
    settings: Settings,
    start: Plan | None = None,
    on_solution: Callable[[list[list[int]]], None] | None = None,
) -> Plan:
    """Membagi titik ke kendaraan dan mengurutkannya. Node 0 adalah depot.

    Titik yang tidak muat dalam batas jam kerja atau kapasitas dilaporkan di
    `skipped`, bukan menggagalkan seluruh rencana.

    `start` adalah rencana awal untuk diperbaiki. Pada tujuan "seimbang" dengan
    banyak kendaraan, pencarian dari nol mudah terjebak memakai sebagian armada
    saja, sedangkan dari rencana yang sudah terbagi rata hasilnya jauh lebih baik.

    `on_solution` dipanggil dengan urutan titik tiap kendaraan setiap kali pencarian
    menemukan susunan baru. Dipakai untuk merekam jalannya pencarian.
    """
    _check(matrix, settings)
    size = len(matrix)
    manager = pywrapcp.RoutingIndexManager(size, settings.vehicles, DEPOT)
    routing = pywrapcp.RoutingModel(manager)

    # Waktu bongkar dihitung saat meninggalkan titik, jadi masuk ke matriks jadwal.
    schedule = matrix.astype(int).copy()
    schedule[1:, :] += settings.service_seconds
    np.fill_diagonal(schedule, 0)

    drive_index = routing.RegisterTransitMatrix(matrix.astype(int).tolist())
    schedule_index = routing.RegisterTransitMatrix(schedule.tolist())
    routing.SetArcCostEvaluatorOfAllVehicles(drive_index)
    routing.AddDimension(schedule_index, 0, settings.shift_seconds, True, "Time")
    if settings.goal == "seimbang":
        routing.GetDimensionOrDie("Time").SetGlobalSpanCostCoefficient(BALANCE_WEIGHT)

    if settings.max_stops is not None:
        ones = routing.RegisterUnaryTransitVector([0] + [1] * (size - 1))
        routing.AddDimension(ones, 0, settings.max_stops, True, "Load")

    for node in range(1, size):
        routing.AddDisjunction([manager.NodeToIndex(node)], SKIP_PENALTY)

    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    search.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search.time_limit.FromMilliseconds(int(settings.search_seconds * 1000))

    if on_solution is not None:

        def report() -> None:
            found = []
            for vehicle in range(settings.vehicles):
                nodes, index = [], routing.NextVar(routing.Start(vehicle)).Value()
                while not routing.IsEnd(index):
                    nodes.append(manager.IndexToNode(index))
                    index = routing.NextVar(index).Value()
                found.append(nodes)
            on_solution(found)

        routing.AddAtSolutionCallback(report)

    solution = None
    if start is not None:
        routing.CloseModelWithParameters(search)
        nodes_by_vehicle = [[] for _ in range(settings.vehicles)]
        for route in start.routes:
            nodes_by_vehicle[route.vehicle] = route.nodes[1:-1]
        # None bila rencana awal melanggar batas jam kerja atau kapasitas.
        assignment = routing.ReadAssignmentFromRoutes(nodes_by_vehicle, True)
        if assignment is not None:
            solution = routing.SolveFromAssignmentWithParameters(assignment, search)
    if solution is None:
        solution = routing.SolveWithParameters(search)
    if solution is None:
        raise PlannerError("Tidak ada susunan rute yang memenuhi aturan ini.")

    routes, served = [], set()
    for vehicle in range(settings.vehicles):
        nodes, index = [], solution.Value(routing.NextVar(routing.Start(vehicle)))
        while not routing.IsEnd(index):
            nodes.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        served.update(nodes)
        if nodes:
            routes.append(build_route(vehicle, nodes, matrix, settings.service_seconds))
    return Plan(routes, [node for node in range(1, size) if node not in served])


def manual_plan(matrix: np.ndarray, points: np.ndarray, settings: Settings) -> Plan:
    """Pembanding: cara manual yang umum dipakai tanpa alat bantu.

    Titik dibagi rata per wilayah menurut arahnya dari depot, lalu tiap kendaraan
    selalu menuju titik terdekat berikutnya.
    """
    _check(matrix, settings)
    offset = np.asarray(points)[1:] - np.asarray(points)[DEPOT]
    by_angle = np.argsort(np.arctan2(offset[:, 0], offset[:, 1]), kind="stable") + 1

    routes = []
    for vehicle, group in enumerate(np.array_split(by_angle, settings.vehicles)):
        remaining, order, here = [int(node) for node in group], [], DEPOT
        while remaining:
            here = min(remaining, key=lambda node: matrix[here, node])
            remaining.remove(here)
            order.append(here)
        if order:
            routes.append(build_route(vehicle, order, matrix, settings.service_seconds))
    return Plan(routes, [])
