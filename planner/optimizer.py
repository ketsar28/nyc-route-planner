"""Penyusunan rute armada dengan Google OR-Tools."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from planner.errors import PlannerError
from planner.polish import polish

DEPOT = 0
MAX_VEHICLES = 20

# Lebih mahal daripada rute mana pun, jadi titik hanya dilewati bila tidak ada jalan lain.
SKIP_PENALTY = 10_000_000

# Bobot selisih waktu selesai pada tujuan "seimbang".
BALANCE_WEIGHT = 100

# Bagian waktu pencarian untuk OR-Tools. Sisanya untuk merapikan hasilnya.
FIRST_SHARE = 0.3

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
    capacities: tuple[int, ...] = ()  # muatan tiap kendaraan, kosong berarti tanpa batas


@dataclass(frozen=True)
class Orders:
    """Permintaan khusus tiap titik, diurutkan menurut node 1, 2, dan seterusnya.

    `windows` berisi (paling awal, paling akhir) kendaraan boleh mulai melayani,
    dalam detik sejak berangkat dari depot. None berarti bebas.
    """

    loads: tuple[int, ...] = ()
    windows: tuple[tuple[int, int] | None, ...] = ()

    def load(self, node: int) -> int:
        return self.loads[node - 1] if self.loads else 1

    def window(self, node: int) -> tuple[int, int] | None:
        return self.windows[node - 1] if self.windows else None


FREE = Orders()


@dataclass
class Visit:
    """Satu persinggahan. Waktu dihitung sejak kendaraan berangkat dari depot."""

    node: int
    arrival: int
    departure: int
    drive_seconds: int
    wait_seconds: int = 0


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


def read_capacities(text: str, vehicles: int) -> tuple[int, ...]:
    """Kapasitas dari teks: "100" untuk semua kendaraan, atau "100, 80, 60" satu per satu."""
    parts = [part for part in re.split(r"[,;\s]+", text or "") if part]
    if not parts:
        return ()
    # Panjangnya ikut dibatasi, karena Python menolak mengubah ribuan angka sekaligus.
    if not all(re.fullmatch("[0-9]{1,7}", part) and 0 < int(part) <= 1_000_000 for part in parts):
        raise PlannerError("Kapasitas harus bilangan bulat, misalnya 100 atau 100, 80, 60.")
    if len(parts) == 1:
        parts *= vehicles
    if len(parts) != vehicles:
        raise PlannerError(
            f"Ada {vehicles} kendaraan, tetapi kapasitasnya {len(parts)}. "
            "Isi satu angka untuk semua, atau satu angka per kendaraan."
        )
    return tuple(int(part) for part in parts)


def travel_time(matrix: np.ndarray, start: int, end: int, clock: int) -> int:
    """Waktu tempuh bila berangkat `clock` detik setelah armada mulai.

    Matriks tiga dimensi berisi satu lapis untuk setiap jam sejak armada mulai.
    """
    if matrix.ndim == 2:
        return int(matrix[start, end])
    return int(matrix[min(clock // 3600, len(matrix) - 1), start, end])


def build_route(
    vehicle: int,
    nodes: list[int],
    matrix: np.ndarray,
    service_seconds: int,
    orders: Orders = FREE,
) -> Route:
    """Menghitung jadwal untuk urutan node (tanpa depot)."""
    route = Route(vehicle)
    clock, previous = 0, DEPOT
    for node in nodes:
        drive = travel_time(matrix, previous, node, clock)
        arrival = clock + drive
        window = orders.window(node)
        wait = max(0, window[0] - arrival) if window else 0
        clock, previous = arrival + wait + service_seconds, node
        route.visits.append(Visit(node, arrival, clock, drive, wait))
        route.drive_seconds += drive
    if nodes:
        back = travel_time(matrix, previous, DEPOT, clock)
        route.drive_seconds += back
        route.duration = clock + back
    return route


def retime(plan: Plan, matrix: np.ndarray, settings: Settings, orders: Orders = FREE) -> Plan:
    """Urutan yang sama dengan jadwal yang dihitung ulang memakai matriks lain."""
    routes = [
        build_route(route.vehicle, route.nodes[1:-1], matrix, settings.service_seconds, orders)
        for route in plan.routes
    ]
    return Plan(routes, plan.skipped)


def follows_rules(plan: Plan, settings: Settings, orders: Orders = FREE) -> bool:
    """True bila jadwalnya menepati jam kerja, jam tiap titik, dan muatan kendaraan."""
    for route in plan.routes:
        if route.duration > settings.shift_seconds:
            return False
        if settings.capacities:
            carried = sum(orders.load(visit.node) for visit in route.visits)
            if carried > settings.capacities[route.vehicle]:
                return False
        for visit in route.visits:
            window = orders.window(visit.node)
            if window and visit.arrival + visit.wait_seconds > window[1]:
                return False
    return True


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
    if settings.capacities and (
        len(settings.capacities) != settings.vehicles or min(settings.capacities) < 1
    ):
        raise PlannerError("Isi satu kapasitas untuk setiap kendaraan, minimal 1.")


def optimize(
    matrix: np.ndarray,
    settings: Settings,
    start: Plan | None = None,
    on_solution: Callable[[list[list[int]]], None] | None = None,
    orders: Orders = FREE,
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
    shift = settings.shift_seconds
    # Kendaraan hanya boleh menunggu bila ada titik yang punya jam tertentu.
    routing.AddDimension(schedule_index, shift if orders.windows else 0, shift, True, "Time")
    time = routing.GetDimensionOrDie("Time")
    if settings.goal == "seimbang":
        time.SetGlobalSpanCostCoefficient(BALANCE_WEIGHT)

    if settings.max_stops is not None:
        ones = routing.RegisterUnaryTransitVector([0] + [1] * (size - 1))
        routing.AddDimension(ones, 0, settings.max_stops, True, "Stops")
    if settings.capacities:
        loads = routing.RegisterUnaryTransitVector([0, *map(orders.load, range(1, size))])
        routing.AddDimensionWithVehicleCapacity(loads, 0, list(settings.capacities), True, "Load")

    for node in range(1, size):
        index = manager.NodeToIndex(node)
        routing.AddDisjunction([index], SKIP_PENALTY)
        if window := orders.window(node):
            if window[1] < 0 or window[0] > shift:
                routing.VehicleVar(index).SetValues([-1])  # tidak mungkin dilayani
            else:
                time.CumulVar(index).SetRange(max(0, window[0]), min(shift, window[1]))

    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    search.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    # Merapikan hanya berlaku bila tidak ada janji jam, yang urutannya jauh lebih terikat.
    share = 1 if orders.windows else FIRST_SHARE
    search.time_limit.FromMilliseconds(max(50, int(settings.search_seconds * share * 1000)))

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

    found = []
    for vehicle in range(settings.vehicles):
        nodes, index = [], solution.Value(routing.NextVar(routing.Start(vehicle)))
        while not routing.IsEnd(index):
            nodes.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        found.append(nodes)
    if share < 1:
        found = polish(
            found,
            matrix,
            settings.service_seconds,
            settings.search_seconds * (1 - share),
            balanced=settings.goal == "seimbang",
            shift=shift,
            max_stops=settings.max_stops,
            loads=[0, *map(orders.load, range(1, size))],
            capacities=settings.capacities,
            on_better=on_solution,
        )

    served = {node for nodes in found for node in nodes}
    routes = [
        build_route(vehicle, nodes, matrix, settings.service_seconds, orders)
        for vehicle, nodes in enumerate(found)
        if nodes
    ]
    return Plan(routes, [node for node in range(1, size) if node not in served])


def manual_plan(
    matrix: np.ndarray, points: np.ndarray, settings: Settings, orders: Orders = FREE
) -> Plan:
    """Pembanding: cara manual yang umum dipakai tanpa alat bantu.

    Titik dibagi rata per wilayah menurut arahnya dari depot, lalu tiap kendaraan
    selalu menuju titik terdekat berikutnya. Jam dan muatan titik tidak diperhatikan.
    """
    typical = matrix if matrix.ndim == 2 else matrix.mean(axis=0)
    _check(typical, settings)
    offset = np.asarray(points)[1:] - np.asarray(points)[DEPOT]
    by_angle = np.argsort(np.arctan2(offset[:, 0], offset[:, 1]), kind="stable") + 1

    routes = []
    for vehicle, group in enumerate(np.array_split(by_angle, settings.vehicles)):
        remaining, order, here = [int(node) for node in group], [], DEPOT
        while remaining:
            here = min(remaining, key=lambda node: typical[here, node])
            remaining.remove(here)
            order.append(here)
        if order:
            routes.append(build_route(vehicle, order, matrix, settings.service_seconds, orders))
    return Plan(routes, [])
