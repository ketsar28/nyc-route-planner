"""Bentuk permintaan dan jawaban REST API."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from planner.geo import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN
from planner.optimizer import MAX_VEHICLES
from planner.stops import MAX_LOAD, MAX_STOPS, MIN_STOPS, clean_name, minutes_of

Hour = Annotated[int, Field(ge=0, le=23, description="Jam berangkat, 0 sampai 23")]
Day = Annotated[int, Field(ge=0, le=6, description="0 = Senin, 6 = Minggu")]


class Strict(BaseModel):
    # Nama kolom yang salah ketik ditolak, bukan diam-diam diabaikan.
    model_config = ConfigDict(extra="forbid")


class Point(Strict):
    latitude: Annotated[float, Field(ge=LAT_MIN, le=LAT_MAX)]
    longitude: Annotated[float, Field(ge=LON_MIN, le=LON_MAX)]


Clock = Annotated[
    str, Field(pattern=r"^([01]?\d|2[0-3])[.:][0-5]\d$|^24[.:]00$", examples=["13.30"])
]


class Stop(Point):
    name: Annotated[str, Field(max_length=80), AfterValidator(clean_name)] = ""
    load: Annotated[int, Field(ge=0, le=MAX_LOAD, description="Muatan yang diantar")] = 1
    opens: Clock | None = Field(None, description="Jam paling awal boleh dilayani")
    closes: Clock | None = Field(None, description="Jam paling akhir mulai dilayani")

    @model_validator(mode="after")
    def _ordered(self) -> "Stop":
        if self.opens and self.closes and minutes_of(self.closes) <= minutes_of(self.opens):
            raise ValueError("closes harus setelah opens")
        return self


class DurationRequest(Strict):
    start: Point
    end: Point
    hour: Hour
    day: Day


class DurationResponse(BaseModel):
    seconds: float
    likely_seconds: tuple[float, float] = Field(
        description="Rentang yang memuat 8 dari 10 perjalanan"
    )
    distance_km: float = Field(description="Jarak garis lurus")
    factors: dict[str, float] = Field(description="Pengaruh tiap faktor dalam persen")
    hourly_seconds: list[float] = Field(description="Durasi bila berangkat pada jam 0 sampai 23")


class RouteRequest(Strict):
    depot: Point
    stops: Annotated[list[Stop], Field(min_length=MIN_STOPS, max_length=MAX_STOPS)]
    vehicles: Annotated[int, Field(ge=1, le=MAX_VEHICLES)] = 4
    hour: Hour = 9
    day: Day = 1
    service_minutes: Annotated[int, Field(ge=0, le=120)] = 5
    shift_hours: Annotated[float, Field(ge=1, le=16)] = 8
    max_stops: Annotated[int, Field(ge=1, le=MAX_STOPS)] | None = None
    capacities: Annotated[
        list[Annotated[int, Field(ge=1, le=MAX_LOAD)]],
        Field(max_length=MAX_VEHICLES, description="Muatan tiap kendaraan, kosong = tanpa batas"),
    ] = []
    goal: Literal["seimbang", "hemat"] = "seimbang"
    search_seconds: Annotated[float, Field(ge=0.1, le=10)] = 2


class VisitOut(BaseModel):
    stop: int = Field(description="Indeks pada daftar stops, mulai dari 0")
    name: str
    arrival_seconds: int = Field(description="Dihitung sejak berangkat dari depot")
    departure_seconds: int
    wait_seconds: int = Field(description="Lama menunggu sampai titik ini buka")


class RouteOut(BaseModel):
    vehicle: int
    drive_seconds: int
    duration_seconds: int
    visits: list[VisitOut]


class Comparison(BaseModel):
    manual_drive_seconds: int
    manual_finish_seconds: int
    drive_saving_percent: float
    finish_saving_percent: float


class RouteResponse(BaseModel):
    drive_seconds: int
    finish_seconds: int
    routes: list[RouteOut]
    skipped: list[int] = Field(description="Indeks titik yang tidak muat dalam aturan")
    skip_reasons: list[str] = Field(description="Alasannya, seurutan dengan skipped")
    comparison: Comparison | None = Field(
        description="Kosong bila ada titik yang dilewati atau cara manual melanggar aturan"
    )
