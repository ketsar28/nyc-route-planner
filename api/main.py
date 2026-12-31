"""REST API NYC Route Planner.

Jalankan dengan: uvicorn api.main:app --reload
Dokumentasi interaktif tersedia di /docs.
"""

from contextlib import asynccontextmanager
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import (
    Comparison,
    DurationRequest,
    DurationResponse,
    Point,
    RouteOut,
    RouteRequest,
    RouteResponse,
    VisitOut,
)
from planner.errors import BusyError, PlannerError
from planner.geo import distance_and_bearing
from planner.optimizer import Settings
from planner.places import PLACES, ZONE_NAMES
from planner.predictor import DurationPredictor
from planner.service import plan_routes


@lru_cache(maxsize=1)
def get_predictor() -> DurationPredictor:
    return DurationPredictor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_predictor()  # dimuat di awal, supaya permintaan pertama tidak menunggu
    yield


app = FastAPI(
    title="NYC Route Planner API",
    version="2.3.0",
    description="Prediksi durasi perjalanan dan penyusunan rute armada di New York City.",
    lifespan=lifespan,
)


@app.exception_handler(BusyError)
async def busy(_: Request, error: BusyError) -> JSONResponse:
    return JSONResponse(
        status_code=503, content={"detail": str(error)}, headers={"Retry-After": "30"}
    )


@app.exception_handler(PlannerError)
async def planner_error(_: Request, error: PlannerError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(error)})


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    # Nilai masukan tidak ikut dikirim balik: NaN tidak bisa ditulis sebagai JSON.
    detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def _pair(point: Point) -> tuple[float, float]:
    return point.latitude, point.longitude


@app.get("/health", tags=["Sistem"])
def health() -> dict[str, str]:
    """Memastikan layanan hidup dan model sudah termuat."""
    get_predictor()
    return {"status": "ok"}


@app.get("/v1/places", tags=["Referensi"])
def places() -> dict[str, dict[str, Point]]:
    """Tempat terkenal dan pusat zona beserta koordinatnya."""
    centers = zip(ZONE_NAMES, get_predictor().zone_centers, strict=True)
    return {
        "places": {n: Point(latitude=lat, longitude=lon) for n, (lat, lon) in PLACES.items()},
        "zones": {n: Point(latitude=lat, longitude=lon) for n, (lat, lon) in centers},
    }


@app.post("/v1/duration", tags=["Prediksi"])
def duration(body: DurationRequest) -> DurationResponse:
    """Memperkirakan durasi satu perjalanan beserta faktor yang memengaruhinya."""
    predictor, start, end = get_predictor(), _pair(body.start), _pair(body.end)
    hourly = predictor.hourly_profile(start, end, body.day)
    seconds = float(hourly[body.hour])
    distance = float(distance_and_bearing(np.array([start]), np.array([end]))[0][0])
    return DurationResponse(
        seconds=seconds,
        likely_seconds=predictor.likely_range(seconds, distance),
        distance_km=distance,
        factors=predictor.explain(start, end, body.hour, body.day),
        hourly_seconds=hourly.tolist(),
    )


@app.post("/v1/routes", tags=["Rute"])
def routes(body: RouteRequest) -> RouteResponse:
    """Membagi titik ke armada dan mengurutkan kunjungannya."""
    stops = pd.DataFrame([stop.model_dump() for stop in body.stops])
    settings = Settings(
        vehicles=body.vehicles,
        service_seconds=body.service_minutes * 60,
        shift_seconds=int(body.shift_hours * 3600),
        max_stops=body.max_stops,
        capacities=tuple(body.capacities),
        goal=body.goal,
        search_seconds=body.search_seconds,
    )
    result = plan_routes(get_predictor(), _pair(body.depot), stops, body.hour, body.day, settings)
    return RouteResponse(
        drive_seconds=result.plan.drive_seconds,
        finish_seconds=result.plan.finish_seconds,
        routes=[
            RouteOut(
                vehicle=route.vehicle,
                drive_seconds=route.drive_seconds,
                duration_seconds=route.duration,
                visits=[
                    VisitOut(
                        stop=visit.node - 1,
                        name=body.stops[visit.node - 1].name,
                        arrival_seconds=visit.arrival,
                        departure_seconds=visit.departure,
                        wait_seconds=visit.wait_seconds,
                    )
                    for visit in route.visits
                ],
            )
            for route in result.plan.routes
        ],
        skipped=[node - 1 for node in result.plan.skipped],
        skip_reasons=[result.skip_reasons[node] for node in result.plan.skipped],
        comparison=Comparison(
            manual_drive_seconds=result.manual.drive_seconds,
            manual_finish_seconds=result.manual.finish_seconds,
            drive_saving_percent=round(result.drive_saving, 1),
            finish_saving_percent=round(result.finish_saving, 1),
        )
        if result.comparable
        else None,
    )
