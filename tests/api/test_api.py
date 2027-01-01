import copy
import json
from threading import BoundedSemaphore

import pytest
from fastapi.testclient import TestClient

from api.main import app
from planner import service
from planner.places import PLACES


def point(name):
    latitude, longitude = PLACES[name]
    return {"latitude": latitude, "longitude": longitude}


TRIP = {"start": point("Times Square"), "end": point("Bandara JFK"), "hour": 17, "day": 0}
ROUTE = {
    "depot": point("Penn Station"),
    "stops": [
        {"name": name, **point(name)}
        for name in ("SoHo", "Wall Street", "Astoria", "Yankee Stadium", "Union Square")
    ],
    "vehicles": 2,
    "search_seconds": 0.5,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_daftar_tempat(client):
    body = client.get("/v1/places").json()
    assert body["places"]["Bandara JFK"] == point("Bandara JFK")
    assert len(body["zones"]) == 15


def test_dokumentasi_openapi_tersedia(client):
    assert client.get("/docs").status_code == 200
    assert {"/v1/duration", "/v1/routes"} <= set(client.get("/openapi.json").json()["paths"])


def test_durasi(client, predictor):
    response = client.post("/v1/duration", json=TRIP)
    body = response.json()
    expected = predictor.predict(PLACES["Times Square"], PLACES["Bandara JFK"], 17, 0)[0]
    assert response.status_code == 200
    assert body["seconds"] == pytest.approx(expected)
    assert body["likely_seconds"][0] < body["seconds"] < body["likely_seconds"][1]
    assert len(body["hourly_seconds"]) == 24
    assert body["distance_km"] == pytest.approx(21.8, abs=0.3)
    assert "Jarak" in body["factors"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("hour",), 24),
        (("hour",), -1),
        (("day",), 7),
        (("hour",), "pagi"),
        (("start", "latitude"), -6.2),
        (("end", "longitude"), 106.8),
        (("end", "longitude"), None),
        (("jam",), 9),
    ],
)
def test_durasi_menolak_masukan_salah(client, path, value):
    body = copy.deepcopy(TRIP)
    target = body
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    response = client.post("/v1/duration", json=body)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_nan_ditolak_tanpa_galat_server(client):
    text = json.dumps({**TRIP, "start": {"latitude": float("nan"), "longitude": -73.98}})
    response = client.post(
        "/v1/duration", content=text, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


def test_rute_melayani_semua_titik(client):
    response = client.post("/v1/routes", json=ROUTE)
    body = response.json()
    assert response.status_code == 200
    visits = [visit for route in body["routes"] for visit in route["visits"]]
    assert sorted(visit["stop"] for visit in visits) == [0, 1, 2, 3, 4]
    assert all(visit["name"] == ROUTE["stops"][visit["stop"]]["name"] for visit in visits)
    assert body["skipped"] == []
    assert body["finish_seconds"] == max(route["duration_seconds"] for route in body["routes"])
    assert body["comparison"]["manual_drive_seconds"] > 0


def test_titik_yang_dilewati_dilaporkan(client):
    body = client.post("/v1/routes", json={**ROUTE, "vehicles": 1, "max_stops": 3}).json()
    assert len(body["skipped"]) == len(body["skip_reasons"]) == 2
    assert body["comparison"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"stops": []},
        {"stops": ROUTE["stops"] * 21},
        {"vehicles": 0},
        {"vehicles": 21},
        {"goal": "tercepat"},
        {"service_minutes": -1},
        {"search_seconds": 60},
        {"depot": {"latitude": 0, "longitude": 0}},
        {"capacities": [5]},
        {"stops": [{**stop, "opens": "13.00", "closes": "09.00"} for stop in ROUTE["stops"]]},
        {"stops": [{**stop, "opens": "siang"} for stop in ROUTE["stops"]]},
    ],
)
def test_rute_menolak_masukan_salah(client, changes):
    assert client.post("/v1/routes", json={**ROUTE, **changes}).status_code == 422


def test_metode_dan_alamat_yang_salah(client):
    assert client.get("/v1/routes").status_code == 405
    assert client.get("/v1/tidak-ada").status_code == 404


def test_rute_menepati_jam_dan_muatan(client):
    stops = [{**stop, "load": 2} for stop in ROUTE["stops"]]
    stops[0]["opens"] = "11.00"
    body = client.post("/v1/routes", json={**ROUTE, "stops": stops, "capacities": [6, 4]}).json()
    visits = [visit for route in body["routes"] for visit in route["visits"]]
    late = next(visit for visit in visits if visit["stop"] == 0)
    assert body["skipped"] == []
    assert late["arrival_seconds"] + late["wait_seconds"] >= (11 - 9) * 3600
    assert max(len(route["visits"]) for route in body["routes"]) <= 3


def test_server_penuh_menjawab_503(client, monkeypatch):
    monkeypatch.setattr(service, "_searches", BoundedSemaphore(1))
    monkeypatch.setattr(service, "MAX_WAIT", 0.01)
    with service._search_slot():
        response = client.post("/v1/routes", json=ROUTE)
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"


def test_kapasitas_raksasa_ditolak(client):
    response = client.post("/v1/routes", json={**ROUTE, "capacities": [10**30, 1]})
    assert response.status_code == 422
