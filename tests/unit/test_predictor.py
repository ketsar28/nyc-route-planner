import json
from pathlib import Path

import numpy as np
import pytest

from planner.errors import PlannerError
from planner.places import PLACES, ZONE_NAMES
from planner.predictor import FACTOR_GROUPS, FEATURES, check_trip, likely_range, route_codes

TIMES_SQUARE, JFK = PLACES["Times Square"], PLACES["Bandara JFK"]
REFERENCE = json.loads((Path(__file__).parent / "acuan_prediksi.json").read_text())


@pytest.mark.parametrize("trip", REFERENCE)
def test_hasil_sama_dengan_model_asli(predictor, trip):
    """Acuan dihitung dari berkas pickle asli dengan scikit-learn 1.7.2 dan XGBoost 3.0.5."""
    seconds = predictor.predict(trip["start"], trip["end"], trip["hour"], trip["day"])[0]
    assert seconds == pytest.approx(trip["seconds"], abs=0.1)


def test_kode_jalur_mencakup_semua_pasangan_zona():
    codes = route_codes(15)
    assert sorted(codes.ravel()) == list(range(225))
    # Urutan abjad: "0_0", "0_1", "0_10", ... Encoder lama tidak punya "2_9".
    assert [codes[0, 0], codes[0, 1], codes[0, 10], codes[2, 9]] == [0, 1, 2, 119]


def test_titik_yang_sama_tidak_butuh_waktu(predictor):
    assert predictor.predict(TIMES_SQUARE, TIMES_SQUARE, 9, 1)[0] == 0


def test_matriks_sama_dengan_prediksi_satuan(predictor):
    points = np.array([TIMES_SQUARE, JFK, PLACES["SoHo"]])
    matrix = predictor.matrix(points, 9, 1)
    assert matrix.shape == (3, 3)
    assert (np.diag(matrix) == 0).all()
    assert matrix[0, 1] == round(predictor.predict(TIMES_SQUARE, JFK, 9, 1)[0])
    assert matrix[1, 0] == round(predictor.predict(JFK, TIMES_SQUARE, 9, 1)[0])


def test_profil_jam_sama_dengan_prediksi_satuan(predictor):
    profile = predictor.hourly_profile(TIMES_SQUARE, JFK, 0)
    assert len(profile) == 24
    assert profile[17] == pytest.approx(predictor.predict(TIMES_SQUARE, JFK, 17, 0)[0])
    assert profile[17] > profile[3], "sore hari kerja harus lebih lama daripada dini hari"


def test_penjelasan_faktor_mencakup_semua_fitur(predictor):
    assert sorted(name for names in FACTOR_GROUPS.values() for name in names) == sorted(
        set(FEATURES) - {"vendor_id", "passenger_count"}
    )
    factors = predictor.explain(TIMES_SQUARE, JFK, 17, 0)
    assert max(factors, key=factors.get) == "Jarak"
    assert sum(predictor.importance().values()) == pytest.approx(100)


def test_setiap_zona_punya_nama(predictor):
    assert len(ZONE_NAMES) == len(predictor.zone_centers)
    assert ZONE_NAMES[predictor.zones(np.array([JFK]))[0]] == "Bandara JFK"


def test_rentang_mengapit_perkiraan():
    low, high = likely_range(600)
    assert low < 600 < high


@pytest.mark.parametrize(
    ("start", "end", "hour", "day", "message"),
    [
        ((0, 0), JFK, 9, 1, "Titik jemput"),
        (JFK, (-6.2, 106.8), 9, 1, "Titik tujuan"),
        (JFK, TIMES_SQUARE, 24, 1, "Jam"),
        (JFK, TIMES_SQUARE, 9, 7, "Hari"),
    ],
)
def test_masukan_yang_salah_ditolak(start, end, hour, day, message):
    with pytest.raises(PlannerError, match=message):
        check_trip(start, end, hour, day)
