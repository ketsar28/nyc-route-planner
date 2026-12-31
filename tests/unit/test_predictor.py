import json
from pathlib import Path

import numpy as np
import pytest

from planner.errors import PlannerError
from planner.places import PLACES, ZONE_NAMES
from planner.predictor import FACTOR_GROUPS, FEATURES, check_trip

TIMES_SQUARE, JFK = PLACES["Times Square"], PLACES["Bandara JFK"]
REFERENCE = json.loads((Path(__file__).parent / "acuan_prediksi.json").read_text())


@pytest.mark.parametrize("trip", REFERENCE)
def test_hasil_sama_dengan_saat_model_disimpan(predictor, trip):
    """Menjaga versi XGBoost atau perubahan fitur tidak diam-diam mengubah hasil."""
    seconds = predictor.predict(trip["start"], trip["end"], trip["hour"], trip["day"])[0]
    assert seconds == pytest.approx(trip["seconds"], abs=0.1)


def test_titik_yang_sama_tidak_butuh_waktu(predictor):
    assert predictor.predict(TIMES_SQUARE, TIMES_SQUARE, 9, 1)[0] == 0


def test_matriks_memakai_waktu_rata_rata(predictor):
    points = np.array([TIMES_SQUARE, JFK, PLACES["SoHo"]])
    matrices = predictor.hourly_matrices(points, 23, 6, 2)
    ratio = predictor.accuracy["mean_ratio"]
    assert matrices.shape == (2, 3, 3)
    assert (np.diagonal(matrices, axis1=1, axis2=2) == 0).all()
    sunday, monday = (
        predictor.predict(TIMES_SQUARE, JFK, hour, day)[0] for hour, day in ((23, 6), (0, 0))
    )
    assert matrices[0, 0, 1] == round(sunday * ratio)
    assert matrices[1, 0, 1] == round(monday * ratio), "lewat tengah malam berarti hari berikutnya"


def test_akurasi_yang_ditampilkan_masuk_akal(predictor):
    accuracy = predictor.accuracy
    assert accuracy["test_trips"] > 200_000
    assert accuracy["rmsle"] < 0.31
    assert accuracy["total_ratio"] == pytest.approx(1, abs=0.02)
    assert accuracy["inside_range"] == pytest.approx(0.8, abs=0.02)


def test_makin_jauh_makin_lama(predictor):
    """Titik di satu garis lurus ke JFK. Selisih kecil wajar, karena ada jalan bebas hambatan."""
    steps = np.linspace(0.05, 1, 12)[:, None]
    ends = np.array(TIMES_SQUARE) + steps * (np.array(JFK) - np.array(TIMES_SQUARE))
    seconds = predictor.predict(np.tile(TIMES_SQUARE, (12, 1)), ends, 9, 1)
    assert (seconds[1:] > seconds[:-1] * 0.9).all()
    assert seconds[-1] > 3 * seconds[0]


def test_profil_jam_sama_dengan_prediksi_satuan(predictor):
    profile = predictor.hourly_profile(TIMES_SQUARE, JFK, 0)
    assert len(profile) == 24
    assert profile[17] == pytest.approx(predictor.predict(TIMES_SQUARE, JFK, 17, 0)[0])
    assert profile[17] > profile[3], "sore hari kerja harus lebih lama daripada dini hari"


def test_penjelasan_faktor_mencakup_semua_fitur(predictor):
    assert sorted(name for names in FACTOR_GROUPS.values() for name in names) == sorted(FEATURES)
    factors = predictor.explain(TIMES_SQUARE, JFK, 17, 0)
    assert max(factors, key=factors.get) == "Jarak"
    assert sum(predictor.importance().values()) == pytest.approx(100)


def test_setiap_zona_punya_nama(predictor):
    assert len(ZONE_NAMES) == len(predictor.zone_centers)
    gap = np.abs(predictor.zone_centers - np.array(JFK)).sum(axis=1)
    assert ZONE_NAMES[gap.argmin()] == "Bandara JFK"


def test_rentang_lebih_lebar_untuk_perjalanan_pendek(predictor):
    near, far = (predictor.likely_range(600, km) for km in (0.5, 15))
    assert near[0] < far[0] < 600 < far[1] < near[1]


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
