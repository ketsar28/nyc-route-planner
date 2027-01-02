import pytest

from planner import addresses, limits
from planner.errors import BusyError, PlannerError
from planner.limits import Quota
from planner.optimizer import read_capacities


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def test_jatah_habis_lalu_terisi_lagi():
    clock = Clock()
    quota = Quota(3, 60, clock)
    quota.take("a", 2)
    quota.take("a")
    with pytest.raises(BusyError):
        quota.take("a")
    quota.take("b")  # pengunjung lain tidak ikut terhenti
    clock.now = 60
    quota.take("a", 3)


def test_catatan_lama_dibuang(monkeypatch):
    monkeypatch.setattr(limits, "MAX_KEYS", 5)
    clock = Clock()
    quota = Quota(1, 60, clock)
    for number in range(5):
        quota.take(str(number))
    clock.now = 61
    quota.take("baru")
    assert list(quota._used) == ["baru"]


def test_daftar_alamat_yang_melebihi_batas_ditolak(monkeypatch):
    monkeypatch.setattr(addresses, "MAX_WAIT", 0.01)
    monkeypatch.setattr(addresses, "find", lambda text: None)
    for _ in range(addresses.MAX_LISTS):
        addresses._lists.acquire()
    try:
        with pytest.raises(BusyError):
            addresses.find_all(["350 5th Ave"])
    finally:
        for _ in range(addresses.MAX_LISTS):
            addresses._lists.release()
    assert addresses.find_all(["350 5th Ave"]) == [None]


@pytest.mark.parametrize("text", ["9" * 5000, "²", "٣", "-5", "1e9", "0", "1000001"])
def test_kapasitas_aneh_ditolak(text):
    with pytest.raises(PlannerError, match="bilangan bulat"):
        read_capacities(text, 1)
