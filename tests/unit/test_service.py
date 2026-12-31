from threading import BoundedSemaphore

import pytest

from planner import service
from planner.errors import BusyError


def test_pencarian_yang_melebihi_batas_ditolak(monkeypatch):
    slots = BoundedSemaphore(1)
    monkeypatch.setattr(service, "_searches", slots)
    monkeypatch.setattr(service, "MAX_WAIT", 0.01)
    with service._search_slot(), pytest.raises(BusyError), service._search_slot():
        pass
    # Setelah selesai, tempatnya kosong lagi, juga bila pencariannya gagal.
    with pytest.raises(ZeroDivisionError), service._search_slot():
        raise ZeroDivisionError
    assert slots.acquire(blocking=False)
