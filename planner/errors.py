"""Kesalahan yang pesannya aman dan berguna untuk ditampilkan ke pengguna."""


class PlannerError(ValueError):
    """Masukan tidak bisa diproses. Pesannya ditulis untuk pengguna."""


class BusyError(PlannerError):
    """Server sedang penuh. Permintaan yang sama bisa dicoba lagi nanti."""
