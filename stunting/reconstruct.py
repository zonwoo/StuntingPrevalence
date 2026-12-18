"""reconstruct.py — SATU-SATUNYA tempat h dipakai (rekonstruksi nilai level dari laju)."""


def reconstruct(y_last, rate, h):
    """ŷ = y_last + h * rate, di-clip ke [0, 100]."""
    return min(100.0, max(0.0, y_last + h * rate))
