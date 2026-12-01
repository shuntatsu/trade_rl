"""Exact range maxima across monotone and out-of-order publication clocks."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from trade_rl.data.features import multitimeframe as mtf


def _literal(raw: np.ndarray, valid: np.ndarray, starts: np.ndarray) -> np.ndarray:
    result = np.full(len(raw), np.datetime64("NaT", "ns"))
    for i in np.flatnonzero(valid):
        start = int(starts[i])
        if start < 0 or start > i:
            raise ValueError("feature source range is invalid")
        # Match the existing signed-ns comparison (including sentinel values).
        result.view(np.int64)[i] = max(
            int(v) for v in raw.view(np.int64)[start : i + 1]
        )
    return result


def _exact(a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("n", [0, 1, 9, 127, 8191, 8192, 8193, 16385])
@pytest.mark.parametrize("order", ["monotone", "late", "boundary", "sentinel"])
def test_publication_range_max_matches_independent_oracle(n: int, order: str) -> None:
    rng = np.random.default_rng(1644 + n)
    raw = np.cumsum(rng.integers(0, 8, n, dtype=np.int64)) - 100_000
    if n > 2:
        if order == "late":
            raw[n // 2] = 10**15
        elif order == "boundary":
            # Only the pair across the chunk boundary is descending.
            i = min(n - 1, 8193)
            raw[i] = raw[i - 1] - 1
        elif order == "sentinel":
            raw[n // 2] = np.iinfo(np.int64).min + 1
            raw[-1] = np.iinfo(np.int64).max
    valid = rng.integers(0, 2, n).astype(bool)
    starts = np.maximum(0, np.arange(n, dtype=np.int64) - rng.integers(0, 80, n))
    # Include backward starts, and garbage starts at invalid rows.
    starts[~valid] = np.iinfo(np.int64).max
    raw = raw.view("datetime64[ns]")
    expected = _literal(raw, valid, starts)
    _exact(mtf._dependency_available_at(raw, valid, starts), expected)
    for cut in (0, min(n, 23), min(n, 8192)):
        prefix = mtf._dependency_available_at(raw[:cut], valid[:cut], starts[:cut])
        _exact(prefix, expected[:cut])


@pytest.mark.parametrize("monotone", [True, False])
@pytest.mark.parametrize("bad", [-1, 6, np.iinfo(np.int64).max])
def test_valid_source_range_is_still_rejected(monotone: bool, bad: int) -> None:
    raw = np.arange(6, dtype=np.int64)
    if not monotone:
        raw[2] = 99
    valid = np.array([True, False, True, False, False, True])
    starts = np.array([0, -99, 1, -99, -99, bad], dtype=np.int64)
    with pytest.raises(ValueError, match="feature source range is invalid"):
        mtf._dependency_available_at(raw.view("datetime64[ns]"), valid, starts)


def test_monotone_publication_avoids_queue_and_retains_late_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = np.arange(20, dtype=np.int64)
    valid = np.ones(20, dtype=bool)
    starts = np.maximum(0, np.arange(20, dtype=np.int64) - 4)
    calls = 0

    def counted_deque():
        nonlocal calls
        calls += 1
        return deque()

    monkeypatch.setattr(mtf, "deque", counted_deque)
    _exact(
        mtf._dependency_available_at(raw.view("datetime64[ns]"), valid, starts),
        raw.view("datetime64[ns]"),
    )
    assert calls == 0
    raw[7] = 100
    _exact(
        mtf._dependency_available_at(raw.view("datetime64[ns]"), valid, starts),
        _literal(raw.view("datetime64[ns]"), valid, starts),
    )
    assert calls == 1


def test_strided_inputs_and_full_signed_ns_range() -> None:
    extreme = np.array(
        [
            np.iinfo(np.int64).min,
            np.iinfo(np.int64).min + 1,
            -1,
            0,
            1,
            np.iinfo(np.int64).max,
        ],
        dtype=np.int64,
    )
    raw = np.repeat(extreme, 2)[::2].view("datetime64[ns]")
    valid = np.repeat([False, True, True, True, False, True], 2)[::2]
    starts = np.repeat(np.array([0, 1, 0, 3, 99, 2], dtype=np.int64), 2)[::2]
    for values in (raw, raw[::-1]):
        _exact(
            mtf._dependency_available_at(values, valid, starts),
            _literal(values, valid, starts),
        )
    for a in (raw, valid, starts):
        a.setflags(write=False)
    _exact(
        mtf._dependency_available_at(raw, valid, starts), _literal(raw, valid, starts)
    )


def test_non_native_start_dtype_retains_original_conversion() -> None:
    raw = np.arange(5, dtype=np.int64).view("datetime64[ns]")
    valid = np.array([False, True, False, True, True])
    starts = np.array([np.nan, 0.9, np.nan, 1.9, 0.1], dtype=np.float64)
    _exact(
        mtf._dependency_available_at(raw, valid, starts), _literal(raw, valid, starts)
    )
    starts[3] = np.nan
    with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
        mtf._dependency_available_at(raw, valid, starts)


def test_publication_dispatch_does_not_scan_unused_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = np.arange(16385, dtype=np.int64)
    raw[-2] = np.iinfo(np.int64).max
    valid = np.zeros(raw.size, dtype=bool)
    starts = np.full(raw.size, -1, dtype=np.int64)
    seen: list[int] = []
    original = mtf._nondecreasing_publications

    def counted(values: np.ndarray) -> bool:
        seen.append(len(values))
        return original(values)

    monkeypatch.setattr(mtf, "_nondecreasing_publications", counted)
    empty = mtf._dependency_available_at(raw.view("datetime64[ns]"), valid, starts)
    assert np.isnat(empty).all()
    assert seen == []
    valid[7] = True
    starts[7] = 2
    result = mtf._dependency_available_at(raw.view("datetime64[ns]"), valid, starts)
    _exact(result, _literal(raw.view("datetime64[ns]"), valid, starts))
    assert seen == [8]
