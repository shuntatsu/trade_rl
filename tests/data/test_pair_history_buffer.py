"""Owned native pair windows preserve chronological cross-asset numerics."""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec
from trade_rl.data.features import cross_asset as cross

_KINDS = (FeatureKind.ROLLING_CORRELATION_TO_BTC, FeatureKind.ROLLING_BETA_TO_BTC)


class _LegacySpec(FeatureSpec):
    pass


class _NativeIntSubclass(int):
    pass


def _events(
    kind, returns, available, ages, indices, lookback, minimum, *, legacy=False
):
    cls = _LegacySpec if legacy else FeatureSpec
    result = cross.calculate_cross_asset_feature_events(
        cls(kind.value, kind, lookback=lookback, min_periods=minimum),
        aligned_returns=returns,
        return_available=available,
        return_age_hours=ages,
        symbols=tuple(f"S{i}" for i in range(returns.shape[1])),
        reference_symbol="S0",
        return_event_indices=indices,
    )
    return result.values, result.valid, result.source_age_hours


def _exact(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()


def _literal(kind, returns, available, ages, indices, lookback, minimum):
    """Independent literal ordered histories and separately rounded moments."""
    n, m = returns.shape
    values = np.zeros((n, m), dtype=np.float64)
    valid = np.zeros((n, m), dtype=bool)
    source = np.zeros((n, m), dtype=np.float64)
    histories = [[] for _ in range(m)]
    seen = [-1] * m
    for i in range(n):
        fresh = [bool(available[i, j] and indices[i, j] > seen[j]) for j in range(m)]
        for j in range(m):
            if available[i, j]:
                seen[j] = int(indices[i, j])
        if not fresh[0]:
            continue
        for j in range(m):
            if not fresh[j]:
                continue
            histories[j].append((float(returns[i, j]), float(returns[i, 0])))
            pairs = histories[j][-lookback:]
            if len(pairs) < minimum:
                continue
            a = [p[0] for p in pairs]
            b = [p[1] for p in pairs]
            size = len(pairs)
            bm = math.fsum(b) / size
            bv = math.fsum((v - bm) ** 2 for v in b) / size
            if kind is FeatureKind.ROLLING_BETA_TO_BTC and bv <= 1e-12:
                continue
            am = math.fsum(a) / size
            if kind is FeatureKind.ROLLING_CORRELATION_TO_BTC:
                av = math.fsum((v - am) ** 2 for v in a) / size
                if math.sqrt(av) <= 1e-12 or math.sqrt(bv) <= 1e-12:
                    continue
            cov = (
                math.fsum((x - am) * (y - bm) for x, y in zip(a, b, strict=True)) / size
            )
            value = (
                cov / bv
                if kind is FeatureKind.ROLLING_BETA_TO_BTC
                else min(1.0, max(-1.0, cov / math.sqrt(av * bv)))
            )
            values[i, j] = value
            valid[i, j] = True
            source[i, j] = max(float(ages[i, j]), float(ages[i, 0]))
    return values, valid, source


def _inputs(n=240):
    rng = np.random.default_rng(1644)
    r = rng.normal(0.0, 0.02, (n, 4))
    idx = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], r.shape).copy()
    for j, period in enumerate((1, 2, 3, 5)):
        idx[:, j] //= period
        r[:, j] = r[idx[:, j], j]
    available = rng.random(r.shape) > 0.09
    idx[~available] = -1
    ages = np.where(available, rng.integers(0, 6, r.shape), 0.0).astype(np.float64)
    return r, available, ages, idx


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "lookback,minimum",
    [(1, 1), (3, 2), (24, 8), (96, 8), (257, 8), (10**30, 2), (4, 5)],
)
@pytest.mark.parametrize(
    "case",
    ["ordinary", "flat_ref", "flat_asset", "near", "strided", "endian", "float32"],
)
def test_history_exact_literal_and_prefix(kind, lookback, minimum, case):
    r, available, ages, idx = _inputs()
    if case == "flat_ref":
        r[:, 0] = 0.01
    elif case == "flat_asset":
        r[:, 2] = 0.0
    elif case == "near":
        r *= 1e-11
    elif case == "strided":
        r, available, ages, idx = (a[:, ::-1] for a in (r, available, ages, idx))
    elif case == "endian":
        r = r.astype(">f8")
    elif case == "float32":
        r = r.astype("float32")
    for a in (r, available, ages, idx):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (r, available, ages, idx))
    actual = _events(kind, r, available, ages, idx, lookback, minimum)
    _exact(actual, _literal(kind, r, available, ages, idx, lookback, minimum))
    _exact(
        actual, _events(kind, r, available, ages, idx, lookback, minimum, legacy=True)
    )
    _exact(
        _events(
            kind, r[:123], available[:123], ages[:123], idx[:123], lookback, minimum
        ),
        tuple(a[:123] for a in actual),
    )
    # No native index supplied: preserve the age-based direct-call behavior.
    _exact(
        _events(kind, r, available, ages, None, lookback, minimum),
        _events(kind, r, available, ages, None, lookback, minimum, legacy=True),
    )
    assert before == tuple(a.tobytes() for a in (r, available, ages, idx))


@pytest.mark.parametrize("kind", _KINDS)
def test_native_history_eliminates_pair_array_reconstruction(kind, monkeypatch):
    r, available, ages, idx = _inputs(80)
    original = np.asarray
    conversions = []

    def counted(values, *args, **kwargs):
        if isinstance(values, list) and values and isinstance(values[0], tuple):
            conversions.append(len(values))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(cross.np, "asarray", counted)
    actual = _events(kind, r, available, ages, idx, 7, 2)
    assert actual[1].any()
    assert conversions == []
    expected = _events(kind, r, available, ages, idx, 7, 2, legacy=True)
    assert conversions
    _exact(actual, expected)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("which", ["spec", "lookback", "minimum"])
def test_noncanonical_spec_preserves_list_path(kind, which, monkeypatch):
    r, available, ages, idx = _inputs(80)

    def forbidden(*args, **kwargs):
        raise AssertionError("noncanonical spec must retain original history")

    monkeypatch.setattr(cross, "_PairWindow", forbidden)
    lookback = _NativeIntSubclass(7) if which == "lookback" else 7
    minimum = _NativeIntSubclass(2) if which == "minimum" else 2
    actual = _events(
        kind, r, available, ages, idx, lookback, minimum, legacy=which == "spec"
    )
    expected = _events(kind, r, available, ages, idx, 7, 2, legacy=True)
    _exact(actual, expected)


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            arrays = fn()
        except Exception as exc:
            result = ("error", type(exc), str(exc))
        else:
            result = (
                "values",
                tuple((a.shape, a.dtype.str, a.tobytes()) for a in arrays),
            )
    return result, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "bad",
    [0.0, -0.0, math.ulp(0.0), math.inf, -math.inf, math.nan, 1e308, -1e308, "snan"],
)
def test_exception_warning_and_degenerate_priority(kind, bad):
    r = np.array(
        [
            [0.01, 0.02],
            [0.01, 0.03],
            [0.01, 0.05],
            [0.01, -0.03],
            [0.03, 0.01],
            [0.02, 0.04],
        ]
    )
    available = np.ones_like(r, dtype=bool)
    indices = np.broadcast_to(
        np.arange(len(r), dtype=np.int64)[:, None], r.shape
    ).copy()
    ages = np.zeros_like(r)
    for field in (0, 1):
        sample = r.copy()
        if bad == "snan":
            sample.view(np.uint64)[1, field] = 0x7FF0000000000001
        else:
            sample[1, field] = bad
        for missing in (False, True):
            mask = available.copy()
            mask[1, field] = not missing
            ids = indices.copy()
            ids[~mask] = -1
            for mode in ("raise", "warn", "ignore"):
                for lookback in (2, 4, 257):
                    assert _outcome(
                        lambda: _events(kind, sample, mask, ages, ids, lookback, 2),
                        mode,
                    ) == _outcome(
                        lambda: _events(
                            kind, sample, mask, ages, ids, lookback, 2, legacy=True
                        ),
                        mode,
                    )


@pytest.mark.parametrize("limit", [1, 2, 3, 17, 257, 4097, 10**30])
def test_owned_pair_window_bounds_order_and_bits(limit):
    history = cross._PairWindow(limit)
    pairs = []
    rng = np.random.default_rng(71)
    count = 4112 if limit == 4097 else 281
    for i in range(count):
        a, b = (float(v) for v in rng.normal(size=2))
        if i % 7 == 0:
            a = -0.0
        if i % 11 == 0:
            b = math.ulp(0.0)
        if i % 13 == 0:
            a = struct.unpack(">d", bytes.fromhex("7ff0000000000001"))[0]
        if i % 17 == 0:
            b = math.inf
        history.append(a, b)
        pairs.append((a, b))
        if len(pairs) > limit:
            del pairs[0]
        assert len(history) == len(pairs)
        assert len(history._pairs) <= min(limit, 2 * len(pairs))
        if i < 40 or i % 83 == 0 or i == count - 1:
            assert (
                history.sample().tobytes()
                == np.asarray(pairs, dtype=np.float64).tobytes()
            )


@pytest.mark.parametrize("kind", _KINDS)
def test_no_pair_buffer_until_reference_and_asset_are_both_fresh(kind, monkeypatch):
    returns = np.ones((20, 4), dtype=np.float64)
    available = np.ones_like(returns, dtype=bool)
    available[:, 0] = False
    indices = np.broadcast_to(
        np.arange(20, dtype=np.int64)[:, None], returns.shape
    ).copy()
    indices[~available] = -1

    def forbidden(*args):
        raise AssertionError("no pair consumed: no buffer")

    monkeypatch.setattr(cross, "_PairWindow", forbidden)
    actual = _events(
        kind, returns, available, np.zeros_like(returns), indices, 10**30, 2
    )
    assert not actual[1].any()
    _exact(
        actual,
        _events(
            kind,
            returns,
            available,
            np.zeros_like(returns),
            indices,
            10**30,
            2,
            legacy=True,
        ),
    )


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("bad", [math.inf, math.nan, "snan", 1e308])
def test_actual_long_window_preserves_first_validation_error(kind, bad):
    returns = np.column_stack(
        (np.linspace(0.01, 0.05, 271), np.linspace(0.02, -0.03, 271))
    )
    available = np.ones_like(returns, dtype=bool)
    ages = np.zeros_like(returns)
    ids = np.broadcast_to(np.arange(271, dtype=np.int64)[:, None], returns.shape).copy()
    for field in (0, 1):
        a = returns.copy()
        if bad == "snan":
            a.view(np.uint64)[263, field] = 0x7FF0000000000001
        else:
            a[263, field] = bad
        for mode in ("raise", "warn", "ignore"):
            assert _outcome(
                lambda: _events(kind, a, available, ages, ids, 257, 257), mode
            ) == _outcome(
                lambda: _events(kind, a, available, ages, ids, 257, 257, legacy=True),
                mode,
            )
