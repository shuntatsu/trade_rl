"""Exact variance reuse in price/volume and cross-asset correlation windows."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec
from trade_rl.data.features import core, cross_asset, numerics

_EPS = 1e-12


def _correlation(left: list[float], right: list[float]) -> float:
    lm = math.fsum(left) / len(left)
    rm = math.fsum(right) / len(right)
    lv = math.fsum((x - lm) ** 2 for x in left) / len(left)
    rv = math.fsum((x - rm) ** 2 for x in right) / len(right)
    denominator = math.sqrt(lv * rv)
    if denominator == 0.0:
        raise ValueError("portable correlation requires non-zero variance")
    cov = math.fsum(
        (x - lm) * (y - rm) for x, y in zip(left, right, strict=True)
    ) / len(left)
    return cov / denominator


def _std(values: list[float]) -> float:
    center = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - center) ** 2 for v in values) / len(values))


def _exact(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes()


def _price_volume(close, volume, present, active, lookback):
    n = len(close)
    return core.calculate_feature_events(
        FeatureSpec("pv", FeatureKind.PRICE_VOLUME_CORRELATION, lookback=lookback),
        open_price=close,
        high=close,
        low=close,
        close=close,
        volume=volume,
        funding_rate=np.zeros(n),
        funding_available=np.zeros(n, dtype=bool),
        row_present=present,
        active=active,
    )


def _price_oracle(close, volume, present, active, lookback):
    n = len(close)
    values = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    starts = np.full(n, -1, dtype=np.int64)
    for end in range(lookback, n):
        start = end - lookback
        if not all(present[start : end + 1] & active[start : end + 1]):
            continue
        prices = [math.log(float(v)) for v in close[start : end + 1]]
        volumes = [math.log(max(float(v), _EPS)) for v in volume[start : end + 1]]
        left = [b - a for a, b in zip(prices[:-1], prices[1:], strict=True)]
        right = [b - a for a, b in zip(volumes[:-1], volumes[1:], strict=True)]
        values[end] = (
            0.0
            if _std(left) <= _EPS or _std(right) <= _EPS
            else min(1.0, max(-1.0, _correlation(left, right)))
        )
        valid[end] = True
        starts[end] = start
    return values, valid, starts


@pytest.mark.parametrize("lookback", [1, 2, 24, 96, 4097])
@pytest.mark.parametrize("case", ["ordinary", "flat", "near", "floor", "extreme"])
def test_price_volume_correlation_exact_window_and_prefix(lookback, case):
    n = 4102 if lookback == 4097 else 170
    t = np.arange(n, dtype=np.float64)
    close = 100 * np.exp(0.001 * t + 0.01 * np.sin(t / 5))
    volume = 50 * np.exp(0.0002 * t + 0.02 * np.cos(t / 7))
    if case == "flat":
        close.fill(100)
    elif case == "near":
        close = 1.0 + 1e-12 * np.sin(t)
    elif case == "floor":
        volume[::3] = 0.0
        volume[1::3] = -1.0
    elif case == "extreme":
        close[::3] = math.ulp(0.0)
        close[1::3] = np.finfo(np.float64).max
        volume[::3] = np.finfo(np.float64).max
    present = np.ones(n, dtype=bool)
    active = present.copy()
    if lookback != 4097:
        present[14] = False
        active[27] = False
    with np.errstate(all="raise"):
        actual = _price_volume(close, volume, present, active, lookback)
        _exact(actual, _price_oracle(close, volume, present, active, lookback))
        cut = n - 2
        _exact(
            _price_volume(
                close[:cut], volume[:cut], present[:cut], active[:cut], lookback
            ),
            tuple(v[:cut] for v in actual),
        )


def _cross(returns, available, ages, indices, lookback, minimum):
    return cross_asset.calculate_cross_asset_feature_events(
        FeatureSpec(
            "corr",
            FeatureKind.ROLLING_CORRELATION_TO_BTC,
            lookback=lookback,
            min_periods=minimum,
        ),
        aligned_returns=returns,
        return_available=available,
        return_age_hours=ages,
        symbols=tuple(f"S{i}" for i in range(returns.shape[1])),
        reference_symbol="S0",
        return_event_indices=indices,
    )


def _cross_oracle(returns, available, ages, indices, lookback, minimum):
    n, m = returns.shape
    values = np.zeros_like(returns)
    valid = np.zeros_like(available)
    source_ages = np.zeros_like(ages)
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
            selected = histories[j][-lookback:]
            if len(selected) < minimum:
                continue
            a = [p[0] for p in selected]
            b = [p[1] for p in selected]
            if _std(a) <= _EPS or _std(b) <= _EPS:
                continue
            values[i, j] = min(1.0, max(-1.0, _correlation(a, b)))
            valid[i, j] = True
            source_ages[i, j] = max(float(ages[i, j]), float(ages[i, 0]))
    return values, valid, source_ages


@pytest.mark.parametrize("lookback,minimum", [(1, 1), (3, 2), (24, 5), (96, 8)])
@pytest.mark.parametrize("case", ["normal", "flat_reference", "flat_asset", "near"])
def test_cross_asset_correlation_exact_pair_history_and_prefix(lookback, minimum, case):
    rng = np.random.default_rng(1644)
    r = rng.normal(0.0, 0.02, (180, 4))
    if case == "flat_reference":
        r[:, 0] = 0.01
    elif case == "flat_asset":
        r[:, 2] = 0.0
    elif case == "near":
        r *= 1e-11
    idx = np.broadcast_to(np.arange(180)[:, None], r.shape).copy()
    idx[:, 1] //= 2
    idx[:, 2] //= 3
    idx[:, 3] //= 5
    # A native event can stay selected for multiple decisions; keep its value.
    for j in range(1, 4):
        r[:, j] = r[idx[:, j], j]
    available = rng.random(r.shape) > 0.13
    idx[~available] = -1
    ages = np.where(available, rng.integers(0, 6, r.shape), 0.0).astype(np.float64)
    actual = _cross(r, available, ages, idx, lookback, minimum)
    _exact(
        (actual.values, actual.valid, actual.source_age_hours),
        _cross_oracle(r, available, ages, idx, lookback, minimum),
    )
    prefix = _cross(r[:100], available[:100], ages[:100], idx[:100], lookback, minimum)
    _exact(
        (prefix.values, prefix.valid, prefix.source_age_hours),
        (actual.values[:100], actual.valid[:100], actual.source_age_hours[:100]),
    )


def test_correlation_reuses_variance(monkeypatch):
    # Count actual variance reductions, not the particular admission
    # helper used to validate a sample.
    original = numerics._variance_from_mean
    calls = 0

    def counted(values, center, size):
        nonlocal calls
        calls += 1
        return original(values, center, size)

    monkeypatch.setattr(numerics, "_variance_from_mean", counted)
    close = np.array([1.0, 2.0, 3.0, 5.0, 7.0])
    volume = np.array([2.0, 5.0, 6.0, 7.0, 8.0])
    mask = np.ones(5, dtype=bool)
    pv = _price_volume(close, volume, mask, mask, 2)
    assert pv[1].sum() == 3
    assert calls == 6
    calls = 0
    r = np.array([[0.01, 0.05], [0.02, 0.01], [0.05, 0.02], [0.03, -0.02]])
    available = np.ones_like(r, dtype=bool)
    indices = np.broadcast_to(np.arange(4)[:, None], r.shape).copy()
    c = _cross(r, available, np.zeros_like(r), indices, 3, 2)
    assert c.valid.sum() == 6
    # Three reference windows are each shared by two symbols.
    assert calls == 9
    _exact(
        (c.values, c.valid, c.source_age_hours),
        _cross_oracle(r, available, np.zeros_like(r), indices, 3, 2),
    )

    # The previous two-variance-per-pair contract still applies when
    # the reference histories have different selected-event rosters.
    calls = 0
    r = np.vstack((r, [[0.06, 0.03], [-0.02, 0.04]]))
    available = np.ones_like(r, dtype=bool)
    available[[1, 3, 4, 5], 1] = False
    indices = np.broadcast_to(np.arange(len(r))[:, None], r.shape).copy()
    indices[~available] = -1
    c = _cross(r, available, np.zeros_like(r), indices, 3, 2)
    assert c.valid.sum() == 6
    assert calls == 12
    _exact(
        (c.values, c.valid, c.source_age_hours),
        _cross_oracle(r, available, np.zeros_like(r), indices, 3, 2),
    )


@pytest.mark.parametrize(
    "case",
    [
        "left_nonfinite",
        "right_nonfinite",
        "left_overflow",
        "right_overflow",
        "degenerate_left",
        "degenerate_right",
    ],
)
def test_cross_asset_exception_priority_and_degeneracy(case):
    a = np.array([0.0, 1.0, 2.0])
    b = np.array([0.0, 2.0, 3.0])
    if case == "left_nonfinite":
        a[1] = np.nan
    elif case == "right_nonfinite":
        b[1] = np.inf
    elif case == "left_overflow":
        a[1] = 1e308
    elif case == "right_overflow":
        b[1] = -1e308
    elif case == "degenerate_left":
        a.fill(0.0)
    elif case == "degenerate_right":
        b.fill(0.0)
    r = np.column_stack((b, a))
    available = np.ones_like(r, dtype=bool)
    indices = np.broadcast_to(np.arange(3)[:, None], r.shape).copy()
    # The reference variance is always evaluated first, even if asset is flat.
    with warnings.catch_warnings(record=True) as seen, np.errstate(all="raise"):
        warnings.simplefilter("always")
        if case in ("left_nonfinite", "right_nonfinite"):
            with pytest.raises(
                ValueError,
                match="portable variance input must contain only finite values",
            ):
                _cross(r, available, np.zeros_like(r), indices, 3, 3)
        elif case in ("left_overflow", "right_overflow"):
            with pytest.raises(OverflowError):
                _cross(r, available, np.zeros_like(r), indices, 3, 3)
        else:
            out = _cross(r, available, np.zeros_like(r), indices, 3, 3)
            assert not out.valid[-1, 1]
    assert not seen
