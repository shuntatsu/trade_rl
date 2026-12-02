"""Bounded native Wilder inputs must preserve the original scalar operations."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from tests.data.test_complete_96_feature_dataset import CompleteSource
from tests.data.test_directional_warmup import _prices
from tests.data.test_pv_log_window_reuse import _outcome
from tests.data.test_reused_log_windows import _exact
from trade_rl.data.build.builder import MarketDatasetBuilder
from trade_rl.data.contracts import InstrumentContract, MarketBuildConfig
from trade_rl.data.features import core
from trade_rl.integrations.binance import binance_multitimeframe_feature_specs


class _IntSubclass(int):
    pass


class _ArraySubclass(np.ndarray):
    pass


def _old_tr(high, low, close, start, stop):
    result = np.zeros_like(close, dtype=np.float64)
    result[start] = high[start] - low[start]
    for index in range(start + 1, stop):
        result[index] = max(
            high[index] - low[index],
            abs(high[index] - close[index - 1]),
            abs(low[index] - close[index - 1]),
        )
    return result


def _old_directional(high, low, close, period):
    size = len(close)
    tr = _old_tr(high, low, close, 0, size)
    plus = np.zeros_like(close, dtype=np.float64)
    minus = np.zeros_like(close, dtype=np.float64)
    for offset in range(1, size):
        up = high[offset] - high[offset - 1]
        down = low[offset - 1] - low[offset]
        plus[offset] = up if up > down and up > 0.0 else 0.0
        minus[offset] = down if down > up and down > 0.0 else 0.0
    return tuple(core._wilder_average(a, 0, size, period) for a in (tr, plus, minus))


def _args(n=80):
    p = _prices(n, 1705)
    return tuple(p[k] for k in ("high", "low", "close"))


@pytest.mark.parametrize("size", [7, 8, 24, 65536, 65537])
@pytest.mark.parametrize("case", ["native", "strided", "float32", "endian", "subclass"])
def test_true_range_dispatch_and_workspace(monkeypatch, size, case):
    high, low, close = _args(size)
    if case == "strided":
        high, low, close = (a[::-1] for a in (high, low, close))
    elif case == "float32":
        high = high.astype(np.float32)
    elif case == "endian":
        low = low.astype(">f8")
    elif case == "subclass":
        close = close.view(_ArraySubclass)
    # Independent old loop, including the unmodified leading TR.
    expected = _old_tr(high, low, close, 0, size)
    original = np.where
    calls = []

    def counted(condition, a, b):
        calls.append(np.size(condition))
        return original(condition, a, b)

    monkeypatch.setattr(core.np, "where", counted)
    actual = core._true_range(high, low, close, 0, size)
    _exact((actual,), (expected,))
    vector = case in {"native", "strided"} and 8 <= size <= 65536
    assert calls == ([size - 1] * 2 if vector else [])


@pytest.mark.parametrize("size", [7, 8, 24, 65536, 65537])
@pytest.mark.parametrize("case", ["native", "float32", "subclass", "period_subclass"])
def test_directional_input_dispatch_and_workspace(monkeypatch, size, case):
    high, low, close = _args(size)
    period = 2
    if case == "float32":
        close = close.astype(np.float32)
    elif case == "subclass":
        high = high.view(_ArraySubclass)
    elif case == "period_subclass":
        period = _IntSubclass(period)
    # Isolate DM admission; TR vectorization is covered separately.
    monkeypatch.setattr(core, "_true_range", _old_tr)
    expected = _old_directional(high, low, close, period)
    original = np.where
    calls = []

    def counted(condition, a, b):
        calls.append(np.size(condition))
        return original(condition, a, b)

    monkeypatch.setattr(core.np, "where", counted)
    actual = core._directional_wilder(high, low, close, period)
    _exact(actual, expected)
    vector = case == "native" and 8 <= size <= 65536
    assert calls == ([size - 1] * 2 if vector else [])


@pytest.mark.parametrize("start,stop", [(0, 80), (3, 70), (10, 18), (10, 17)])
@pytest.mark.parametrize(
    "case", ["ordinary", "flat", "inverted", "strided", "boundary", "outside_unused"]
)
def test_true_range_literal_partial_slice_and_immutable_input(start, stop, case):
    high, low, close = _args()
    if case == "flat":
        high[:] = low[:] = close[:] = 100.0
    elif case == "inverted":
        high, low = low, high
    elif case == "strided":
        high, low, close = (a[::-1] for a in (high, low, close))
    elif case == "boundary":
        high[::4] = 1e100
        low[::4] = 1e-100
        close[1::4] = np.nextafter(1e-100, math.inf)
        high[2::4] = np.nextafter(1e100, 0.0)
        low[2::4] = 1e100
    elif case == "outside_unused":
        if start:
            high[0] = math.nan
        if stop < len(close):
            low[stop] = math.inf
    for a in (high, low, close):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (high, low, close))
    with np.errstate(all="raise"):
        actual = core._true_range(high, low, close, start, stop)
        _exact((actual,), (_old_tr(high, low, close, start, stop),))
        assert not actual[:start].any() and not actual[stop:].any()
    assert before == tuple(a.tobytes() for a in (high, low, close))


@pytest.mark.parametrize("period", [1, 2, 14, 80, 10**30])
@pytest.mark.parametrize(
    "case", ["ordinary", "flat", "ties", "boundary", "strided", "float32", "endian"]
)
def test_directional_input_preserves_wilder_seed_and_prefix(period, case):
    high, low, close = _args()
    if case == "flat":
        high[:] = low[:] = close[:] = 100.0
    elif case == "ties":
        phase = np.arange(len(close), dtype=np.float64)
        high[:] = 100.0 + phase
        low[:] = 90.0 - phase
        close[:] = 95.0
    elif case == "boundary":
        high[::4] = 1e100
        low[::4] = 1e-100
        close[1::4] = np.nextafter(1e-100, math.inf)
    elif case == "strided":
        high, low, close = (a[::-1] for a in (high, low, close))
    elif case in {"float32", "endian"}:
        high, low, close = (
            a.astype("float32" if case == "float32" else ">f8")
            for a in (high, low, close)
        )
    for a in (high, low, close):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (high, low, close))
    with np.errstate(all="raise"):
        actual = core._directional_wilder(high, low, close, period)
        _exact(actual, _old_directional(high, low, close, period))
        for cut in (1, 7, 8, 14, 57):
            _exact(
                core._directional_wilder(high[:cut], low[:cut], close[:cut], period),
                tuple(a[:cut] for a in actual),
            )
    assert before == tuple(a.tobytes() for a in (high, low, close))


@pytest.mark.parametrize("field", [0, 1, 2])
@pytest.mark.parametrize(
    "bad",
    [
        0.0,
        -0.0,
        -1.0,
        math.ulp(0.0),
        math.inf,
        -math.inf,
        math.nan,
        "snan",
        1e308,
        -1e308,
    ],
)
def test_abnormal_inputs_keep_original_order_and_outcomes(field, bad):
    high, low, close = (a.copy() for a in _args(24))
    target = (high, low, close)[field]
    if bad == "snan":
        target.view(np.uint64)[10] = 0x7FF0000000000001
    else:
        target[10] = bad
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(
            lambda: (core._true_range(high, low, close, 0, 24),), mode
        ) == _outcome(lambda: (_old_tr(high, low, close, 0, 24),), mode)
        for period in (1, 14):
            assert _outcome(
                lambda: core._directional_wilder(high, low, close, period), mode
            ) == _outcome(lambda: _old_directional(high, low, close, period), mode)


def test_custom_close_and_index_stay_on_scalar_route():
    high, low, close = _args(24)
    for start, stop in ((_IntSubclass(0), 24), (0, _IntSubclass(24))):
        _exact(
            (core._true_range(high, low, close.tolist(), start, stop),),
            (_old_tr(high, low, close.tolist(), start, stop),),
        )
    _exact(
        core._directional_wilder(high, low, close.tolist(), 3),
        _old_directional(high, low, close.tolist(), 3),
    )


def test_complete_226_feature_dataset_identity(monkeypatch):
    specs = binance_multitimeframe_feature_specs(
        base_timeframe="1h", feature_timeframes=("15m", "4h", "1d")
    )
    config = MarketBuildConfig(
        base_timeframe="1h", features=specs, cross_asset_reference_symbol="BTCUSDT"
    )
    contracts = (
        InstrumentContract("BTCUSDT", listed_at=datetime(2025, 1, 1, tzinfo=UTC)),
    )
    actual = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    monkeypatch.setattr(core, "_true_range", _old_tr)
    monkeypatch.setattr(core, "_directional_wilder", _old_directional)
    expected = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    assert actual.n_features == expected.n_features == 226
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for name, a in actual.identity_arrays().items():
        b = expected.identity_arrays()[name]
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


@pytest.mark.parametrize("start,stop", [(-1, 10), (4, 2), (0, 25), (24, 24), (0, 0)])
def test_unusual_direct_range_retains_scalar_result_or_exception(start, stop):
    high, low, close = _args(24)
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(
            lambda: (core._true_range(high, low, close, start, stop),), mode
        ) == _outcome(lambda: (_old_tr(high, low, close, start, stop),), mode)


@pytest.mark.parametrize("period", [1, 2, 14])
def test_wilder_inputs_across_wide_binary64_exponents(period):
    rng = np.random.default_rng(164421)
    prices = []
    for _ in range(3):
        exponent = rng.integers(-331, 332, size=1200)
        mantissa = rng.uniform(0.5, 1.0, size=len(exponent))
        prices.append(np.clip(np.ldexp(mantissa, exponent), 1e-100, 1e100))
    high, low, close = prices
    high[::7] = low[::7] = close[::7]
    high[1::7] = np.nextafter(low[1::7], math.inf)
    high[2::7] = np.nextafter(low[2::7], 0.0)
    with np.errstate(all="raise"):
        _exact(
            (core._true_range(high, low, close, 0, len(close)),),
            (_old_tr(high, low, close, 0, len(close)),),
        )
        actual = core._directional_wilder(high, low, close, period)
        _exact(actual, _old_directional(high, low, close, period))
        for cut in (8, 57, 1199):
            _exact(
                core._directional_wilder(high[:cut], low[:cut], close[:cut], period),
                tuple(a[:cut] for a in actual),
            )


def test_unused_last_close_nonfinite_is_not_rejected_or_used():
    high, low, close = _args(24)
    close.view(np.uint64)[-1] = 0x7FF0000000000001
    with np.errstate(all="raise"):
        _exact(
            (core._true_range(high, low, close, 0, 24),),
            (_old_tr(high, low, close, 0, 24),),
        )
        _exact(
            core._directional_wilder(high, low, close, 2),
            _old_directional(high, low, close, 2),
        )


def test_simultaneous_invalid_inputs_keep_tr_before_dm_warning_order():
    high, low, close = _args(24)
    high[3] = low[3] = math.inf
    close[7] = -math.inf
    low[11] = np.finfo(np.float64).max
    high[11] = -np.finfo(np.float64).max
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(
            lambda: core._directional_wilder(high, low, close, 2), mode
        ) == _outcome(lambda: _old_directional(high, low, close, 2), mode)
