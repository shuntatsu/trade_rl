"""Bounded native Wilder recurrence retains every original rounding step."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from tests.data.test_complete_96_feature_dataset import CompleteSource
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


def _previous(values, start, stop, period):
    """Literal original NumPy scalar recurrence, including seed admission."""
    result = np.zeros_like(values, dtype=np.float64)
    first = start + period - 1
    if first >= stop:
        return result
    result[first] = float(core.portable_mean(values[start : first + 1]))
    for index in range(first + 1, stop):
        result[index] = ((period - 1) * result[index - 1] + values[index]) / period
    return result


@pytest.mark.parametrize("updates", [0, 7, 8, 255, 256, 257, 512, 513, 65536, 65537])
@pytest.mark.parametrize(
    "case", ["native", "strided", "float32", "endian", "subclass", "period_subclass"]
)
def test_wilder_block_admission_is_bounded_and_native(monkeypatch, updates, case):
    period = 2
    start = 3
    stop = start + period + updates
    values = np.linspace(0.5, 2.0, stop + 2)
    if case == "strided":
        values = values[::-1]
    elif case == "float32":
        values = values.astype(np.float32)
    elif case == "endian":
        values = values.astype(">f8")
    elif case == "subclass":
        values = values.view(_ArraySubclass)
    elif case == "period_subclass":
        period = _IntSubclass(period)
    expected = _previous(values, start, stop, period)
    before = values.tobytes()
    original = np.isfinite
    scans = []

    def counted(sample, *args, **kwargs):
        scans.append(sample.size)
        return original(sample, *args, **kwargs)

    monkeypatch.setattr(core.np, "isfinite", counted)
    actual = core._wilder_average(values, start, stop, period)
    _exact((actual,), (expected,))
    if case in {"native", "strided"} and 8 <= updates <= 65536:
        assert scans == [min(256, updates - i) for i in range(0, updates, 256)]
    else:
        assert scans == []
    assert values.tobytes() == before


@pytest.mark.parametrize("period", [1, 2, 3, 14, 257])
@pytest.mark.parametrize(
    "case",
    ["ordinary", "zero", "signed_zero", "decay", "bounds", "negative", "strided"],
)
def test_wilder_literal_prefix_and_input_immutability(period, case):
    rng = np.random.default_rng(164422)
    values = rng.uniform(0.01, 10.0, size=1031)
    if case == "zero":
        values[:] = 0.0
    elif case == "signed_zero":
        values[:] = 0.0
        values[::2] = -0.0
        values[3::17] = 1.0
    elif case == "decay":
        values[period:] = 0.0
        values[:period] = 1e-100
        values[770:772] = 1e-99
    elif case == "bounds":
        values[::3] = 1e-100
        values[1::3] = 1e100
        values[2::3] = 0.0
    elif case == "negative":
        values[200::33] = -0.5
    elif case == "strided":
        values = values[::-1]
    values.setflags(write=False)
    before = values.tobytes()
    for mode in ("raise", "warn", "ignore"):
        actual = _outcome(
            lambda: (core._wilder_average(values, 0, len(values), period),), mode
        )
        expected = _outcome(lambda: (_previous(values, 0, len(values), period),), mode)
        assert actual == expected
    # Ignore floating-point warnings here only to compare successful prefixes
    # across native/block/scalar dispatch; warning equivalence tested above.
    with np.errstate(all="ignore"):
        full = core._wilder_average(values, 0, len(values), period)
        for cut in (0, 1, 8, period, period + 7, period + 8, 256, 257, 513, 1029):
            _exact((core._wilder_average(values[:cut], 0, cut, period),), (full[:cut],))
    assert values.tobytes() == before


@pytest.mark.parametrize("period", [1, 2, 14, 65536, 65537])
def test_wilder_period_boundary_and_partial_slice(period, monkeypatch):
    start = 3
    updates = 257
    stop = start + period + updates
    values = np.linspace(1.0, 2.0, stop + 3)
    values[0] = math.nan
    values[-1] = math.inf
    previous = _previous(values, start, stop, period)
    original = np.isfinite
    scans = []

    def counted(sample, *args, **kwargs):
        scans.append(sample.size)
        return original(sample, *args, **kwargs)

    monkeypatch.setattr(core.np, "isfinite", counted)
    actual = core._wilder_average(values, start, stop, period)
    _exact((actual,), (previous,))
    seed = [period] if period > 256 else []
    assert scans == seed + ([256, 1] if period <= 65536 else [])
    assert not actual[:start].any()
    assert not actual[stop:].any()


@pytest.mark.parametrize("period", [1, 2, 14])
@pytest.mark.parametrize(
    "bad",
    [
        0.0,
        -0.0,
        -1.0,
        1e-101,
        1e101,
        math.ulp(0.0),
        -math.ulp(0.0),
        math.inf,
        -math.inf,
        math.nan,
        "snan",
        1e308,
        -1e308,
    ],
)
@pytest.mark.parametrize("position", [0, 17, 256, 257, 519])
def test_wilder_special_values_keep_scalar_warnings_and_errors(period, bad, position):
    values = np.linspace(0.5, 2.0, 520)
    if bad == "snan":
        values.view(np.uint64)[position] = 0x7FF0000000000001
    else:
        values[position] = bad
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(
            lambda: (core._wilder_average(values, 0, 520, period),), mode
        ) == _outcome(lambda: (_previous(values, 0, 520, period),), mode)


def test_wilder_falls_back_then_readmits_after_decay(monkeypatch):
    values = np.zeros(1030)
    values[:2] = 1e-100
    values[520] = 1.0
    expected = _previous(values, 0, len(values), 2)
    original = np.isfinite
    scans = []

    def counted(sample, *args, **kwargs):
        scans.append(sample.size)
        return original(sample, *args, **kwargs)

    monkeypatch.setattr(core.np, "isfinite", counted)
    actual = core._wilder_average(values, 0, len(values), 2)
    _exact((actual,), (expected,))
    # Initial safe block, then the tiny previous mean disables two blocks.
    # The impulse in the third block enables the fourth; the last tail
    # sees a tiny previous mean again.
    assert scans == [256, 256]


@pytest.mark.parametrize(
    "start,stop,period",
    [
        (0, 0, 1),
        (2, 1, 2),
        (-1, 12, 2),
        (0, 12, 0),
        (0, 12, -1),
        (0, 25, 2),
        (_IntSubclass(0), 24, 2),
        (0, _IntSubclass(24), 2),
        (0, 24, _IntSubclass(2)),
    ],
)
def test_wilder_unusual_indices_preserve_original_outcomes(start, stop, period):
    values = np.linspace(1.0, 2.0, 24)
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(
            lambda: (core._wilder_average(values, start, stop, period),), mode
        ) == _outcome(lambda: (_previous(values, start, stop, period),), mode)


def test_wilder_custom_values_keep_original_route():
    for values in ([1.0, 2.0] * 16, np.ones((32, 1)), np.ones(32).view(_ArraySubclass)):
        for mode in ("raise", "warn", "ignore"):
            assert _outcome(
                lambda: (core._wilder_average(values, 0, len(values), 2),), mode
            ) == _outcome(lambda: (_previous(values, 0, len(values), 2),), mode)


def test_wilder_numpy_error_callback_order():
    values = np.ones(1200)
    values[:2] = 1e-100
    values[2:700] = 0.0
    values[710] = 1e308
    values[711] = 1e308
    values[712] = -1e308
    values[1028] = -math.inf

    def run(fn):
        captured = []
        old = np.seterrcall(lambda error, flags: captured.append((error, flags)))
        try:
            with np.errstate(all="call"):
                result = fn(values, 0, len(values), 2)
        finally:
            np.seterrcall(old)
        return result, captured

    actual, a = run(core._wilder_average)
    expected, b = run(_previous)
    _exact((actual,), (expected,))
    assert a == b
    assert a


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
    monkeypatch.setattr(core, "_wilder_average", _previous)
    expected = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    assert actual.n_features == expected.n_features == 226
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for name, a in actual.identity_arrays().items():
        b = expected.identity_arrays()[name]
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())
