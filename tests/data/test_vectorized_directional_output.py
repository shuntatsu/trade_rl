"""Exact scalar DI output contract and conservative bounded vector admission."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from tests.data.test_complete_96_feature_dataset import CompleteSource
from tests.data.test_directional_warmup import _DIRECTIONAL, _prices, _segment_oracle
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


def _previous(high, low, close, usable, period):
    """Original output loop, without the proposed dispatch or batched arithmetic."""
    plus = np.zeros_like(close, dtype=np.float64)
    minus = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    starts = np.full(len(close), -1, dtype=np.int64)
    for start, stop in core._contiguous_segments(usable):
        if stop - start < period:
            continue
        atr, p, m = core._directional_wilder(
            high[start:stop], low[start:stop], close[start:stop], period
        )
        for offset in range(period - 1, stop - start):
            if atr[offset] <= 1e-12:
                continue
            row = start + offset
            plus[row] = float(np.clip(p[offset] / atr[offset], 0.0, 1.0))
            minus[row] = float(np.clip(m[offset] / atr[offset], 0.0, 1.0))
            valid[row] = True
            starts[row] = start
    return plus, minus, valid, starts


def _args(n=100):
    p = _prices(n, 1703)
    return p["high"], p["low"], p["close"], np.ones(n, dtype=bool)


@pytest.mark.parametrize(
    "case,vector",
    [
        ("native", True),
        ("strided", True),
        ("readonly", True),
        ("short", False),
        ("long", False),
        ("float32", False),
        ("endian", False),
        ("subclass", False),
        ("int_subclass", False),
        ("mask_subclass", False),
        ("empty", False),
    ],
)
def test_di_output_only_batches_safe_native_segments(monkeypatch, case, vector):
    n = {"short": 7, "long": 65537, "empty": 0}.get(case, 32)
    # Isolate the output stage from the unchanged recurrence. The fake returns
    # ordinary native float64 means; the real recurrence has separate tests.
    high = np.ones(n)
    low = high.copy()
    close = high.copy()
    usable = np.ones(n, dtype=bool)
    period = 1
    if case == "strided":
        high, low, close, usable = (
            np.repeat(a, 2)[::-2] for a in (high, low, close, usable)
        )
    elif case == "readonly":
        for a in (high, low, close, usable):
            a.setflags(write=False)
    elif case == "float32":
        high = high.astype(np.float32)
    elif case == "endian":
        low = low.astype(">f8")
    elif case == "subclass":
        high = high.view(_ArraySubclass)
    elif case == "int_subclass":
        period = _IntSubclass(1)
    elif case == "mask_subclass":
        usable = usable.view(_ArraySubclass)

    def wilder(high, low, close, p):
        return np.full(len(close), 2.0), np.ones(len(close)), np.full(len(close), 3.0)

    monkeypatch.setattr(core, "_directional_wilder", wilder)
    expected = _previous(high, low, close, usable, period)
    original = np.clip
    calls = []

    def counted(a, *args, **kwargs):
        calls.append(np.ndim(a))
        return original(a, *args, **kwargs)

    monkeypatch.setattr(core.np, "clip", counted)
    actual = core._directional_indices(high, low, close, usable, period)
    _exact(actual, expected)
    assert calls == ([1, 1] if vector else [0] * (2 * n))


@pytest.mark.parametrize("period", [1, 2, 7, 14, 50, 10**30])
@pytest.mark.parametrize(
    "case",
    ["ordinary", "gaps", "flat", "inverted", "tiny", "strided", "float32", "endian"],
)
def test_di_exact_scalar_and_literal_prefix(period, case):
    high, low, close, usable = _args()
    if case == "gaps":
        usable[7::11] = False
    elif case == "flat":
        high[:30] = low[:30] = close[:30] = 100.0
    elif case == "inverted":
        high, low = low, high
    elif case == "tiny":
        high *= 1e-12
        low *= 1e-12
        close *= 1e-12
    elif case == "strided":
        high, low, close, usable = (a[::-1] for a in (high, low, close, usable))
    elif case in {"float32", "endian"}:
        dtype = "float32" if case == "float32" else ">f8"
        high, low, close = (a.astype(dtype) for a in (high, low, close))
    for a in (high, low, close, usable):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (high, low, close, usable))
    with np.errstate(all="raise"):
        actual = core._directional_indices(high, low, close, usable, period)
        _exact(actual, _previous(high, low, close, usable, period))
        if case not in {"float32", "endian"}:
            plus, minus, valid, starts = (np.zeros_like(a) for a in actual)
            starts.fill(-1)
            for start, stop in core._contiguous_segments(usable):
                if stop - start < period:
                    continue
                di, _ = _segment_oracle(
                    [float(x) for x in high[start:stop]],
                    [float(x) for x in low[start:stop]],
                    [float(x) for x in close[start:stop]],
                    period,
                )
                for offset, (p, m) in di.items():
                    row = start + offset
                    plus[row] = min(max(p, 0.0), 1.0)
                    minus[row] = min(max(m, 0.0), 1.0)
                    valid[row] = True
                    starts[row] = start
            _exact(actual, (plus, minus, valid, starts))
        for cut in (0, 1, 7, 14, 55, 99):
            _exact(
                core._directional_indices(
                    high[:cut], low[:cut], close[:cut], usable[:cut], period
                ),
                tuple(a[:cut] for a in actual),
            )
    assert before == tuple(a.tobytes() for a in (high, low, close, usable))


@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "signed_zero",
        "threshold",
        "below_min",
        "above_max",
        "negative_dm",
        "nan_atr",
        "inf_atr",
        "snan_atr",
        "snan_dm",
        "underflow",
        "overflow",
        "all_skipped",
        "future_bad",
    ],
)
def test_derived_guard_preserves_scalar_exception_and_clip_order(monkeypatch, case):
    n = 20
    high, low, close, usable = _args(n)
    atr = np.linspace(1.0, 3.0, n)
    plus = np.linspace(0.0, 4.0, n)
    minus = np.linspace(4.0, 0.0, n)
    if case == "signed_zero":
        plus[::2] = -0.0
        minus[1::2] = -0.0
        atr[::5] = -0.0
    elif case == "threshold":
        atr[:4] = [
            np.nextafter(1e-12, 0.0),
            1e-12,
            np.nextafter(1e-12, math.inf),
            1e100,
        ]
        plus[0:4] = [1e-100, 1e100, 1e100, 1e-100]
        minus[:4] = [1e100, 1e-100, 1e-100, 1e100]
    elif case == "below_min":
        plus[7] = 1e-101
    elif case == "above_max":
        minus[8] = 1e101
    elif case == "negative_dm":
        plus[7] = -1.0
    elif case == "nan_atr":
        atr[8] = math.nan
    elif case == "inf_atr":
        atr[8] = math.inf
    elif case == "snan_atr":
        atr.view(np.uint64)[8] = 0x7FF0000000000001
    elif case == "snan_dm":
        minus.view(np.uint64)[8] = 0x7FF0000000000001
    elif case == "underflow":
        atr[8] = 1e308
        plus[8] = math.ulp(0.0)
    elif case == "overflow":
        atr[8] = 2e-12
        plus[8] = 1e308
    elif case == "all_skipped":
        atr[:] = 1e-12
        plus[:] = math.inf
        minus[:] = math.nan
    elif case == "future_bad":
        minus[-1] = 1e200

    def wilder(high, low, close, p):
        return tuple(a[: len(close)].copy() for a in (atr, plus, minus))

    monkeypatch.setattr(core, "_directional_wilder", wilder)
    before = tuple(a.tobytes() for a in (atr, plus, minus))
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(
            lambda: core._directional_indices(high, low, close, usable, 1), mode
        ) == _outcome(lambda: _previous(high, low, close, usable, 1), mode)
    assert before == tuple(a.tobytes() for a in (atr, plus, minus))
    if case == "future_bad":
        _exact(
            core._directional_indices(high[:15], low[:15], close[:15], usable[:15], 1),
            tuple(
                a[:15] for a in core._directional_indices(high, low, close, usable, 1)
            ),
        )


@pytest.mark.parametrize("n", [7, 8, 65536, 65537])
def test_di_vector_workspace_limit_and_minimum(monkeypatch, n):
    high, low, close, usable = _args(n)

    def wilder(high, low, close, p):
        return (
            np.ones(len(close)),
            np.linspace(0.0, 2.0, len(close)),
            np.zeros(len(close)),
        )

    monkeypatch.setattr(core, "_directional_wilder", wilder)
    expected = _previous(high, low, close, usable, 1)
    original = np.clip
    calls = []

    def counted(a, *args, **kwargs):
        calls.append((np.ndim(a), np.size(a)))
        return original(a, *args, **kwargs)

    monkeypatch.setattr(core.np, "clip", counted)
    _exact(core._directional_indices(high, low, close, usable, 1), expected)
    assert calls == ([(1, n), (1, n)] if 8 <= n <= 65536 else [(0, 1)] * (2 * n))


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
    assert sum(spec.kind in _DIRECTIONAL for spec in specs) == 12
    actual = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    monkeypatch.setattr(core, "_directional_indices", _previous)
    previous = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    assert actual.dataset_id == previous.dataset_id
    assert actual.identity_payload_json == previous.identity_payload_json
    assert actual.normalization_digest == previous.normalization_digest
    assert actual.identity_arrays().keys() == previous.identity_arrays().keys()
    for name, a in actual.identity_arrays().items():
        b = previous.identity_arrays()[name]
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


def test_non_native_close_does_not_require_a_shape_attribute():
    high, low, close, usable = _args(20)
    custom_close = close.tolist()
    # The existing helper accepts sliceable, indexable prices on its scalar
    # route; do not read a foreign shape attribute during fast-path admission.
    expected = _previous(high, low, custom_close, usable, 3)
    _exact(
        core._directional_indices(high, low, custom_close, usable, 3),
        expected,
    )
