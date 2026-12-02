"""Preserve causal ratio-log volatility and reuse only safe owned windows."""

from __future__ import annotations

import math
from dataclasses import fields
from datetime import UTC, datetime

import numpy as np
import pytest

from tests.data.test_complete_96_feature_dataset import CompleteSource
from tests.data.test_pv_log_window_reuse import _outcome
from tests.data.test_reused_log_windows import _exact
from trade_rl.data.build import builder
from trade_rl.data.contracts import (
    FeatureKind,
    FeatureSpec,
    InstrumentContract,
    MarketBuildConfig,
    NormalizationMode,
)
from trade_rl.data.features import core, multitimeframe
from trade_rl.integrations.binance import binance_multitimeframe_feature_specs

_KINDS = (FeatureKind.PARKINSON_VOLATILITY, FeatureKind.GARMAN_KLASS_VOLATILITY)


class _OriginalSpec(FeatureSpec):
    pass


class _IntSubclass(int):
    pass


class _ArraySubclass(np.ndarray):
    pass


def _inputs(n=64):
    rng = np.random.default_rng(1698)
    p = rng.uniform(1.0, 2.0, size=n)
    o = p * rng.uniform(0.9, 1.1, size=n)
    return {
        "open_price": o,
        "high": np.maximum(p, o) * rng.uniform(1.0, 1.1, size=n),
        "low": np.minimum(p, o) * rng.uniform(0.9, 1.0, size=n),
        "close": p,
        "volume": np.ones(n),
        "funding_rate": np.zeros(n),
        "funding_available": np.zeros(n, dtype=bool),
        "row_present": np.ones(n, dtype=bool),
        "active": np.ones(n, dtype=bool),
    }


def _events(kind, args, lookback, *, original=False, normalized=False):
    cls = _OriginalSpec if original else FeatureSpec
    return core.calculate_feature_events(
        cls(
            kind.value,
            kind,
            lookback=lookback,
            normalization=(
                NormalizationMode.ROLLING_ZSCORE
                if normalized
                else NormalizationMode.NONE
            ),
            normalization_window=11,
            min_periods=2,
        ),
        **args,
    )


def _literal(kind, args, lookback):
    """Independent window enumeration, scalar logarithms, and fixed sum."""
    n = len(args["close"])
    values = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    starts = np.full(n, -1, dtype=np.int64)
    for i in range(lookback - 1, n):
        start = i - lookback + 1
        if not all(
            args["row_present"][j] and args["active"][j] for j in range(start, i + 1)
        ):
            continue
        sl = slice(start, i + 1)
        ranges = [math.log(float(x)) for x in args["high"][sl] / args["low"][sl]]
        sq_range = [float(np.square(np.float64(x))) for x in ranges]
        if kind is _KINDS[0]:
            variance = (math.fsum(sq_range) / lookback) / (4.0 * math.log(2.0))
        else:
            bodies = [
                math.log(float(x)) for x in args["close"][sl] / args["open_price"][sl]
            ]
            terms = [
                0.5 * a - (2.0 * math.log(2.0) - 1.0) * float(np.square(np.float64(b)))
                for a, b in zip(sq_range, bodies, strict=True)
            ]
            variance = max(math.fsum(terms) / lookback, 0.0)
        values[i] = math.sqrt(max(variance, 0.0))
        valid[i] = True
        starts[i] = start
    return values, valid, starts


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "case",
    [
        "native",
        "strided",
        "float32",
        "endian",
        "array_subclass",
        "spec_subclass",
        "int_subclass",
        "outside_envelope",
        "irrelevant_body",
    ],
)
def test_only_safe_windows_reuse_full_log_after_gap(monkeypatch, kind, case):
    args = _inputs(18)
    args["row_present"][5] = False
    args["active"][12] = False
    lookback = 3
    if case == "strided":
        args = {key: np.repeat(a, 2)[::-2] for key, a in args.items()}
    elif case == "float32":
        args["low"] = args["low"].astype(np.float32)
    elif case == "endian":
        args["high"] = args["high"].astype(">f8")
    elif case == "array_subclass":
        args["low"] = args["low"].view(_ArraySubclass)
    elif case == "int_subclass":
        lookback = _IntSubclass(lookback)
    elif case == "outside_envelope":
        args["low"][5] = 1e-200  # absent row, must not create a new error
    elif case == "irrelevant_body":
        args["open_price"][5] = math.nan  # only GK consumes body, and row is absent

    old = core.portable_log
    calls = []

    def counted(a):
        calls.append(a.tobytes())
        return old(a)

    full = []
    reuse = []
    last = -2
    for i in range(int(lookback) - 1, len(args["close"])):
        start = i - int(lookback) + 1
        sl = slice(start, i + 1)
        if not all(args["row_present"][sl] & args["active"][sl]):
            continue
        current = [(args["high"][sl] / args["low"][sl]).tobytes()]
        if kind is _KINDS[1]:
            current.append((args["close"][sl] / args["open_price"][sl]).tobytes())
        full.extend(current)
        if start != last + 1:
            reuse.extend(current)
        last = start
    safe = case in {"native", "strided"} or (
        case == "irrelevant_body" and kind is _KINDS[0]
    )
    assert len(full) > len(reuse) > 0
    monkeypatch.setattr(core, "portable_log", counted)
    actual = _events(kind, args, lookback, original=case == "spec_subclass")
    assert calls == (reuse if safe else full)
    calls.clear()
    expected = _events(kind, args, lookback, original=True)
    assert calls == full
    _exact(actual, expected)
    calls.clear()
    _events(kind, args, 10**30)
    assert not calls


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback", [1, 2, 24, 96, 4097, 10**30])
@pytest.mark.parametrize(
    "case", ["ordinary", "gaps", "flat", "boundary", "strided", "float32", "endian"]
)
def test_volatility_ratio_logs_exact_literal_legacy_and_prefix(kind, lookback, case):
    n = lookback + 4 if lookback == 4097 else 128
    args = _inputs(n)
    if case == "gaps":
        args["row_present"][5:10] = False
        args["active"][19] = False
    elif case == "flat":
        for key in ("open_price", "high", "low", "close"):
            args[key].fill(1.0)
    elif case == "boundary":
        args["high"][::4] = 1e100
        args["low"][::4] = 1e-100
        args["close"][1::4] = 1e-100
        args["open_price"][1::4] = 1e100
        args["high"][2::4] = np.nextafter(1.0, math.inf)
        args["low"][2::4] = 1.0
    elif case == "strided":
        args = {k: np.repeat(a, 2)[::-2] for k, a in args.items()}
    elif case in {"float32", "endian"}:
        for k in ("open_price", "high", "low", "close"):
            args[k] = args[k].astype("float32" if case == "float32" else ">f8")
    for a in args.values():
        a.setflags(write=False)
    before = {k: a.tobytes() for k, a in args.items()}
    with np.errstate(all="raise"):
        actual = _events(kind, args, lookback)
        _exact(actual, _literal(kind, args, lookback))
        _exact(actual, _events(kind, args, lookback, original=True))
        normalized = _events(kind, args, lookback, normalized=True)
        _exact(
            normalized, _events(kind, args, lookback, original=True, normalized=True)
        )
        for cut in (0, 1, n // 2, n - 2):
            prefix = {k: a[:cut] for k, a in args.items()}
            _exact(_events(kind, prefix, lookback), tuple(a[:cut] for a in actual))
            _exact(
                _events(kind, prefix, lookback, normalized=True),
                tuple(a[:cut] for a in normalized),
            )
    assert before == {k: a.tobytes() for k, a in args.items()}


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("field", ["high", "low", "close", "open_price"])
@pytest.mark.parametrize(
    "bad",
    [
        0.0,
        -0.0,
        -1.0,
        math.inf,
        -math.inf,
        math.nan,
        math.ulp(0.0),
        np.finfo(np.float64).max,
        "snan",
    ],
)
def test_bad_ratio_preserves_original_errors_and_warnings(kind, field, bad):
    args = _inputs(16)
    if bad == "snan":
        args[field].view(np.uint64)[7] = 0x7FF0000000000001
    else:
        args[field][7] = bad
    for mode in ("raise", "warn", "ignore"):
        for missing in (False, True):
            args["row_present"][7] = not missing
            for lookback in (1, 3, 24):
                assert _outcome(
                    lambda: _events(kind, args, lookback), mode
                ) == _outcome(
                    lambda: _events(kind, args, lookback, original=True), mode
                )


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "case",
    [
        "subnormal_ratio",
        "underflow_zero",
        "overflow",
        "range_and_body_invalid",
        "safe_prefix_unsafe_future",
    ],
)
def test_extreme_ratio_and_range_before_body_priority(kind, case):
    args = _inputs(18)
    if case == "subnormal_ratio":
        args["high"][7] = math.ulp(0.0) * 3
        args["low"][7] = 2.0
    elif case == "underflow_zero":
        args["high"][7] = math.ulp(0.0)
        args["low"][7] = 4.0
    elif case == "overflow":
        args["high"][7] = np.finfo(np.float64).max
        args["low"][7] = math.ulp(0.0)
    elif case == "range_and_body_invalid":
        args["low"][7] = 0.0
        args["open_price"][7] = math.nan
    else:
        args["high"][14] = math.ulp(0.0)
        args["low"][14] = 1.0
        args["row_present"][14] = False
        # The future value forces the whole-input fallback but must not
        # affect any of the earlier values or their validity/source starts.
        prefix = {k: a[:13] for k, a in args.items()}
        _exact(_events(kind, prefix, 3), tuple(a[:13] for a in _events(kind, args, 3)))
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(lambda: _events(kind, args, 3), mode) == _outcome(
            lambda: _events(kind, args, 3, original=True), mode
        )


def test_complete_226_feature_dataset_identity(monkeypatch):
    specs = binance_multitimeframe_feature_specs(
        base_timeframe="1h", feature_timeframes=("15m", "4h", "1d")
    )
    config = MarketBuildConfig(
        base_timeframe="1h", features=specs, cross_asset_reference_symbol="BTCUSDT"
    )
    contracts = (
        InstrumentContract(
            symbol="BTCUSDT", listed_at=datetime(2025, 1, 1, tzinfo=UTC)
        ),
    )
    actual = builder.MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    calculate = core.calculate_feature_events

    def previous(spec, **kwargs):
        if spec.kind in _KINDS:
            spec = _OriginalSpec(
                **{f.name: getattr(spec, f.name) for f in fields(FeatureSpec)}
            )
        return calculate(spec, **kwargs)

    monkeypatch.setattr(builder, "calculate_feature_events", previous)
    monkeypatch.setattr(multitimeframe, "calculate_feature_events", previous)
    expected = builder.MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    assert actual.n_features == expected.n_features == 226
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for name, a in actual.identity_arrays().items():
        b = expected.identity_arrays()[name]
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


@pytest.mark.parametrize("length", [0, 8191, 8192, 8193, 16385])
@pytest.mark.parametrize("bad", [False, True])
def test_ratio_price_admission_is_bounded_and_checks_chunk_tail(
    monkeypatch, length, bad
):
    prices = np.full(length, 1.0)
    if bad and length:
        prices.view(np.uint64)[-1] = 0x7FF0000000000001
    prices.setflags(write=False)
    before = prices.tobytes()
    original = np.isfinite
    inspected = []

    def bounded(sample, *args, **kwargs):
        inspected.append(sample.size)
        return original(sample, *args, **kwargs)

    monkeypatch.setattr(core.np, "isfinite", bounded)
    with np.errstate(all="raise"):
        assert core._native_ratio_prices_safe(prices) == (not bad or not length)
    assert all(0 < count <= 8192 for count in inspected)
    assert sum(inspected) == length
    assert prices.tobytes() == before


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback", [2, 24, 97])
def test_native_scalar_ratio_matches_vector_division_across_binary64_exponents(
    kind, lookback
):
    rng = np.random.default_rng(164419)
    args = _inputs(1200)
    for field in ("high", "low", "close", "open_price"):
        exponent = rng.integers(-331, 332, size=len(args[field]))
        mantissa = rng.uniform(0.5, 1.0, size=len(exponent))
        args[field] = np.clip(np.ldexp(mantissa, exponent), 1e-100, 1e100)
    args["active"][51] = False
    args["row_present"][700:705] = False
    with np.errstate(all="raise"):
        actual = _events(kind, args, lookback)
        _exact(actual, _literal(kind, args, lookback))
        _exact(actual, _events(kind, args, lookback, original=True))
