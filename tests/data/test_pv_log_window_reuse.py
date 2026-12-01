"""Prove price-volume log reuse, original fallback and causal equivalence."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np
import pytest

from tests.data.test_correlation_variance_reuse import _exact, _price_oracle
from trade_rl.data.contracts import FeatureKind, FeatureSpec
from trade_rl.data.features import core

_EPS = 1e-12


class _OriginalSpec(FeatureSpec):
    """A subclass disables the native rolling-log path."""


class _ArraySubclass(np.ndarray):
    pass


def _events(
    close: np.ndarray,
    volume: np.ndarray,
    present: np.ndarray,
    active: np.ndarray,
    lookback: int,
    *,
    original: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec = _OriginalSpec if original else FeatureSpec
    return core.calculate_feature_events(
        spec("pv", FeatureKind.PRICE_VOLUME_CORRELATION, lookback=lookback),
        open_price=close,
        high=close,
        low=close,
        close=close,
        volume=volume,
        funding_rate=np.zeros(len(close)),
        funding_available=np.zeros(len(close), dtype=bool),
        row_present=present,
        active=active,
    )


@pytest.mark.parametrize(
    "case",
    [
        "native",
        "close_float32",
        "volume_float32",
        "close_endian",
        "volume_endian",
        "close_subclass",
        "volume_subclass",
        "spec_subclass",
    ],
)
def test_pv_log_call_order_and_gap_reset(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    close = np.arange(1.0, 14.0)
    volume = np.arange(101.0, 114.0)
    present = np.ones(13, dtype=bool)
    active = present.copy()
    present[5] = False
    active[11] = False
    if case == "close_float32":
        close = close.astype("float32")
    elif case == "volume_float32":
        volume = volume.astype("float32")
    elif case == "close_endian":
        close = close.astype(">f8")
    elif case == "volume_endian":
        volume = volume.astype(">f8")
    elif case == "close_subclass":
        close = close.view(_ArraySubclass)
    elif case == "volume_subclass":
        volume = volume.view(_ArraySubclass)

    old_log = math.log
    calls: list[float] = []

    def counted(x: float) -> float:
        calls.append(float(x))
        return old_log(x)

    # Naive windows define the exact ordering, not merely the number of calls.
    last_start = -2
    full_calls: list[float] = []
    reuse_calls: list[float] = []
    for start in range(len(close) - 2):
        stop = start + 3
        if not all(present[start:stop] & active[start:stop]):
            continue
        full_calls.extend(float(x) for x in close[start:stop])
        full_calls.extend(float(x) for x in volume[start:stop])
        newest_start = stop - 1 if start == last_start + 1 else start
        reuse_calls.extend(float(x) for x in close[newest_start:stop])
        reuse_calls.extend(float(x) for x in volume[newest_start:stop])
        last_start = start
    assert len(full_calls) > len(reuse_calls) > 0
    monkeypatch.setattr(math, "log", counted)
    actual = _events(
        close, volume, present, active, 2, original=case == "spec_subclass"
    )
    assert calls == (reuse_calls if case == "native" else full_calls)
    calls.clear()
    expected = _events(close, volume, present, active, 2, original=True)
    assert calls == full_calls
    _exact(actual, expected)
    calls.clear()
    _events(close, volume, present, active, 99, original=case == "spec_subclass")
    assert calls == []
    calls.clear()
    _exact(
        actual,
        _events(close, volume, present, active, 2, original=case == "spec_subclass"),
    )
    assert calls == (reuse_calls if case == "native" else full_calls)


@pytest.mark.parametrize("lookback", [1, 2, 24, 96, 4097])
@pytest.mark.parametrize("case", ["floor", "strided", "extremes", "flat"])
def test_pv_exact_window_prefix_and_inputs(lookback: int, case: str) -> None:
    n = lookback + 8 if lookback > 4096 else 180
    x = np.arange(n, dtype=np.float64)
    close = 100.0 + np.sin(x / 7) + 0.001 * x
    volume = 20.0 + np.cos(x / 11)
    present = np.ones(n, dtype=bool)
    active = present.copy()
    if case == "floor":
        volume[::5] = -0.0
        volume[1::5] = -1.0
        volume[2::5] = math.ulp(0.0)
        volume[3::5] = _EPS
        volume[4::5] = np.nextafter(_EPS, math.inf)
    elif case == "strided":
        close = np.repeat(close, 2)[::-2]
        volume = np.repeat(volume, 2)[::2]
    elif case == "extremes":
        close[::5] = math.ulp(0.0)
        close[1::5] = np.finfo(np.float64).max
        volume[2::5] = np.finfo(np.float64).max
    else:
        close.fill(1.0)
    if lookback < 4097:
        present[15] = False
        active[30] = False
    close.setflags(write=False)
    volume.setflags(write=False)
    before = (close.tobytes(), volume.tobytes())
    with np.errstate(all="raise"):
        actual = _events(close, volume, present, active, lookback)
        _exact(actual, _price_oracle(close, volume, present, active, lookback))
        _exact(actual, _events(close, volume, present, active, lookback, original=True))
        cut = n - 2
        _exact(
            _events(close[:cut], volume[:cut], present[:cut], active[:cut], lookback),
            tuple(v[:cut] for v in actual),
        )
    assert before == (close.tobytes(), volume.tobytes())
    assert actual[1].any()


def _outcome(fn: Callable[[], tuple[np.ndarray, ...]], mode: str) -> tuple:
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            out = fn()
        except Exception as exc:
            result = ("error", type(exc), str(exc))
        else:
            result = ("values", tuple((a.shape, a.dtype.str, a.tobytes()) for a in out))
    return result, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize("field", ["close", "volume", "both"])
@pytest.mark.parametrize(
    "bad",
    [
        0.0,
        -1.0,
        math.ulp(0.0),
        math.inf,
        -math.inf,
        math.nan,
        np.finfo(np.float64).max,
        "snan",
    ],
)
def test_entering_bad_value_preserves_original_outcome(field, bad):
    close = 100.0 + np.sin(np.arange(18) / 3)
    volume = 10.0 + np.cos(np.arange(18) / 5)
    for name, target in (("close", close), ("volume", volume)):
        if field not in (name, "both"):
            continue
        if bad == "snan":
            target.view(np.uint64)[7] = 0x7FF0000000000001
        else:
            target[7] = bad
    active = np.ones(18, dtype=bool)
    present = active.copy()
    for mode in ("raise", "warn", "ignore"):
        for missing in (False, True):
            present[7] = not missing
            for lookback in (1, 3, 24):
                assert _outcome(
                    lambda: _events(close, volume, present, active, lookback), mode
                ) == _outcome(
                    lambda: _events(
                        close, volume, present, active, lookback, original=True
                    ),
                    mode,
                )
