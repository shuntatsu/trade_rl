"""Synthetic equivalence of the optional unused-OBV pass."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec
from trade_rl.data.features import core

_OBV = (FeatureKind.OBV_SLOPE, FeatureKind.OBV_CHANGE, FeatureKind.OBV_ACCELERATION)
_NON_OBV = (
    FeatureKind.LOG_RETURN,
    FeatureKind.BODY_RETURN,
    FeatureKind.HIGH_LOW_RANGE,
    FeatureKind.VOLUME_LOG_CHANGE,
)


def _run(kind, close, volume, mask):
    n = len(close)
    return core.calculate_feature_events(
        FeatureSpec(kind.value, kind, lookback=1),
        open_price=np.ones(n),
        high=np.full(n, 2.0),
        low=np.ones(n),
        close=close,
        volume=volume,
        funding_rate=np.zeros(n),
        funding_available=np.zeros(n, dtype=bool),
        row_present=mask,
        active=np.ones(n, dtype=bool),
    )


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            values = fn()
        except Exception as exc:
            result = ("error", type(exc), str(exc))
        else:
            result = (
                "values",
                tuple((x.shape, x.dtype.str, x.tobytes()) for x in values),
            )
    return result, tuple((w.category, str(w.message)) for w in seen)


def test_non_obv_native_prices_skip_the_unused_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 100
    close = np.linspace(1.0, 2.0, n)
    volume = np.ones(n)
    mask = np.ones(n, dtype=bool)
    mask[25] = False
    original = np.sign
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(core.np, "sign", counted)
    assert _run(FeatureKind.LOG_RETURN, close, volume, mask)[1].any()
    assert calls == 0
    assert _run(FeatureKind.OBV_SLOPE, close, volume, mask)[1].any()
    assert calls == 97  # 99 usable rows in two segments.


def test_obv_guard_outcomes_against_original_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny = np.nextafter(np.float64(0.0), np.float64(1.0))
    maxf = np.finfo(np.float64).max
    cases = (
        (np.array([1.0, 2.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0, 4.0])),
        (np.array([0.0, -0.0, tiny, 2 * tiny]), np.array([tiny, -tiny, 0.0, -0.0])),
        (np.array([tiny, 2 * tiny, tiny, 0.0]), np.array([maxf, -maxf, tiny, -tiny])),
        (np.array([maxf, 0.0, maxf, 1.0]), np.array([maxf, -maxf, tiny, 0.0])),
        (np.array([-maxf, maxf, 1.0, 2.0]), np.ones(4)),
        (np.array([np.nan, 1.0, 2.0, 3.0]), np.ones(4)),
        (np.array([np.inf, np.inf, 1.0, 2.0]), np.ones(4)),
        (
            np.array(
                [
                    0x7FF0000000000001,
                    0x3FF0000000000000,
                    0x4000000000000000,
                    0x4008000000000000,
                ],
                dtype=np.uint64,
            ).view(np.float64),
            np.ones(4),
        ),
        (np.ones(4), np.array([np.inf, 1.0, np.nan, 2.0])),
        (
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            np.ones(4, dtype=np.float32),
        ),
        (np.arange(1, 5), np.arange(4)),
        (np.array([1.0, 2.0, 3.0, 4.0], dtype=">f8"), np.ones(4, dtype=">f8")),
        (np.arange(1.0, 9.0)[::-2], np.arange(8.0, 0.0, -1.0)[::2]),
        (np.array([1.0, 2.0, 3.0, 4.0]).view(np.ma.MaskedArray), np.ones(4)),
        ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]),
        (np.array([1.0, 2.0, 3.0, 4.0], dtype=object), np.ones(4, dtype=object)),
        (np.array(["1", "2", "3", "4"]), np.ones(4)),
    )
    masks = (
        (True,) * 4,
        (False, True, True, False),
        (True, False, True, True),
        (False,) * 4,
    )
    # Force the original pass while keeping the actual numerical feature code.
    for (close, volume), kind, mask, mode in itertools.product(
        cases, _NON_OBV + _OBV, masks, ("raise", "warn", "ignore")
    ):
        present = np.array(mask, dtype=bool)
        candidate = _outcome(lambda: _run(kind, close, volume, present), mode)
        with monkeypatch.context() as context:
            context.setattr(core, "_obv_flow_required", lambda *args: True)
            original = _outcome(lambda: _run(kind, close, volume, present), mode)
        assert candidate == original, (kind, close, volume, mask, mode)


@pytest.mark.parametrize("kind", _NON_OBV)
def test_poisoned_unusable_tail_changes_dispatch_not_prefix(kind: FeatureKind) -> None:
    n = 20
    close = np.linspace(1.0, 2.0, n)
    volume = np.linspace(2.0, 3.0, n)
    present = np.ones(n, dtype=bool)
    present[10:] = False
    original = _run(kind, close, volume, present)
    poisoned_close = close.copy()
    poisoned_volume = volume.copy()
    poisoned_close[10:] = np.nan
    poisoned_volume[10:] = np.inf
    with np.errstate(all="raise"):
        poisoned = _run(kind, poisoned_close, poisoned_volume, present)
        prefix = _run(kind, close[:10], volume[:10], present[:10])
    for a, b, c in zip(original, poisoned, prefix, strict=True):
        assert a.dtype == b.dtype == c.dtype
        assert a.tobytes() == b.tobytes()
        assert a[:10].tobytes() == c.tobytes()


def test_dispatch_does_not_mutate_inputs_or_numpy_settings() -> None:
    close = np.arange(1.0, 17.0)[::-2]
    volume = np.arange(16.0, 0.0, -1.0)[::2]
    close.setflags(write=False)
    volume.setflags(write=False)
    before = (close.tobytes(), volume.tobytes())
    with np.errstate(all="raise"):
        settings = np.geterr()
        assert not core._obv_flow_required(FeatureKind.LOG_RETURN, close, volume)
        assert core._obv_flow_required(FeatureKind.OBV_SLOPE, close, volume)
        _run(FeatureKind.LOG_RETURN, close, volume, np.ones(len(close), dtype=bool))
        assert np.geterr() == settings
    assert before == (close.tobytes(), volume.tobytes())
