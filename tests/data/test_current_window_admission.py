"""Current-row complete-window admission and causal feature parity."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec, NormalizationMode
from trade_rl.data.features import core

_COMPLETE_KINDS = (
    FeatureKind.GAP_RETURN,
    FeatureKind.VOLUME_LOG_CHANGE,
    FeatureKind.PARKINSON_VOLATILITY,
    FeatureKind.GARMAN_KLASS_VOLATILITY,
    FeatureKind.DOWNSIDE_VOLATILITY,
    FeatureKind.UPSIDE_VOLATILITY,
    FeatureKind.VOLATILITY_OF_VOLATILITY,
    FeatureKind.RANGE_EXPANSION,
    FeatureKind.LINEAR_REGRESSION_SLOPE,
    FeatureKind.TREND_R2,
    FeatureKind.MFI,
    FeatureKind.CMF,
    FeatureKind.VWAP_DISTANCE,
    FeatureKind.PRICE_VOLUME_CORRELATION,
    FeatureKind.OBV_CHANGE,
    FeatureKind.OBV_ACCELERATION,
    FeatureKind.RELATIVE_VOLUME,
    FeatureKind.LOG_RETURN,
    FeatureKind.REALIZED_VOLATILITY,
    FeatureKind.BOLLINGER_POSITION,
    FeatureKind.BOLLINGER_BANDWIDTH,
    FeatureKind.STOCHASTIC_K,
    FeatureKind.WILLIAMS_R,
    FeatureKind.CCI,
    FeatureKind.OBV_SLOPE,
    FeatureKind.ICHIMOKU_CHIKOU_DISTANCE,
    FeatureKind.ICHIMOKU_TENKAN_DISTANCE,
    FeatureKind.ICHIMOKU_KIJUN_DISTANCE,
    FeatureKind.ICHIMOKU_CLOUD_POSITION,
    FeatureKind.ICHIMOKU_CLOUD_THICKNESS,
    FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
    FeatureKind.ICHIMOKU_CLOUD_TWIST,
    # Deliberately partial-window policy: not part of complete-window admission.
    FeatureKind.VOLUME_ZSCORE,
)


def _scan(mask: np.ndarray, start: int, stop: int, **kwargs: int) -> bool:
    del kwargs
    return start >= 0 and bool(np.all(mask[start:stop]))


def _inputs(n: int) -> dict[str, np.ndarray]:
    x = np.arange(n, dtype=np.float64)
    c = 100.0 * np.exp(0.003 * x + 0.02 * np.sin(x / 4.0))
    o = c * np.exp(0.002 * np.cos(x / 7.0))
    return dict(
        open_price=o,
        high=np.maximum(o, c) * 1.01,
        low=np.minimum(o, c) * 0.99,
        close=c,
        volume=20.0 + (x % 19) * 3,
        funding_rate=np.zeros(n),
        funding_available=np.zeros(n, dtype=bool),
        row_present=np.ones(n, dtype=bool),
        active=np.ones(n, dtype=bool),
    )


def test_current_window_matches_exhaustive_slice_oracle() -> None:
    for size in range(1, 9):
        for pattern in itertools.product((False, True), repeat=size):
            mask = np.array(pattern, dtype=bool)
            run_start = 0
            for row, usable in enumerate(pattern):
                if not usable:
                    run_start = row + 1
                    continue
                for start in range(-1, size + 2):
                    assert core._window_is_valid(
                        mask, start, row + 1, usable_start=run_start
                    ) == _scan(mask, start, row + 1)


@pytest.mark.parametrize("start", [np.int64(-1), np.int64(1), True, 0.5, -0.5, 10**100])
def test_non_native_index_preserves_slice_result_or_error(start: object) -> None:
    mask = np.array([False, True, True, True])

    def result(fn):
        try:
            return ("value", fn())
        except (TypeError, ValueError) as exc:
            return ("exception", type(exc), str(exc))

    assert result(
        lambda: core._window_is_valid(mask, start, 4, usable_start=1)
    ) == result(lambda: _scan(mask, start, 4))


@pytest.mark.parametrize("kind", _COMPLETE_KINDS)
@pytest.mark.parametrize("lookback", [1, 7, 24, 96])
@pytest.mark.parametrize("normalized", [False, True])
def test_feature_admission_matches_naive_window_scan(
    kind: FeatureKind,
    lookback: int,
    normalized: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if kind is FeatureKind.ICHIMOKU_CHIKOU_DISTANCE:
        lookback = 26
    elif kind in (
        FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
        FeatureKind.ICHIMOKU_CLOUD_TWIST,
    ):
        lookback = 52
    data = _inputs(250)
    data["row_present"][[0, 11, 42, 43, 230]] = False
    data["active"][[9, 57, 58, 59, 225]] = False
    spec = FeatureSpec(
        kind.value,
        kind,
        lookback=lookback,
        normalization=NormalizationMode.ROLLING_ZSCORE
        if normalized
        else NormalizationMode.NONE,
        normalization_window=11,
        min_periods=2,
    )
    actual = core.calculate_feature_events(spec, **data)
    with monkeypatch.context() as context:
        context.setattr(core, "_window_is_valid", _scan)
        expected = core.calculate_feature_events(spec, **data)
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes()
    for cut in (0, 45, 60, 175):
        prefix = core.calculate_feature_events(
            spec, **{k: v[:cut] for k, v in data.items()}
        )
        for full, part in zip(actual, prefix, strict=True):
            assert full[:cut].tobytes() == part.tobytes()


def test_native_return_window_does_not_rescan_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _inputs(100)
    data["row_present"][21] = False
    data["active"][55] = False
    spec = FeatureSpec("log_return", FeatureKind.LOG_RETURN, lookback=7)
    original = np.all
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(core.np, "all", counted)
    actual = core.calculate_feature_events(spec, **data)
    assert actual[1].any()
    assert calls == 0
