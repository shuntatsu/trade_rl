"""Explicit pre-netting limits on individual sleeve mix coefficients."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tests.strategies.test_sleeve_combiner import _config, _history, _run, _sleeves
from trade_rl.strategies.allocation.sleeves import (
    SleeveCombinerError,
    SleeveMethod,
    VolatilityTarget,
    ZeroVariancePolicy,
)


@pytest.mark.parametrize("method", list(SleeveMethod))
def test_concentration_guard_rejects_without_redistributing(
    method: SleeveMethod,
) -> None:
    history = _history(np.diag([0.02**2, 0.0001**2]))
    sleeves = _sleeves(2, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    kwargs = {"fixed_weights": (0.1, 0.9)} if method is SleeveMethod.FIXED else {}
    config = _config(method, **kwargs)
    baseline = _run(sleeves, history, config)
    assert baseline.sleeve_weights[1] > 0.89
    assert baseline.combined_weights == (0.0, 0.0, 0.0)

    # A flat net position must not hide concentration in the underlying mix.
    with pytest.raises(SleeveCombinerError, match="s1") as exc:
        _run(sleeves, history, replace(config, max_sleeve_weights=(1.0, 0.25)))
    assert exc.value.reason == "sleeve_concentration"

    # Explicit but non-binding limits preserve all returned arithmetic.
    assert (
        _run(sleeves, history, replace(config, max_sleeve_weights=(1.0, 1.0)))
        == baseline
    )


def test_exact_limit_and_adjacent_float() -> None:
    history = _history(np.diag([0.02**2, 0.03**2]))
    sleeves = _sleeves(2)
    config = _config(
        SleeveMethod.FIXED,
        fixed_weights=(0.75, 0.25),
        vol_target=VolatilityTarget(target_vol=0.1, max_leverage=2.0),
        max_sleeve_weights=(0.75, 0.25),
    )
    assert _run(sleeves, history, config).sleeve_weights == (0.75, 0.25)
    with pytest.raises(SleeveCombinerError) as exc:
        _run(
            sleeves,
            history,
            replace(config, max_sleeve_weights=(0.75, math.nextafter(0.25, 0.0))),
        )
    assert exc.value.reason == "sleeve_concentration"


def test_check_applies_after_exclusion_renormalization() -> None:
    history = np.column_stack([_history(np.diag([0.02**2, 0.03**2])), np.zeros(60)])
    sleeves = _sleeves(3)
    config = _config(
        SleeveMethod.FIXED,
        fixed_weights=(0.375, 0.375, 0.25),
        zero_variance=ZeroVariancePolicy.EXCLUDE,
        max_sleeve_weights=(0.375, 0.375, 0.25),
    )
    with pytest.raises(SleeveCombinerError) as exc:
        _run(sleeves, history, config)
    assert exc.value.reason == "sleeve_concentration"
    assert _run(
        sleeves, history, replace(config, max_sleeve_weights=(0.5, 0.5, 0.0))
    ).sleeve_weights == (0.5, 0.5, 0.0)


def test_zero_limit_on_fixed_zero_weight_and_roster_mismatch() -> None:
    history = _history(np.diag([0.02**2, 0.03**2]))
    sleeves = _sleeves(2)
    config = _config(
        SleeveMethod.FIXED, fixed_weights=(1.0, 0.0), max_sleeve_weights=(1.0, 0.0)
    )
    assert _run(sleeves, history, config).sleeve_weights == (1.0, 0.0)
    with pytest.raises(SleeveCombinerError) as exc:
        _run(sleeves, history, replace(config, max_sleeve_weights=(1.0,)))
    assert exc.value.reason == "config"


@pytest.mark.parametrize(
    "limits",
    [
        (),
        [0.5, 0.5],
        (True, 1.0),
        (-0.1, 1.0),
        (0.5, 1.01),
        (math.nan, 1.0),
        (1.0, math.inf),
    ],
)
def test_bad_concentration_limit_is_rejected(limits: object) -> None:
    with pytest.raises((SleeveCombinerError, TypeError)):
        _config(SleeveMethod.INVERSE_VOL, max_sleeve_weights=limits)
