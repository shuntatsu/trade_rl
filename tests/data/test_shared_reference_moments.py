"""Share reference moments only for proven identical ordered event windows."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.data.test_builder_cross_asset_return_channel import _build
from tests.data.test_pair_history_buffer import (
    _KINDS,
    _events,
    _exact,
    _literal,
    _NativeIntSubclass,
    _outcome,
)
from trade_rl.data.build import builder
from trade_rl.data.features import cross_asset as cross


def _synchronized(n, m):
    rng = np.random.default_rng(1688)
    r = rng.normal(0.0, 0.02, (n, m))
    available = np.ones_like(r, dtype=bool)
    ages = np.zeros_like(r)
    ids = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], r.shape).copy()
    return r, available, ages, ids


def _expected_reductions(available, ids, lookback, minimum):
    """Literal event-roster oracle, not the consecutive-counter algorithm."""
    histories = [[] for _ in range(available.shape[1])]
    reference = []
    seen = [-1] * available.shape[1]
    shared_count = 0
    separate_count = 0
    samples = 0
    for row, (mask, selected) in enumerate(zip(available, ids, strict=True)):
        fresh = [
            bool(usable and event > previous)
            for usable, event, previous in zip(mask, selected, seen, strict=True)
        ]
        for j, usable in enumerate(mask):
            if usable:
                seen[j] = int(selected[j])
        if not fresh[0]:
            continue
        reference.append(row)
        shareable = set()
        for j, new in enumerate(fresh):
            if not new:
                continue
            history = histories[j]
            history.append(row)
            if len(history) > lookback:
                del history[0]
            if len(history) < minimum:
                continue
            samples += 1
            if history == reference[-len(history) :]:
                shareable.add(tuple(history))
            else:
                separate_count += 1
        shared_count += len(shareable)
    return shared_count + separate_count, samples


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "pattern",
    [
        "sync",
        "staggered",
        "reference_gaps",
        "late_join",
        "rejoin",
        "same_size_different_events",
        "empty",
    ],
)
@pytest.mark.parametrize("lookback,minimum", [(3, 2), (12, 4), (10**30, 2), (3, 5)])
def test_shared_reference_only_for_identical_event_rosters(
    monkeypatch, kind, pattern, lookback, minimum
):
    r, available, ages, ids = _synchronized(50, 6)
    if pattern == "staggered":
        for j in range(1, 6):
            ids[:, j] //= j + 1
            r[:, j] = r[ids[:, j], j]
    elif pattern == "reference_gaps":
        available[::3, 0] = False
    elif pattern == "late_join":
        for j in range(1, 6):
            available[: j * 3, j] = False
    elif pattern == "rejoin":
        available[10:16, 2] = False
        available[4:22, 3] = False
        available[25::2, 4] = False
    elif pattern == "same_size_different_events":
        available[1::3, 1] = False
        available[2::3, 2] = False
    elif pattern == "empty":
        available[:] = False
    ids[~available] = -1
    ref_count, samples = _expected_reductions(available, ids, lookback, minimum)
    # All random reference windows with >=2 points are nondegenerate.
    expected = _literal(kind, r, available, ages, ids, lookback, minimum)
    original = cross._mean_and_variance
    calls = []

    def counted(values, *, mean_first):
        calls.append(values.tobytes())
        return original(values, mean_first=mean_first)

    monkeypatch.setattr(cross, "_mean_and_variance", counted)
    actual = _events(kind, r, available, ages, ids, lookback, minimum)
    _exact(actual, expected)
    assert int(actual[1].sum()) == samples
    assert len(calls) == ref_count + (samples if kind is _KINDS[0] else 0)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "lookback,minimum", [(1, 1), (4, 2), (24, 8), (257, 257), (4097, 4097), (10**30, 2)]
)
@pytest.mark.parametrize(
    "pattern", ["sync", "staggered", "flat", "strided", "float32", "endian"]
)
def test_shared_reference_matches_literal_legacy_and_prefix(
    kind, lookback, minimum, pattern
):
    n = 80 if lookback > 4097 else max(80, lookback + 5)
    r, available, ages, ids = _synchronized(n, 3)
    if pattern == "staggered":
        available[::3, 1] = False
        available[5:11, 2] = False
        available[::17, 0] = False
    elif pattern == "flat":
        r[:, 0] = 0.01
    elif pattern == "strided":
        r, available, ages, ids = (a[:, ::-1] for a in (r, available, ages, ids))
    elif pattern == "float32":
        r = r.astype(np.float32)
    elif pattern == "endian":
        r = r.astype(">f8")
    ids[~available] = -1
    for array in (r, available, ages, ids):
        array.setflags(write=False)
    before = tuple(a.tobytes() for a in (r, available, ages, ids))
    args = (kind, r, available, ages, ids, lookback, minimum)
    actual = _events(*args)
    _exact(actual, _literal(*args))
    _exact(actual, _events(*args, legacy=True))
    cut = n - 2
    _exact(
        _events(
            kind, r[:cut], available[:cut], ages[:cut], ids[:cut], lookback, minimum
        ),
        tuple(a[:cut] for a in actual),
    )
    _exact(
        _events(kind, r, available, ages, None, lookback, minimum),
        _events(kind, r, available, ages, None, lookback, minimum, legacy=True),
    )
    assert before == tuple(a.tobytes() for a in (r, available, ages, ids))


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback,minimum", [(4, 3), (257, 257)])
@pytest.mark.parametrize(
    "case",
    [
        "bad_ref",
        "bad_asset",
        "snan",
        "overflow",
        "flat_bad_asset",
        "subnormal",
        "signed_zero",
        "ref_and_asset_invalid",
    ],
)
def test_reference_reuse_does_not_reorder_errors(kind, lookback, minimum, case):
    r, available, ages, ids = _synchronized(lookback + 4, 5)
    available[2:4, 3] = False
    if case == "bad_ref":
        r[1, 0] = math.inf
    elif case == "bad_asset":
        r[1, 4] = math.nan
    elif case == "snan":
        r.view(np.uint64)[1, 0] = 0x7FF0000000000001
    elif case == "overflow":
        r[1, 0] = 1e308
    elif case == "flat_bad_asset":
        r[:, 0] = 0.01
        r[1, 4] = math.nan
    elif case == "subnormal":
        r *= 1e-310
    elif case == "signed_zero":
        r[::2, 0] = -0.0
        r[1::2, 0] = 0.0
    else:
        r[1, 0] = math.nan
        r[1, 1] = 1e308
    ids[~available] = -1
    args = (kind, r, available, ages, ids, lookback, minimum)
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(lambda: _events(*args), mode) == _outcome(
            lambda: _events(*args, legacy=True), mode
        )


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "legacy,lookback,minimum",
    [
        (True, 4, 2),
        (False, _NativeIntSubclass(4), 2),
        (False, 4, _NativeIntSubclass(2)),
    ],
)
def test_custom_spec_and_integer_subclass_keep_legacy_admission(
    monkeypatch, kind, legacy, lookback, minimum
):
    r, available, ages, ids = _synchronized(8, 3)
    expected = _events(kind, r, available, ages, ids, lookback, minimum, legacy=True)

    def forbidden(*args, **kwargs):
        pytest.fail("custom inputs must not take the owned-moment path")

    monkeypatch.setattr(cross, "_mean_and_variance", forbidden)
    _exact(
        _events(kind, r, available, ages, ids, lookback, minimum, legacy=legacy),
        expected,
    )


def test_shared_reference_dataset_identity(monkeypatch):
    actual = _build(())
    original = builder.calculate_cross_asset_feature_events

    def previous(spec, **kwargs):
        if spec.kind in _KINDS:
            from tests.data.test_pair_history_buffer import _LegacySpec

            spec = _LegacySpec(
                spec.name,
                spec.kind,
                lookback=spec.lookback,
                min_periods=spec.min_periods,
                max_staleness_hours=spec.max_staleness_hours,
            )
        return original(spec, **kwargs)

    monkeypatch.setattr(builder, "calculate_cross_asset_feature_events", previous)
    expected = _build(())
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for key, array in actual.identity_arrays().items():
        other = expected.identity_arrays()[key]
        assert (array.dtype, array.shape, array.tobytes()) == (
            other.dtype,
            other.shape,
            other.tobytes(),
        )
