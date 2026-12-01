"""Stable tie groups preserve cross-sectional rank identity and admission."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from tests.data.test_builder_cross_asset_return_channel import _build
from tests.data.test_pair_history_buffer import _events, _exact
from trade_rl.data.contracts import FeatureKind
from trade_rl.data.features import cross_asset
from trade_rl.data.features.numerics import portable_mean


def _previous_ranks(values):
    """Original per-unique-value search, including noncanonical input behavior."""
    count = values.size
    if count <= 1:
        return np.zeros(count, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(count, dtype=np.float64)
    ranks[order] = np.arange(count, dtype=np.float64)
    unique, inverse = np.unique(values, return_inverse=True)
    for group in range(unique.size):
        members = np.flatnonzero(inverse == group)
        if members.size > 1:
            ranks[members] = float(portable_mean(ranks[members]))
    return 2.0 * ranks / float(count - 1) - 1.0


def _literal_ranks(values):
    """Rank by counting strictly smaller/equal values, without sorting."""
    items = values.tolist()
    count = len(items)
    if count <= 1:
        return np.zeros(count, dtype=np.float64)
    ranks = []
    for value in items:
        low = sum(other < value for other in items)
        tied = sum(other == value for other in items)
        ranks.append(math.fsum(range(low, low + tied)) / tied)
    return 2.0 * np.asarray(ranks) / float(count - 1) - 1.0


@pytest.mark.parametrize(
    "values,groups",
    [
        ([4.0, 2.0, 3.0, 1.0], 0),
        ([3.0, 2.0, 3.0, -0.0, 0.0, 1.0, 3.0], 2),
    ],
)
def test_native_rank_avoids_unique_and_visits_only_ties(monkeypatch, values, groups):
    values = np.array(values)
    expected = _literal_ranks(values)
    calls = []
    original = cross_asset.portable_mean

    def mean(items):
        calls.append(items.copy())
        return original(items)

    def no_unique(*args, **kwargs):
        pytest.fail("native rank must not perform a second unique-value sort")

    monkeypatch.setattr(cross_asset, "portable_mean", mean)
    monkeypatch.setattr(np, "unique", no_unique)
    actual = cross_asset._normalized_ranks(values)
    assert actual.tobytes() == expected.tobytes()
    assert len(calls) == groups
    assert all(len(group) > 1 for group in calls)


@pytest.mark.parametrize("size", [0, 1, 2, 3, 8, 32, 129, 257])
@pytest.mark.parametrize("pattern", ["unique", "ties", "flat", "nearby", "signed_zero"])
def test_finite_ranks_literal_bitwise_and_permutation(size, pattern):
    rng = np.random.default_rng(1681 + size)
    if pattern == "unique":
        values = rng.permutation(size).astype(np.float64)
    elif pattern == "ties":
        values = rng.integers(-3, 4, size=size).astype(np.float64)
    elif pattern == "flat":
        values = np.full(size, 1e308)
    elif pattern == "nearby":
        values = rng.choice([0.0, 5e-324, -5e-324, 1.0, np.nextafter(1.0, 2.0)], size)
    else:
        values = rng.choice([-0.0, 0.0, -1.0, 1.0], size)
    values = values[::-1]
    values.setflags(write=False)
    before = values.tobytes()
    actual = cross_asset._normalized_ranks(values)
    assert actual.dtype == np.float64
    assert actual.tobytes() == _literal_ranks(values).tobytes()
    assert actual.tobytes() == _previous_ranks(values).tobytes()
    permutation = rng.permutation(size)
    assert (
        cross_asset._normalized_ranks(values[permutation]).tobytes()
        == actual[permutation].tobytes()
    )
    assert values.tobytes() == before


class _ArraySubclass(np.ndarray):
    pass


@pytest.mark.parametrize(
    "case",
    [
        "float32",
        "big_endian",
        "ints",
        "complex",
        "object",
        "subclass",
        "nan",
        "snan",
        "inf",
        "matrix",
        "scalar",
    ],
)
@pytest.mark.parametrize("mode", ["raise", "warn", "ignore"])
def test_noncanonical_rank_retains_values_exceptions_and_warnings(case, mode):
    values = np.array([2.0, 0.0, -0.0, 2.0])
    if case == "float32":
        values = values.astype(np.float32)
    elif case == "big_endian":
        values = values.astype(">f8")
    elif case == "ints":
        values = values.astype(np.int64)
    elif case == "complex":
        values = values.astype(np.complex128) + 1j
    elif case == "object":
        values = values.astype(object)
    elif case == "subclass":
        values = values.view(_ArraySubclass)
    elif case == "nan":
        values[[0, 2]] = np.nan
    elif case == "snan":
        values.view(np.uint64)[[0, 2]] = 0x7FF0000000000001
    elif case == "inf":
        values[:] = [np.inf, -np.inf, np.inf, 0.0]
    elif case == "matrix":
        values = values.reshape(2, 2)
    elif case == "scalar":
        values = np.array(1.0)

    def outcome(fn):
        with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
            warnings.simplefilter("always")
            try:
                result = fn(values)
                out = (result.dtype, result.shape, result.tobytes())
            except Exception as exc:
                out = (type(exc), str(exc))
        return out, tuple((w.category, str(w.message)) for w in seen)

    assert outcome(cross_asset._normalized_ranks) == outcome(_previous_ranks)


def test_rank_large_ties_keep_fixed_order():
    values = np.repeat(np.array([-1.0, 0.0, 1.0]), [4097, 2, 3])[::-1]
    actual = cross_asset._normalized_ranks(values)
    assert actual.tobytes() == _previous_ranks(values).tobytes()


@pytest.mark.parametrize("lookback,minimum", [(1, 1), (4, 2), (24, 8)])
@pytest.mark.parametrize("use_indices", [True, False])
def test_rank_event_admission_and_prefix_match_previous(
    monkeypatch, lookback, minimum, use_indices
):
    rng = np.random.default_rng(1681)
    returns = rng.integers(-3, 4, size=(64, 8)).astype(np.float64) / 16
    available = rng.random(returns.shape) > 0.2
    indices = np.broadcast_to(
        np.arange(len(returns), dtype=np.int64)[:, None], returns.shape
    ).copy()
    indices[~available] = -1
    ages = rng.integers(0, 3, size=returns.shape).astype(np.float64)
    ids = indices if use_indices else None
    args = (
        FeatureKind.CROSS_SECTIONAL_MOMENTUM_RANK,
        returns,
        available,
        ages,
        ids,
        lookback,
        minimum,
    )
    actual = _events(*args)
    cutoff = 43
    prefix_ids = indices[:cutoff] if use_indices else None
    prefix = _events(
        args[0],
        returns[:cutoff],
        available[:cutoff],
        ages[:cutoff],
        prefix_ids,
        lookback,
        minimum,
    )
    _exact(prefix, tuple(array[:cutoff] for array in actual))
    monkeypatch.setattr(cross_asset, "_normalized_ranks", _previous_ranks)
    _exact(actual, _events(*args))


def test_rank_dataset_identity_matches_previous(monkeypatch):
    actual = _build(())
    monkeypatch.setattr(cross_asset, "_normalized_ranks", _previous_ranks)
    previous = _build(())
    assert actual.dataset_id == previous.dataset_id
    assert actual.identity_payload_json == previous.identity_payload_json
    assert actual.normalization_digest == previous.normalization_digest
    assert actual.identity_arrays().keys() == previous.identity_arrays().keys()
    for name, array in actual.identity_arrays().items():
        expected = previous.identity_arrays()[name]
        assert (array.dtype, array.shape, array.tobytes()) == (
            expected.dtype,
            expected.shape,
            expected.tobytes(),
        )
