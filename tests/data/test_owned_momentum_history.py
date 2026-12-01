"""Cross-sectional momentum preserves native event admission and scalar sums."""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np
import pytest

from tests.data.test_builder_cross_asset_return_channel import _build
from tests.data.test_cross_sectional_rank_ties import _literal_ranks
from tests.data.test_pair_history_buffer import _events, _exact, _inputs
from trade_rl.data.contracts import FeatureKind
from trade_rl.data.features import numerics

_KIND = FeatureKind.CROSS_SECTIONAL_MOMENTUM_RANK


class _IntSubclass(int):
    pass


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            result = fn()
            out = tuple((a.dtype, a.shape, a.tobytes()) for a in result)
        except Exception as exc:
            out = (type(exc), str(exc))
    return out, tuple((w.category, str(w.message)) for w in seen)


def _literal(returns, available, ages, indices, lookback, minimum):
    n, m = returns.shape
    values = np.zeros_like(returns, dtype=np.float64)
    valid = np.zeros_like(available, dtype=bool)
    source = np.zeros_like(returns, dtype=np.float64)
    seen = [-1] * m
    histories = [[] for _ in range(m)]
    for i in range(n):
        eligible = []
        for j in range(m):
            if not available[i, j] or indices[i, j] == seen[j]:
                continue
            seen[j] = int(indices[i, j])
            histories[j].append(float(returns[i, j]))
            histories[j] = histories[j][-lookback:]
            if len(histories[j]) >= minimum:
                eligible.append(j)
        if not eligible:
            continue
        momentum = np.array([math.fsum(histories[j]) for j in eligible])
        values[i, eligible] = _literal_ranks(momentum)
        valid[i, eligible] = True
        source[i, eligible] = max(float(ages[i, j]) for j in eligible)
    return values, valid, source


@pytest.mark.parametrize(
    "lookback,minimum", [(1, 1), (24, 8), (256, 256), (257, 256), (10**30, 2)]
)
def test_owned_short_history_avoids_array_admission(monkeypatch, lookback, minimum):
    n = 260
    returns = np.arange(n * 2, dtype=np.float64).reshape(n, 2) / 8192
    available = np.ones_like(returns, dtype=bool)
    ages = np.zeros_like(returns)
    indices = np.broadcast_to(
        np.arange(n, dtype=np.int64)[:, None], returns.shape
    ).copy()
    original = numerics._sample
    sizes = []

    def sample(values, *, field):
        if field == "portable sum input":
            sizes.append(len(values))
        return original(values, field=field)

    monkeypatch.setattr(numerics, "_sample", sample)
    actual = _events(_KIND, returns, available, ages, indices, lookback, minimum)
    admitted = [
        min(i, lookback) for i in range(1, n + 1) if min(i, lookback) >= minimum
    ]
    assert sizes == [size for size in admitted if size > 256 for _ in range(2)]
    sizes.clear()
    expected = _events(
        _KIND, returns, available, ages, indices, lookback, minimum, legacy=True
    )
    assert sizes == [size for size in admitted for _ in range(2)]
    _exact(actual, expected)


@pytest.mark.parametrize(
    "lookback,minimum,legacy",
    [(_IntSubclass(4), 2, False), (4, _IntSubclass(2), False), (4, 2, True)],
)
def test_special_specs_keep_original_sum_admission(
    monkeypatch, lookback, minimum, legacy
):
    returns = np.ones((8, 3))
    available = np.ones_like(returns, dtype=bool)
    ages = np.zeros_like(returns)
    indices = np.broadcast_to(
        np.arange(8, dtype=np.int64)[:, None], returns.shape
    ).copy()
    original = numerics._sample
    count = 0

    def sample(values, *, field):
        nonlocal count
        if field == "portable sum input":
            count += 1
        return original(values, field=field)

    monkeypatch.setattr(numerics, "_sample", sample)
    actual = _events(
        _KIND, returns, available, ages, indices, lookback, minimum, legacy=legacy
    )
    assert count == 7 * 3
    assert actual[1].sum() == 7 * 3


@pytest.mark.parametrize(
    "lookback,minimum",
    [(1, 1), (4, 2), (24, 8), (256, 256), (257, 257), (10**30, 2), (4, 5)],
)
@pytest.mark.parametrize("case", ["ordinary", "ties", "float32", "endian", "strided"])
def test_momentum_matches_literal_and_legacy_with_causal_prefix(
    lookback, minimum, case
):
    if lookback in (256, 257):
        n = 265
        rng = np.random.default_rng(1682)
        returns = rng.normal(0, 0.02, (n, 4))
        available = np.ones_like(returns, dtype=bool)
        indices = np.broadcast_to(
            np.arange(n, dtype=np.int64)[:, None], returns.shape
        ).copy()
        ages = np.zeros_like(returns)
    else:
        returns, available, ages, indices = _inputs(80)
    if case == "ties":
        returns = np.round(returns * 16) / 16
    elif case == "float32":
        returns = returns.astype(np.float32)
    elif case == "endian":
        returns = returns.astype(">f8")
    elif case == "strided":
        returns, available, ages, indices = (
            a[:, ::-1] for a in (returns, available, ages, indices)
        )
    for a in (returns, available, ages, indices):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (returns, available, ages, indices))
    actual = _events(_KIND, returns, available, ages, indices, lookback, minimum)
    _exact(actual, _literal(returns, available, ages, indices, lookback, minimum))
    _exact(
        actual,
        _events(
            _KIND, returns, available, ages, indices, lookback, minimum, legacy=True
        ),
    )
    cut = len(returns) - 2
    _exact(
        _events(
            _KIND,
            returns[:cut],
            available[:cut],
            ages[:cut],
            indices[:cut],
            lookback,
            minimum,
        ),
        tuple(a[:cut] for a in actual),
    )
    _exact(
        _events(_KIND, returns, available, ages, None, lookback, minimum),
        _events(_KIND, returns, available, ages, None, lookback, minimum, legacy=True),
    )
    assert before == tuple(a.tobytes() for a in (returns, available, ages, indices))


@pytest.mark.parametrize(
    "lookback,minimum", [(1, 1), (4, 2), (4, 5), (256, 256), (257, 257)]
)
@pytest.mark.parametrize(
    "case",
    [
        "nan",
        "snan",
        "inf",
        "overflow",
        "invalid_after_overflow",
        "subnormal",
        "signed_zero",
    ],
)
def test_momentum_exception_warning_and_admission_order(lookback, minimum, case):
    n = 260 if lookback >= 256 else 6
    returns = np.full((n, 3), 0.125)
    if case == "nan":
        returns[0, 1] = math.nan
    elif case == "snan":
        returns.view(np.uint64)[0, 1] = 0x7FF0000000000001
    elif case == "inf":
        returns[0, 1] = math.inf
    elif case == "overflow":
        returns[:, 0] = 1e308
    elif case == "invalid_after_overflow":
        returns[:, 0] = 1e308
        returns[0, 1] = math.nan
    elif case == "subnormal":
        returns *= 1e-310
    else:
        returns[:, 0] = -0.0
        returns[:, 1] = 0.0
    available = np.ones_like(returns, dtype=bool)
    ages = np.zeros_like(returns)
    for missing in (False, True):
        mask = available.copy()
        if missing:
            mask[0] = False
        indices = np.broadcast_to(
            np.arange(n, dtype=np.int64)[:, None], returns.shape
        ).copy()
        indices[~mask] = -1
        for mode in ("raise", "warn", "ignore"):
            assert _outcome(
                lambda: _events(_KIND, returns, mask, ages, indices, lookback, minimum),
                mode,
            ) == _outcome(
                lambda: _events(
                    _KIND, returns, mask, ages, indices, lookback, minimum, legacy=True
                ),
                mode,
            )


def test_dataset_identity_matches_original_sum_path(monkeypatch):
    from trade_rl.data.features import cross_asset

    actual = _build(())
    # Bind the original reduction into the new owner seam.
    monkeypatch.setattr(cross_asset, "_sum_owned_float_history", numerics.portable_sum)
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


@pytest.mark.parametrize("size", [0, 1, 2, 24, 96, 255, 256, 257, 4097])
@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "cancellation",
        "overflow",
        "nan",
        "snan",
        "inf",
        "subnormal",
        "signed_zero",
    ],
)
def test_owned_scalar_sum_bits_exceptions_and_warning_order(size, case):
    rng = np.random.default_rng(1682 + size)
    values = rng.normal(size=size).tolist()
    if size:
        if case == "cancellation":
            values[::3] = [1e308] * len(values[::3])
            values[1::3] = [-1e308] * len(values[1::3])
        elif case == "overflow":
            values = [1e308] * size
        elif case == "nan":
            values[-1] = math.nan
        elif case == "snan":
            values[-1] = struct.unpack(">d", bytes.fromhex("7ff0000000000001"))[0]
        elif case == "inf":
            values[-1] = math.inf
        elif case == "subnormal":
            values = [v * 1e-310 for v in values]
        elif case == "signed_zero":
            values = [-0.0 if i % 2 else 0.0 for i in range(size)]
    before = b"".join(struct.pack(">d", v) for v in values)

    def outcome(fn, mode):
        with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
            warnings.simplefilter("always")
            try:
                result = ("value", struct.pack(">d", fn(values)))
            except Exception as exc:
                result = (type(exc), str(exc))
        return result, tuple((w.category, str(w.message)) for w in seen)

    for mode in ("raise", "warn", "ignore"):
        assert outcome(numerics._sum_owned_float_history, mode) == outcome(
            numerics.portable_sum, mode
        )
    assert before == b"".join(struct.pack(">d", v) for v in values)
