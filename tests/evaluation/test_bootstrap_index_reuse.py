"""Preserve historical draw order, gathered means and output identity."""

import math
from statistics import fmean

import numpy as np
import pytest

from trade_rl.evaluation.comparison.bootstrap import (
    BootstrapResult,
    moving_block_mean_test,
)


def _literal_draws(values, *, draws, seed, requested):
    n = len(values)
    block = math.ceil(math.sqrt(n)) if requested is None else min(requested, n)
    rng = np.random.default_rng(seed)
    data = np.array(values, dtype=np.float64)
    means = []
    for _ in range(draws):
        # Retain a literal scalar circular sampler, independent of production
        # scratch arrays and their shapes.
        sampled = []
        while len(sampled) < n:
            start = int(rng.integers(0, n))
            for k in range(block):
                sampled.append((start + k) % n)
        means.append(float(data[sampled[:n]].mean()))
    return np.array(means), block


@pytest.mark.parametrize("n", [2, 63, 127, 128, 129, 257, 1024, 4097])
@pytest.mark.parametrize("block", [None, 1, 2, 7, 127, 4098])
@pytest.mark.parametrize("seed", [0, 17, 124])
def test_every_resampled_mean_matches_literal_sampler(monkeypatch, n, block, seed):
    values = tuple(map(float, np.random.default_rng(n).normal(0.0001, 0.001, n)))
    draws = 11
    expected, effective = _literal_draws(
        values, draws=draws, seed=seed, requested=block
    )
    original_quantile = np.quantile
    lower, upper = original_quantile(expected, [0.025, 0.975])
    observed = fmean(values)
    p = (
        1.0
        if observed <= 0
        else float(
            (np.count_nonzero(expected - expected.mean() >= observed) + 1) / (draws + 1)
        )
    )
    seen = []

    def record(means, probabilities):
        seen.append(means.tobytes())
        return original_quantile(means, probabilities)

    monkeypatch.setattr(np, "quantile", record)
    actual = moving_block_mean_test(
        values, n_bootstrap=draws, seed=seed, block_size=block
    )
    assert seen == [expected.tobytes()]
    assert actual == BootstrapResult(p, float(lower), float(upper), effective)


def test_long_blocks_do_not_allocate_python_index_lists(monkeypatch):
    values = tuple(0.01 if i % 3 else -0.005 for i in range(4097))
    original_asarray = np.asarray
    large_index_lists = []

    def observe(value, *args, **kwargs):
        if type(value) is list and len(value) == len(values):
            large_index_lists.append(len(value))
        return original_asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", observe)
    result = moving_block_mean_test(values, n_bootstrap=17, seed=5)
    assert result.block_size == 65
    assert large_index_lists == []


@pytest.mark.parametrize("n, block", [(127, 7), (128, 7), (129, 1), (129, 129)])
def test_scalar_rng_stream_and_single_scratch_buffer(monkeypatch, n, block):
    draws = 5
    seed = 21
    values = tuple(0.002 if i % 2 else -0.001 for i in range(n))
    expected, _ = _literal_draws(values, draws=draws, seed=seed, requested=block)
    original_rng = np.random.default_rng
    original_empty = np.empty
    original_quantile = np.quantile
    calls = []
    scratch = []
    captured = []

    class ScalarRng:
        def __init__(self, actual):
            self.actual = actual

        def integers(self, low, high):
            calls.append((low, high))
            return self.actual.integers(low, high)

    def factory(actual_seed):
        assert actual_seed == seed
        return ScalarRng(original_rng(actual_seed))

    def empty(shape, *args, **kwargs):
        if type(shape) is tuple and len(shape) == 2:
            scratch.append(shape)
        return original_empty(shape, *args, **kwargs)

    def quantile(means, probabilities):
        captured.append(means.tobytes())
        return original_quantile(means, probabilities)

    monkeypatch.setattr(np.random, "default_rng", factory)
    monkeypatch.setattr(np, "empty", empty)
    monkeypatch.setattr(np, "quantile", quantile)
    moving_block_mean_test(values, n_bootstrap=draws, seed=seed, block_size=block)
    blocks = (n + block - 1) // block
    assert calls == [(0, n)] * (draws * blocks)
    assert captured == [expected.tobytes()]
    assert scratch == ([(blocks, block)] if n >= 128 and block > 1 else [])


def test_long_block_overflow_still_fails_closed():
    values = tuple(1e308 if i % 2 else -1e308 for i in range(257))
    # A finite observed mean cannot authorize an overflowing draw. The
    # alternating source includes same-sign adjacency after circular wrap.
    with pytest.raises(ValueError, match="finite"):
        moving_block_mean_test(values, n_bootstrap=50, seed=3, block_size=7)
