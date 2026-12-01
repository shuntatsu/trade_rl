"""Schema dispatch must reject non-native tags before inspecting any Runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from math import log1p, prod
from statistics import mean, median
from typing import Never, cast

import pytest

from tests.evaluation.experiments.test_analysis import _run
from tests.evaluation.experiments.test_ppo_cross_seed_aggregation import (
    _with_shared_cash_portfolio,
    _with_terminal_settlement,
)
from trade_rl.artifacts.canonical import canonical_json_bytes, to_json_value
from trade_rl.evaluation.experiments import analysis
from trade_rl.evaluation.experiments.analysis import compare_evidence_sets
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.runs import LoadedCandidateRun

_SCHEMAS = tuple(f"controlled_evidence_comparison_v{n}" for n in range(1, 5))


class _SchemaAlias(str):
    """An ordinary string subclass is not a native wire tag."""


class _DispatchTrap(str):
    def __hash__(self) -> int:
        raise AssertionError("hash before native schema validation")

    def __eq__(self, other: object) -> bool:
        raise AssertionError("equality before native schema validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("inequality before native schema validation")

    def __str__(self) -> str:
        raise AssertionError("stringification before native schema validation")

    def __repr__(self) -> str:
        raise AssertionError("representation before native schema validation")


class _UninspectedRuns(Mapping[int, LoadedCandidateRun]):
    def _fail(self, *args: object, **kwargs: object) -> Never:
        raise AssertionError("invalid schema inspected Runs")

    __len__ = _fail
    __iter__ = _fail
    __getitem__ = _fail
    __contains__ = _fail
    __bool__ = _fail
    get = _fail
    keys = _fail
    items = _fail
    values = _fail


@pytest.mark.parametrize("schema", _SCHEMAS)
@pytest.mark.parametrize("tag_type", [_SchemaAlias, _DispatchTrap])
def test_non_native_schema_rejected_before_dispatch(
    schema: str, tag_type: type[str]
) -> None:
    with pytest.raises(
        ArtifactIntegrityError, match="^unsupported factor-effect comparison schema$"
    ):
        compare_evidence_sets(
            _UninspectedRuns(),
            _UninspectedRuns(),
            n_bootstrap=1,
            bootstrap_seed=0,
            schema_version=tag_type(schema),
        )


@pytest.mark.parametrize("schema", [None, True, 1, b"v1", [], "unsupported"])
def test_malformed_schema_rejected_before_runs(schema: object) -> None:
    with pytest.raises(
        ArtifactIntegrityError, match="^unsupported factor-effect comparison schema$"
    ):
        compare_evidence_sets(
            _UninspectedRuns(),
            _UninspectedRuns(),
            n_bootstrap=1,
            bootstrap_seed=0,
            schema_version=cast(str, schema),
        )


@pytest.mark.parametrize("schema", _SCHEMAS)
def test_native_schema_reaches_seed_roster_validation(schema: str) -> None:
    with pytest.raises(
        ArtifactIntegrityError, match="^analysis requires at least two seed Runs$"
    ):
        compare_evidence_sets(
            {}, {}, n_bootstrap=1, bootstrap_seed=0, schema_version=schema
        )


@pytest.mark.parametrize("schema", [None, *_SCHEMAS])
def test_native_schema_routes_both_rosters_without_comparison(
    monkeypatch: pytest.MonkeyPatch, schema: str | None
) -> None:
    baseline: dict[int, LoadedCandidateRun] = {}
    candidate: dict[int, LoadedCandidateRun] = {}
    inspected: list[tuple[Mapping[int, LoadedCandidateRun], bool]] = []

    class _StopBeforeComparison(Exception):
        pass

    def observe_roster(
        runs: Mapping[int, LoadedCandidateRun], *, include_shared_cash_ppo: bool
    ) -> tuple[tuple[int, ...], tuple[str, ...], dict]:
        inspected.append((runs, include_shared_cash_ppo))
        if len(inspected) == 2:
            raise _StopBeforeComparison
        return (), (), {}

    monkeypatch.setattr(analysis, "_validate_runs", observe_roster)
    with pytest.raises(_StopBeforeComparison):
        if schema is None:
            compare_evidence_sets(baseline, candidate, n_bootstrap=1, bootstrap_seed=0)
        else:
            compare_evidence_sets(
                baseline,
                candidate,
                n_bootstrap=1,
                bootstrap_seed=0,
                schema_version=schema,
            )
    assert len(inspected) == 2
    assert inspected[0][0] is baseline
    assert inspected[1][0] is candidate
    assert analysis._COMPARISON_SCHEMA == "controlled_evidence_comparison_v2"
    expected_shared = (
        schema or analysis._COMPARISON_SCHEMA
    ) == "controlled_evidence_comparison_v4"
    assert inspected[0][1] is expected_shared
    assert inspected[1][1] is expected_shared


@pytest.mark.parametrize("schema", [None, *_SCHEMAS])
def test_native_schema_completes_unmocked_comparison(schema):
    """Dispatch through real comparison arithmetic on deterministic synthetic Runs."""
    seeds = (0, 1, 2)
    paths = {
        0: (0.10, -0.20, 0.0, 0.0),
        1: (0.03, 0.02, 0.0, 0.0),
        2: (0.01, 0.0, 0.0, 0.0),
    }

    def make_run(seed, shift, portfolio):
        run = _with_shared_cash_portfolio(
            _with_terminal_settlement(_run(seed, candidate_shift=shift)),
            portfolio,
        )
        # v7 is a supported shared-cash result schema with explicit coverage;
        # v6 is not a shared-cash result schema.
        summary = to_json_value(run.summary)
        assert isinstance(summary, dict)
        summary["schema_version"] = "lean_candidate_result_v7"
        return replace(run, summary=summary)

    baseline_paths = {
        0: (0.02, -0.01, 0.0, 0.0),
        1: (-0.01, 0.01, 0.0, 0.0),
        2: (0.04, 0.0, -0.03, 0.0),
    }
    baseline = {seed: make_run(seed, 0.0, baseline_paths[seed]) for seed in seeds}
    candidate = {
        seed: make_run(seed, 0.002 * (seed + 1), paths[seed]) for seed in seeds
    }
    kwargs = {"n_bootstrap": 8, "bootstrap_seed": 13}
    if schema is None:
        result = compare_evidence_sets(baseline, candidate, **kwargs)
    else:
        result = compare_evidence_sets(
            baseline, candidate, schema_version=schema, **kwargs
        )

    expected_schema = schema or "controlled_evidence_comparison_v2"
    assert type(result["schema_version"]) is str
    assert result["schema_version"] == expected_schema
    assert set(result["by_symbol"]) == {"BTCUSDT", "ETHUSDT"}
    body = {key: value for key, value in result.items() if key != "analysis_digest"}
    assert result["analysis_digest"] == sha256(canonical_json_bytes(body)).hexdigest()

    # Independent compound-return and paired-return arithmetic; do not call
    # the production metric or comparison helper to calculate expected values.
    def total(values):
        return prod(1.0 + float(x) for x in values) - 1.0

    def max_drawdown(values):
        wealth = [1.0] + [
            prod(1.0 + float(x) for x in values[:i]) for i in range(1, len(values) + 1)
        ]
        return max(1.0 - value / max(wealth[: i + 1]) for i, value in enumerate(wealth))

    totals = {
        seed: [total(candidate[seed].returns[f"symbol_{i}_strategy_7"]) for i in (0, 1)]
        for seed in seeds
    }
    base_totals = {
        seed: [total(baseline[seed].returns[f"symbol_{i}_strategy_7"]) for i in (0, 1)]
        for seed in seeds
    }
    excesses = {
        seed: [totals[seed][i] - base_totals[seed][i] for i in (0, 1)] for seed in seeds
    }
    for i, symbol in enumerate(("BTCUSDT", "ETHUSDT")):
        strategies = result["by_symbol"][symbol]["strategies"]
        for seed in seeds:
            key = f"symbol_{i}_strategy_7"
            paired = strategies["ppo"]["by_seed"][str(seed)]
            left = candidate[seed].returns[key]
            right = baseline[seed].returns[key]
            assert paired["excess_total_return"] == pytest.approx(excesses[seed][i])
            assert paired["excess_log_return"] == pytest.approx(
                sum(
                    log1p(float(a)) - log1p(float(b))
                    for a, b in zip(left, right, strict=True)
                )
            )
            assert paired["mean_period_simple_excess"] == pytest.approx(
                mean(float(a) - float(b) for a, b in zip(left, right, strict=True))
            )
        assert strategies["ppo"]["seed_aggregate"][
            "median_excess_total_return"
        ] == pytest.approx(median(excesses[seed][i] for seed in seeds))
        trend = strategies["trend"]
        key = f"symbol_{i}_strategy_3"
        base_total = total(baseline[0].returns[key])
        candidate_total = total(candidate[0].returns[key])
        assert trend["baseline_metrics"]["total_return"] == pytest.approx(base_total)
        assert trend["candidate_metrics"]["total_return"] == pytest.approx(
            candidate_total
        )
        assert trend["paired"]["excess_total_return"] == pytest.approx(
            candidate_total - base_total
        )
    expected = (
        median(totals[0])
        if expected_schema == _SCHEMAS[0]
        else median(median(totals[seed][i] for seed in seeds) for i in (0, 1))
    )
    ppo = result["cross_symbol"]["ppo"]
    assert ppo["median_candidate_total_return"] == pytest.approx(expected)
    assert ppo["median_excess_total_return"] == pytest.approx(
        median(median(excesses[seed][i] for seed in seeds) for i in (0, 1))
    )

    if expected_schema in _SCHEMAS[:2]:
        assert "cross_seed" not in result
    else:
        cross_seed = result["cross_seed"]
        ppo = cross_seed["ppo"]
        assert ppo["median_candidate_total_return"] == pytest.approx(
            median(mean(totals[seed]) for seed in seeds)
        )
        assert ppo["median_excess_total_return"] == pytest.approx(
            median(mean(excesses[seed]) for seed in seeds)
        )
        for seed in seeds:
            row = ppo["by_seed"][str(seed)]
            assert row["mean_candidate_total_return"] == pytest.approx(
                mean(totals[seed])
            )
            assert row["mean_excess_total_return"] == pytest.approx(
                mean(excesses[seed])
            )
            assert row["worst_baseline_max_drawdown"] == pytest.approx(
                max(
                    max_drawdown(baseline[seed].returns[f"symbol_{i}_strategy_7"])
                    for i in (0, 1)
                )
            )
        if expected_schema == _SCHEMAS[3]:
            shared = cross_seed["shared_cash_ppo"]
            assert shared["seed_count"] == len(seeds)
            for seed in seeds:
                row = shared["by_seed"][str(seed)]
                assert row["baseline_total_return"] == pytest.approx(
                    total(baseline_paths[seed])
                )
                assert row["candidate_total_return"] == pytest.approx(
                    total(paths[seed])
                )
                assert row["excess_total_return"] == pytest.approx(
                    total(paths[seed]) - total(baseline_paths[seed])
                )
                assert row["baseline_max_drawdown"] == pytest.approx(
                    max_drawdown(baseline_paths[seed])
                )
                assert row["candidate_max_drawdown"] == pytest.approx(
                    max_drawdown(paths[seed])
                )
            assert shared["median_excess_total_return"] == pytest.approx(
                median(
                    total(paths[seed]) - total(baseline_paths[seed]) for seed in seeds
                )
            )
            assert shared["worst_candidate_max_drawdown"] == pytest.approx(0.20)
            assert shared["worst_baseline_max_drawdown"] == pytest.approx(
                max(max_drawdown(baseline_paths[seed]) for seed in seeds)
            )
        else:
            assert "shared_cash_ppo" not in cross_seed


def test_native_schema_checks_candidate_seed_roster_after_valid_baseline():
    baseline = {seed: _run(seed) for seed in (0, 1)}
    candidate = {seed: _run(seed) for seed in (0, 2)}
    with pytest.raises(
        ArtifactIntegrityError, match="^baseline/candidate PPO seed rosters must match$"
    ):
        compare_evidence_sets(baseline, candidate, n_bootstrap=8, bootstrap_seed=13)
