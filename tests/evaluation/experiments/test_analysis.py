from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from trade_rl.evaluation.comparison.paired import compare_paired_returns
from trade_rl.evaluation.comparison.seed_robustness import (
    SeedEvaluation,
    summarize_seed_robustness,
)
from trade_rl.evaluation.experiments.analysis import (
    analyze_evidence_set,
    compare_evidence_sets,
)
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.metrics import evaluate_performance
from trade_rl.evaluation.runs.artifact import LoadedCandidateRun
from trade_rl.evaluation.series import ReturnKind, ReturnSeries

STRATEGIES = (
    "cash",
    "constant_long",
    "constant_short",
    "trend",
    "mean_reversion",
    "ridge24",
    "lightgbm24",
    "ppo",
)


def _series(values: tuple[float, ...]) -> ReturnSeries:
    return ReturnSeries(
        values=values,
        kind=ReturnKind.BASE_BAR,
        periods_per_year=365,
    )


def _metrics(
    values: tuple[float, ...], *, turnover: float, cost: float
) -> dict[str, object]:
    metrics = evaluate_performance(
        _series(values),
        turnover_total=turnover,
        total_cost=cost,
    )
    return {
        "total_return": metrics.total_return,
        "sharpe": metrics.sharpe,
        "sortino": metrics.sortino,
        "max_drawdown": metrics.max_drawdown,
        "turnover_total": metrics.turnover_total,
        "total_cost": metrics.total_cost,
        "funding_pnl": metrics.funding_pnl,
        "borrow_cost": metrics.borrow_cost,
        "n_trades": metrics.n_trades,
        "rebalance_events": metrics.rebalance_events,
        "termination_count": metrics.termination_count,
        "n_periods": metrics.n_periods,
        "return_kind": metrics.return_kind.value,
        "periods_per_year": metrics.periods_per_year,
    }


def _run(seed: int, *, candidate_shift: float = 0.0) -> LoadedCandidateRun:
    symbols = ("BTCUSDT", "ETHUSDT")
    base = {
        "cash": (0.0, 0.0, 0.0, 0.0),
        "constant_long": (0.01, -0.005, 0.002, 0.004),
        "constant_short": (-0.01, 0.005, -0.002, -0.004),
        "trend": (0.012, -0.003, 0.004, 0.005),
        "mean_reversion": (-0.004, 0.009, -0.002, 0.006),
        "ridge24": (0.008, 0.002, -0.001, 0.004),
        "lightgbm24": (0.009, 0.001, 0.0, 0.003),
        "ppo": (
            0.006 + 0.001 * seed,
            0.002,
            -0.001,
            0.004 + candidate_shift,
        ),
    }
    returns: dict[str, np.ndarray] = {}
    by_symbol: list[dict[str, object]] = []
    for symbol_index, symbol in enumerate(symbols):
        strategies: list[dict[str, object]] = []
        symbol_scale = 1.0 if symbol_index == 0 else 0.5
        for strategy_index, name in enumerate(STRATEGIES):
            values = tuple(
                float(
                    value * symbol_scale + (candidate_shift if name != "cash" else 0.0)
                )
                for value in base[name]
            )
            key = f"symbol_{symbol_index}_strategy_{strategy_index}"
            returns[key] = np.asarray(values, dtype=np.float64)
            turnover = 0.0 if name == "cash" else 1.0 + strategy_index * 0.1
            cost = turnover * 0.001
            strategies.append(
                {
                    "name": name,
                    "return_key": key,
                    "metrics": _metrics(values, turnover=turnover, cost=cost),
                }
            )
        by_symbol.append(
            {
                "symbol_index": symbol_index,
                "symbol": symbol,
                "strategies": strategies,
            }
        )
    return LoadedCandidateRun(
        root=Path(f"/synthetic/seed-{seed}"),
        summary={
            "schema_version": "lean_candidate_result_v1",
            "symbols": list(symbols),
            "candidate_config": {"ppo_seed": seed},
            "by_symbol": by_symbol,
        },
        returns=returns,
        provenance={},
    )


def _paired_payload(result) -> dict[str, object]:
    return {
        "excess_total_return": result.excess_total_return,
        "excess_log_return": result.excess_log_return,
        "mean_period_excess": result.mean_period_excess,
        "mean_period_simple_excess": result.mean_period_simple_excess,
        "p_value": result.p_value,
        "lower_ci": result.lower_ci,
        "upper_ci": result.upper_ci,
        "block_size": result.block_size,
    }


def test_analysis_requires_exact_symbol_strategy_matrix() -> None:
    run = _run(0)
    broken_summary = dict(run.summary)
    by_symbol = [dict(item) for item in run.summary["by_symbol"]]  # type: ignore[index]
    first = dict(by_symbol[0])
    first["strategies"] = list(first["strategies"])[:-1]  # type: ignore[arg-type]
    by_symbol[0] = first
    broken_summary["by_symbol"] = by_symbol
    broken = LoadedCandidateRun(
        root=run.root,
        summary=broken_summary,
        returns=run.returns,
        provenance=run.provenance,
    )

    with pytest.raises(ArtifactIntegrityError, match="matrix|strategy"):
        analyze_evidence_set({0: broken, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


def test_analysis_reuses_exact_paired_comparison_for_trend_vs_cash() -> None:
    runs = {0: _run(0), 1: _run(1)}
    payload = analyze_evidence_set(runs, n_bootstrap=100, bootstrap_seed=7)

    btc = payload["by_symbol"]["BTCUSDT"]  # type: ignore[index]
    expected = compare_paired_returns(
        _series(tuple(runs[0].returns["symbol_0_strategy_3"])),
        _series(tuple(runs[0].returns["symbol_0_strategy_0"])),
        n_bootstrap=100,
        seed=7,
    )
    assert btc["paired_vs_cash"]["trend"] == _paired_payload(expected)


def test_analysis_reuses_seed_robustness_for_ppo_vs_ridge24() -> None:
    runs = {0: _run(0), 1: _run(1)}
    payload = analyze_evidence_set(runs, n_bootstrap=100, bootstrap_seed=7)

    expected = summarize_seed_robustness(
        evaluation_label="BTCUSDT:ppo_vs_ridge24",
        seeds=tuple(
            SeedEvaluation(
                seed=seed,
                returns=_series(tuple(run.returns["symbol_0_strategy_7"])),
                turnover_total=float(
                    run.summary["by_symbol"][0]["strategies"][7]["metrics"][
                        "turnover_total"
                    ]  # type: ignore[index]
                ),
                total_cost=float(
                    run.summary["by_symbol"][0]["strategies"][7]["metrics"][
                        "total_cost"
                    ]  # type: ignore[index]
                ),
            )
            for seed, run in runs.items()
        ),
        baseline=_series(tuple(runs[0].returns["symbol_0_strategy_5"])),
        n_bootstrap=100,
        bootstrap_seed=7,
    )
    assert payload["by_symbol"]["BTCUSDT"]["ppo_seed_robustness_vs_ridge24"] == asdict(
        expected
    )  # type: ignore[index]


def test_compare_evidence_sets_matches_ppo_by_seed_without_combined_p_value() -> None:
    baseline = {0: _run(0), 1: _run(1)}
    candidate = {0: _run(0, candidate_shift=0.002), 1: _run(1, candidate_shift=-0.001)}
    payload = compare_evidence_sets(
        baseline,
        candidate,
        n_bootstrap=100,
        bootstrap_seed=11,
    )
    ppo = payload["by_symbol"]["BTCUSDT"]["strategies"]["ppo"]  # type: ignore[index]

    expected = {}
    for seed in (0, 1):
        paired = compare_paired_returns(
            _series(tuple(candidate[seed].returns["symbol_0_strategy_7"])),
            _series(tuple(baseline[seed].returns["symbol_0_strategy_7"])),
            n_bootstrap=100,
            seed=11 + seed,
        )
        expected[str(seed)] = _paired_payload(paired)
    assert ppo["by_seed"] == expected
    aggregate = ppo["seed_aggregate"]
    assert "p_value" not in aggregate
    values = [item["excess_total_return"] for item in expected.values()]
    assert aggregate == {
        "positive_seed_count": sum(value > 0.0 for value in values),
        "negative_seed_count": sum(value < 0.0 for value in values),
        "zero_seed_count": sum(value == 0.0 for value in values),
        "median_excess_total_return": float(np.median(values)),
        "worst_excess_total_return": min(values),
        "best_excess_total_return": max(values),
    }


def test_cross_symbol_summary_is_descriptive_only() -> None:
    baseline = {0: _run(0), 1: _run(1)}
    candidate = {0: _run(0, candidate_shift=0.001), 1: _run(1, candidate_shift=0.001)}
    payload = compare_evidence_sets(
        baseline,
        candidate,
        n_bootstrap=100,
        bootstrap_seed=3,
    )

    summary = payload["cross_symbol"]["trend"]  # type: ignore[index]
    assert "p_value" not in summary
    assert "confidence_interval" not in summary
    assert summary["positive_symbol_count"] == 2
    assert summary["negative_symbol_count"] == 0
    assert summary["symbol_count"] == 2
    assert summary["worst_excess_total_return"] <= summary["median_excess_total_return"]
    assert summary["median_excess_total_return"] <= summary["best_excess_total_return"]


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.zeros((4, 1)), id="two-dimensional"),
        pytest.param(np.array([0.0, np.nan, 0.0, 0.0]), id="nan"),
        pytest.param(np.array([0.0, np.inf, 0.0, 0.0]), id="inf"),
        pytest.param(np.array([1j, 0j, 0j, 0j]), id="complex"),
        pytest.param(np.zeros(4, dtype=np.bool_), id="bool"),
        pytest.param(np.array(["0"] * 4), id="text"),
    ],
)
def test_analysis_refuses_direct_invalid_return_arrays(values: np.ndarray) -> None:
    run = _run(0)
    key = "symbol_0_strategy_0"
    broken = LoadedCandidateRun(
        root=run.root,
        summary=run.summary,
        returns={**run.returns, key: values},
        provenance=run.provenance,
    )
    with pytest.raises(ArtifactIntegrityError, match="candidate return array"):
        analyze_evidence_set({0: broken, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


@pytest.mark.parametrize(
    ("row_index", "invalid_index"),
    [
        pytest.param(0, False, id="false-equals-zero"),
        pytest.param(1, True, id="true-equals-one"),
        pytest.param(0, 0.0, id="float-zero"),
        pytest.param(1, 1.0, id="float-one"),
    ],
)
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_analysis_refuses_noninteger_symbol_index(
    row_index: int, invalid_index: object, schema: str
) -> None:
    run = _run(0)
    raw_rows = run.summary["by_symbol"]
    assert isinstance(raw_rows, tuple)
    rows = [dict(row) for row in raw_rows]
    rows[row_index]["symbol_index"] = invalid_index
    broken = LoadedCandidateRun(
        root=run.root,
        summary={**run.summary, "schema_version": schema, "by_symbol": rows},
        returns=run.returns,
        provenance=run.provenance,
    )
    with pytest.raises(ArtifactIntegrityError, match="candidate symbol index mismatch"):
        analyze_evidence_set({0: broken, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
@pytest.mark.parametrize("invalid", ["true", 1, {}])
def test_analysis_rejects_malformed_terminal_state_before_coverage_downgrade(
    schema: str, invalid: object
) -> None:
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 5}
    summary["by_symbol"][0]["strategies"][0]["terminal_settlement_complete"] = invalid
    broken = LoadedCandidateRun(
        root=run.root, summary=summary, returns=run.returns, provenance=run.provenance
    )
    assert not broken.has_verified_full_evaluation_coverage
    with pytest.raises(
        ArtifactIntegrityError, match="terminal-settlement state is malformed"
    ):
        analyze_evidence_set({0: broken, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


@pytest.mark.parametrize("explicit_null", [False, True])
def test_analysis_preserves_historical_missing_symbol_index(
    explicit_null: bool,
) -> None:
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    for row in summary["by_symbol"]:
        if explicit_null:
            row["symbol_index"] = None
        else:
            row.pop("symbol_index")
    legacy = LoadedCandidateRun(
        root=run.root, summary=summary, returns=run.returns, provenance=run.provenance
    )
    assert analyze_evidence_set(
        {0: legacy, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7
    ) == analyze_evidence_set({0: run, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


class _ForgedAnalysisPeriodCount(int):
    def __eq__(self, other: object) -> bool:
        return other == 4

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)


class _ForgedAnnualFrequency(int):
    def __int__(self) -> int:
        return 730


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("n_periods", _ForgedAnalysisPeriodCount(5)),
        ("periods_per_year", _ForgedAnnualFrequency(365)),
    ],
)
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_candidate_owner_rejects_forged_integer_period_metadata(
    schema: str, field: str, invalid: int
) -> None:
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 4}
    metrics = summary["by_symbol"][0]["strategies"][0]["metrics"]
    metrics[field] = invalid
    # Reject before native normalization can turn forged numbers into
    # apparently valid period metadata at the analysis boundary.
    with pytest.raises(ValueError, match="native numbers"):
        LoadedCandidateRun(
            root=run.root,
            summary=summary,
            returns=run.returns,
            provenance=run.provenance,
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("n_periods", 5),
        ("periods_per_year", 0),
        ("n_periods", True),
        ("periods_per_year", 365.0),
    ],
)
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_analysis_still_rejects_invalid_native_period_metadata(schema, field, invalid):
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 4}
    summary["by_symbol"][0]["strategies"][0]["metrics"][field] = invalid
    broken = LoadedCandidateRun(
        root=run.root, summary=summary, returns=run.returns, provenance=run.provenance
    )
    with pytest.raises(ArtifactIntegrityError, match=f"candidate {field}"):
        analyze_evidence_set({0: broken, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


class _ForgedReturnKind(str):
    def __hash__(self) -> int:
        return hash("base_bar")

    def __eq__(self, other: object) -> bool:
        return other == "base_bar"


class _ForgedIntegerMetric(int):
    def __float__(self) -> float:
        return 0.0


class _ForgedFloatMetric(float):
    def __float__(self) -> float:
        return 0.0


@pytest.mark.parametrize(
    ("field", "invalid", "message"),
    [
        pytest.param(
            "return_kind",
            "unsupported",
            "candidate return kind",
            id="native-invalid-return-kind",
        ),
        pytest.param(
            "total_cost", "0.75", "candidate metric total_cost", id="text-cost"
        ),
        pytest.param("total_cost", True, "candidate metric total_cost", id="bool-cost"),
    ],
)
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_analysis_rejects_invalid_native_return_kind_and_metric_values(
    schema: str, field: str, invalid: object, message: str
) -> None:
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 4}
    strategy = summary["by_symbol"][0]["strategies"][-1]
    assert strategy["name"] == "ppo"
    strategy["metrics"][field] = invalid
    broken = LoadedCandidateRun(
        root=run.root,
        summary=summary,
        returns=run.returns,
        provenance=run.provenance,
    )
    stored = broken.summary["by_symbol"][0]["strategies"][-1]["metrics"][field]
    assert type(stored) is type(invalid)
    with pytest.raises(ArtifactIntegrityError, match=message):
        analyze_evidence_set({0: broken, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7)


@pytest.mark.parametrize(
    "invalid",
    [_ForgedIntegerMetric(7), _ForgedFloatMetric(0.75)],
    ids=["integer-cost-conversion", "float-cost-conversion"],
)
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_candidate_owner_rejects_forged_metric_number_before_analysis(schema, invalid):
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 4}
    strategy = summary["by_symbol"][0]["strategies"][-1]
    assert strategy["name"] == "ppo"
    strategy["metrics"]["total_cost"] = invalid
    with pytest.raises(ValueError, match="native numbers"):
        LoadedCandidateRun(
            root=run.root,
            summary=summary,
            returns=run.returns,
            provenance=run.provenance,
        )


@pytest.mark.parametrize("wire", ["unsupported", "base_bar"])
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_candidate_owner_rejects_forged_return_kind_before_analysis(schema, wire):
    from trade_rl.artifacts.canonical import to_json_value

    run = _run(0)
    summary = to_json_value(run.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 4}
    strategy = summary["by_symbol"][0]["strategies"][-1]
    assert strategy["name"] == "ppo"
    strategy["metrics"]["return_kind"] = _ForgedReturnKind(wire)
    # An invalid text alias cannot survive as a frozen Candidate owner.
    with pytest.raises(ValueError, match="native strings"):
        LoadedCandidateRun(
            root=run.root,
            summary=summary,
            returns=run.returns,
            provenance=run.provenance,
        )


class _SeedSortTrap(int):
    def __lt__(self, other: object) -> bool:
        raise AssertionError("foreign seed comparison")


@pytest.mark.parametrize("invalid_seed", ["1", 1.5, True, -1, _SeedSortTrap(1)])
@pytest.mark.parametrize(
    "entrypoint", ["analyze", "compare_baseline", "compare_candidate"]
)
def test_analysis_rejects_invalid_seed_before_sort(invalid_seed, entrypoint) -> None:
    runs = {0: _run(0), invalid_seed: _run(1)}
    with pytest.raises(ArtifactIntegrityError, match="seed roster is malformed"):
        if entrypoint == "analyze":
            analyze_evidence_set(runs, n_bootstrap=8, bootstrap_seed=7)
        elif entrypoint == "compare_baseline":
            compare_evidence_sets(
                runs, {0: _run(0), 1: _run(1)}, n_bootstrap=8, bootstrap_seed=7
            )
        else:
            compare_evidence_sets(
                {0: _run(0), 1: _run(1)}, runs, n_bootstrap=8, bootstrap_seed=7
            )


def _encode_frozen_mapping(value: object) -> dict:
    if isinstance(value, MappingProxyType):
        return dict(value)
    raise TypeError(f"unexpected JSON object: {type(value)}")


def _assert_same_canonical_seed_payload(actual, expected) -> None:
    assert actual["seeds"] == expected["seeds"] == [0, 1]
    assert actual == expected
    for payload in (actual, expected):
        body = {
            key: value for key, value in payload.items() if key != "analysis_digest"
        }
        encoded = json.dumps(
            body,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_encode_frozen_mapping,
        ).encode("utf-8")
        assert payload["analysis_digest"] == sha256(encoded).hexdigest()
    assert actual["analysis_digest"] == expected["analysis_digest"]


def test_analysis_native_seed_order_preserves_payload() -> None:
    runs = {0: _run(0), 1: _run(1)}
    reversed_runs = dict(reversed(tuple(runs.items())))
    kwargs = {"n_bootstrap": 8, "bootstrap_seed": 7}
    _assert_same_canonical_seed_payload(
        analyze_evidence_set(reversed_runs, **kwargs),
        analyze_evidence_set(runs, **kwargs),
    )


@pytest.mark.parametrize(
    "reverse_baseline,reverse_candidate", [(True, False), (False, True), (True, True)]
)
def test_comparison_native_seed_order_preserves_distinct_payload(
    reverse_baseline, reverse_candidate
) -> None:
    baseline = {0: _run(0), 1: _run(1)}
    candidate = {0: _run(0, candidate_shift=0.002), 1: _run(1, candidate_shift=-0.001)}
    kwargs = {"n_bootstrap": 8, "bootstrap_seed": 7}
    expected = compare_evidence_sets(baseline, candidate, **kwargs)
    assert expected != compare_evidence_sets(baseline, baseline, **kwargs)
    actual = compare_evidence_sets(
        dict(reversed(tuple(baseline.items()))) if reverse_baseline else baseline,
        dict(reversed(tuple(candidate.items()))) if reverse_candidate else candidate,
        **kwargs,
    )
    _assert_same_canonical_seed_payload(actual, expected)


@pytest.mark.parametrize(
    ("field", "alias", "message"),
    [
        ("n_periods", _ForgedAnalysisPeriodCount(5), "candidate n_periods"),
        ("periods_per_year", _ForgedAnnualFrequency(365), "candidate periods_per_year"),
        ("total_cost", _ForgedIntegerMetric(7), "candidate metric total_cost"),
        ("total_cost", _ForgedFloatMetric(0.75), "candidate metric total_cost"),
    ],
)
@pytest.mark.parametrize(
    "schema", ["lean_candidate_result_v1", "lean_candidate_result_v10"]
)
def test_analysis_defense_in_depth_rejects_legacy_forged_numbers(
    schema, field, alias, message
):
    from trade_rl.artifacts.canonical import to_json_value

    native = _run(0)
    summary = to_json_value(native.summary)
    assert isinstance(summary, dict)
    summary["schema_version"] = schema
    summary["evaluation"] = {"expected_periods": 4}
    summary["by_symbol"][0]["strategies"][-1]["metrics"][field] = alias
    # Test-only simulation of an older malformed owner: the current public
    # constructor intentionally rejects this input. Keep an independent
    # oracle for the analysis-side guard without weakening that constructor.
    malformed = object.__new__(LoadedCandidateRun)
    for key, value in (
        ("root", native.root),
        ("summary", summary),
        ("returns", native.returns),
        ("provenance", native.provenance),
    ):
        object.__setattr__(malformed, key, value)
    assert (
        malformed.summary["by_symbol"][0]["strategies"][-1]["metrics"][field] is alias
    )
    with pytest.raises(ArtifactIntegrityError, match=message):
        analyze_evidence_set(
            {0: malformed, 1: _run(1)}, n_bootstrap=100, bootstrap_seed=7
        )
