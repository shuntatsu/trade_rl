"""Schema dispatch must reject non-native tags before inspecting any Runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Never, cast

import pytest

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
    expected_shared = schema == "controlled_evidence_comparison_v4"
    assert inspected[0][1] is expected_shared
    assert inspected[1][1] is expected_shared
