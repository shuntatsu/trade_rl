"""Schema dispatch must reject non-native tags before inspecting any Runs."""

from __future__ import annotations

from typing import cast

import pytest

from trade_rl.evaluation.experiments.analysis import compare_evidence_sets
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError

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


class _UninspectedRuns(dict):
    def __len__(self) -> int:
        raise AssertionError("invalid schema inspected Runs")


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
