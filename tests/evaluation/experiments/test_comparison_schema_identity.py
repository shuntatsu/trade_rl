"""Synthetic immutable comparison schema identity checks."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.codec import _comparison_from_payload
from trade_rl.evaluation.experiments.contracts.comparison import ExperimentComparison
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)

SCHEMA = "controlled_experiment_comparison_v1"


class _SchemaAlias(str):
    def __ne__(self, other: object) -> bool:
        return False


def _comparison() -> ExperimentComparison:
    body = {"schema_version": "synthetic-test-only"}
    digest = content_digest(body)
    return ExperimentComparison(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        baseline_evidence_digest="c" * 64,
        candidate_evidence_digest="d" * 64,
        verification_digest="e" * 64,
        baseline_analysis_digest="f" * 64,
        candidate_analysis_digest="1" * 64,
        factor_effect_digest=digest,
        factor_effect={**body, "analysis_digest": digest},
    )


@pytest.mark.parametrize(
    "schema", [_SchemaAlias("unsupported_comparison"), _SchemaAlias(SCHEMA)]
)
def test_constructor_rejects_nonnative_schema(schema: str) -> None:
    with pytest.raises(
        ContractViolationError, match="unsupported ExperimentComparison schema"
    ):
        replace(_comparison(), schema_version=schema)


@pytest.mark.parametrize(
    "schema", [_SchemaAlias("unsupported_comparison"), _SchemaAlias(SCHEMA)]
)
def test_reader_rejects_nonnative_schema(schema: str) -> None:
    payload = _comparison().to_payload()
    payload["schema_version"] = schema
    with pytest.raises(
        ArtifactIntegrityError, match="comparison.json violates"
    ) as error:
        _comparison_from_payload(payload)
    assert isinstance(error.value.__cause__, ContractViolationError)
    assert str(error.value.__cause__) == "unsupported ExperimentComparison schema"


def test_unknown_native_schema_remains_rejected() -> None:
    comparison = _comparison()
    with pytest.raises(
        ContractViolationError, match="unsupported ExperimentComparison schema"
    ):
        replace(comparison, schema_version="unsupported_comparison")
    payload = comparison.to_payload()
    payload["schema_version"] = "unsupported_comparison"
    with pytest.raises(
        ArtifactIntegrityError, match="comparison.json violates"
    ) as error:
        _comparison_from_payload(payload)
    assert isinstance(error.value.__cause__, ContractViolationError)
    assert str(error.value.__cause__) == "unsupported ExperimentComparison schema"


def test_native_v1_identity_round_trips() -> None:
    comparison = _comparison()
    payload = json.loads(json.dumps(comparison.to_payload()))
    restored = _comparison_from_payload(payload)
    assert type(restored.schema_version) is str
    assert restored.schema_version == SCHEMA
    assert restored.to_payload() == payload
    assert restored.digest == comparison.digest == content_digest(payload)
    assert (
        restored.digest
        == "74d65bd556a32acb2a3bcab2ac51ebcf7f445a61d51ec750b85ae794bc6d986b"
    )
