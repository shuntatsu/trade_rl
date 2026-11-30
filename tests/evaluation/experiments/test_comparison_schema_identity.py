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


@pytest.mark.parametrize(
    "field",
    [
        "study_digest",
        "experiment_digest",
        "baseline_evidence_digest",
        "candidate_evidence_digest",
        "verification_digest",
        "baseline_analysis_digest",
        "candidate_analysis_digest",
        "factor_effect_digest",
    ],
)
def test_constructor_rejects_nonnative_digest(field: str) -> None:
    comparison = _comparison()
    with pytest.raises(ContractViolationError, match=field):
        replace(comparison, **{field: _SchemaAlias(getattr(comparison, field))})


def test_constructor_rejects_false_embedded_digest_identity() -> None:
    comparison = _comparison()
    body = {"schema_version": "synthetic-test-only"}
    assert comparison.factor_effect_digest != "0" * 64
    with pytest.raises(ContractViolationError, match="digest reference mismatch"):
        replace(
            comparison,
            factor_effect={**body, "analysis_digest": _SchemaAlias("0" * 64)},
        )


@pytest.mark.parametrize(
    "embedded_digest",
    [_SchemaAlias("0" * 64), "0" * 64, None],
)
def test_reader_rejects_false_embedded_digest_identity(
    embedded_digest: object,
) -> None:
    payload = _comparison().to_payload()
    payload["factor_effect"] = {
        "schema_version": "synthetic-test-only",
        "analysis_digest": embedded_digest,
    }
    with pytest.raises(
        ArtifactIntegrityError, match="comparison.json violates"
    ) as error:
        _comparison_from_payload(payload)
    assert isinstance(error.value.__cause__, ContractViolationError)
    assert str(error.value.__cause__) == "factor_effect digest reference mismatch"


def test_constructor_rejects_matching_but_nonnative_embedded_digest() -> None:
    comparison = _comparison()
    with pytest.raises(ContractViolationError, match="digest reference mismatch"):
        replace(
            comparison,
            factor_effect={
                "schema_version": "synthetic-test-only",
                "analysis_digest": _SchemaAlias(comparison.factor_effect_digest),
            },
        )


class _ReferenceKeyAlias(str):
    def __hash__(self) -> int:
        return hash("analysis_digest")

    def __eq__(self, other: object) -> bool:
        return other == "analysis_digest"


def test_constructor_rejects_false_embedded_digest_key() -> None:
    comparison = _comparison()
    with pytest.raises(
        ContractViolationError, match="factor_effect digest reference mismatch"
    ):
        replace(
            comparison,
            factor_effect={
                "schema_version": "synthetic-test-only",
                _ReferenceKeyAlias(
                    "not_analysis_digest"
                ): comparison.factor_effect_digest,
            },
        )


@pytest.mark.parametrize(
    "body",
    [
        {"nested": {"mode": _SchemaAlias("invalid")}},
        {"nested": {_SchemaAlias("mode"): "invalid"}},
        {"nested": [_SchemaAlias("invalid")]},
        {"mode": _SchemaAlias("invalid")},
    ],
)
@pytest.mark.parametrize("reader", [False, True])
def test_rejects_nested_nonnative_factor_effect_strings(
    body: dict[str, object], reader: bool
) -> None:
    comparison = _comparison()
    digest = content_digest(body)
    factor_effect = {**body, "analysis_digest": digest}
    if reader:
        payload = comparison.to_payload()
        payload.update(factor_effect_digest=digest, factor_effect=factor_effect)
        with pytest.raises(
            ArtifactIntegrityError, match="comparison.json violates"
        ) as error:
            _comparison_from_payload(payload)
        assert isinstance(error.value.__cause__, ContractViolationError)
        assert (
            str(error.value.__cause__)
            == "factor_effect must contain native JSON strings"
        )
    else:
        with pytest.raises(
            ContractViolationError,
            match="factor_effect must contain native JSON strings",
        ):
            replace(
                comparison, factor_effect_digest=digest, factor_effect=factor_effect
            )


def test_native_nested_factor_effect_preserves_identity() -> None:
    body = {"nested": {"mode": "valid", "sequence": ["日本語", 1, True, None, -0.0]}}
    digest = content_digest(body)
    comparison = replace(
        _comparison(),
        factor_effect_digest=digest,
        factor_effect={**body, "analysis_digest": digest},
    )
    payload = json.loads(json.dumps(comparison.to_payload()))
    assert _comparison_from_payload(payload).digest == comparison.digest
    assert _comparison_from_payload(payload).to_payload() == payload


@pytest.mark.parametrize("reader", [False, True])
def test_tampered_factor_effect_body_rejected(reader: bool) -> None:
    comparison = _comparison()
    effect = {
        "schema_version": "tampered",
        "analysis_digest": comparison.factor_effect_digest,
    }
    if reader:
        payload = comparison.to_payload()
        payload["factor_effect"] = effect
        with pytest.raises(
            ArtifactIntegrityError, match="comparison.json violates"
        ) as error:
            _comparison_from_payload(payload)
        assert isinstance(error.value.__cause__, ContractViolationError)
        assert str(error.value.__cause__) == "factor_effect content digest mismatch"
    else:
        with pytest.raises(
            ContractViolationError, match="factor_effect content digest mismatch"
        ):
            replace(comparison, factor_effect=effect)


def test_nondict_factor_effect_rejected_by_constructor_and_reader() -> None:
    comparison = _comparison()
    with pytest.raises(
        ContractViolationError, match="factor_effect must be a JSON object"
    ):
        replace(comparison, factor_effect=[])
    payload = comparison.to_payload()
    payload["factor_effect"] = []
    with pytest.raises(
        ArtifactIntegrityError, match="factor_effect must be a JSON object"
    ):
        _comparison_from_payload(payload)


def test_reader_rejects_matching_nonnative_embedded_digest() -> None:
    comparison = _comparison()
    payload = comparison.to_payload()
    payload["factor_effect"] = {
        "schema_version": "synthetic-test-only",
        "analysis_digest": _SchemaAlias(comparison.factor_effect_digest),
    }
    with pytest.raises(
        ArtifactIntegrityError, match="comparison.json violates"
    ) as error:
        _comparison_from_payload(payload)
    assert isinstance(error.value.__cause__, ContractViolationError)
    assert str(error.value.__cause__) == "factor_effect digest reference mismatch"


class _IntAlias(int):
    def __ne__(self, other: object) -> bool:
        return False


class _FloatAlias(float):
    def __ne__(self, other: object) -> bool:
        return False


@pytest.mark.parametrize(
    "field",
    [
        "study_digest",
        "experiment_digest",
        "baseline_evidence_digest",
        "candidate_evidence_digest",
        "verification_digest",
        "baseline_analysis_digest",
        "candidate_analysis_digest",
        "factor_effect_digest",
    ],
)
def test_reader_rejects_nonnative_digest(field: str) -> None:
    payload = _comparison().to_payload()
    payload[field] = _SchemaAlias(str(payload[field]))
    with pytest.raises(
        ArtifactIntegrityError, match="comparison.json violates"
    ) as error:
        _comparison_from_payload(payload)
    assert isinstance(error.value.__cause__, ContractViolationError)
    assert str(error.value.__cause__) == f"{field} must be a lowercase SHA-256 digest"


@pytest.mark.parametrize("value", [_IntAlias(7), _FloatAlias(7.25)])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_rejects_nonnative_factor_effect_numbers(
    value: int | float, nested: bool, reader: bool
) -> None:
    # A same-digest JSON round trip would otherwise change comparison behavior.
    assert not (value != 99)
    assert json.loads(json.dumps(value)) != 99
    body = {"value": {"sequence": [value]} if nested else value}
    digest = content_digest(body)
    factor_effect = {**body, "analysis_digest": digest}
    comparison = _comparison()
    if reader:
        payload = comparison.to_payload()
        payload.update(factor_effect_digest=digest, factor_effect=factor_effect)
        with pytest.raises(
            ArtifactIntegrityError, match="comparison.json violates"
        ) as error:
            _comparison_from_payload(payload)
        assert isinstance(error.value.__cause__, ContractViolationError)
        assert (
            str(error.value.__cause__)
            == "factor_effect must contain native JSON numbers"
        )
    else:
        with pytest.raises(
            ContractViolationError,
            match="factor_effect must contain native JSON numbers",
        ):
            replace(
                comparison, factor_effect_digest=digest, factor_effect=factor_effect
            )


@pytest.mark.parametrize("value", [7, 7.25, -0.0, True, None])
def test_native_factor_effect_scalar_roundtrip(value: object) -> None:
    body = {"nested": {"sequence": [value]}}
    digest = content_digest(body)
    comparison = replace(
        _comparison(),
        factor_effect_digest=digest,
        factor_effect={**body, "analysis_digest": digest},
    )
    payload = json.loads(json.dumps(comparison.to_payload()))
    restored = _comparison_from_payload(payload)
    assert restored.digest == comparison.digest
    assert restored.to_payload() == payload
    assert json.dumps(restored.to_payload()) == json.dumps(comparison.to_payload())
