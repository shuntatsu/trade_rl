"""Synthetic immutable comparison schema identity checks."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType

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
    with pytest.raises(ContractViolationError) as error:
        replace(comparison, **{field: _SchemaAlias(getattr(comparison, field))})
    assert str(error.value) == f"{field} must be a lowercase SHA-256 digest"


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


@pytest.mark.parametrize(
    "value", [False, True, 0, 0.0, -0.0, 7, 7.25, None, "", "日本語"]
)
def test_native_factor_effect_scalar_roundtrip(value: object) -> None:
    body = {"nested": {"sequence": [value]}}
    # Expected bytes are derived from the original input, not production output.
    expected = json.dumps(
        body, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = sha256(expected).hexdigest()
    comparison = replace(
        _comparison(),
        factor_effect_digest=digest,
        factor_effect={**body, "analysis_digest": digest},
    )
    payload = json.loads(json.dumps(comparison.to_payload()))
    restored = _comparison_from_payload(payload)
    for result in (comparison, restored):
        effect = result.to_payload()["factor_effect"]
        assert isinstance(effect, dict)
        actual = dict(effect)
        assert actual.pop("analysis_digest") == digest
        assert (
            json.dumps(
                actual,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            == expected
        )
        actual_value = actual["nested"]["sequence"][0]
        assert type(actual_value) is type(value)
        if isinstance(value, float):
            assert math.copysign(1.0, actual_value) == math.copysign(1.0, value)
        assert result.factor_effect_digest == digest
    assert restored.digest == comparison.digest
    assert restored.to_payload() == payload
    assert json.dumps(restored.to_payload()) == json.dumps(comparison.to_payload())


class _DictAlias(dict):
    pass


class _ListAlias(list):
    pass


def test_factor_effect_canonical_container_conversion_is_lossless() -> None:
    original = {"nested": {"sequence": [False, 0, -0.0, "日本語"]}}
    digest = sha256(
        json.dumps(
            original, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    assert digest == "8d8c46206caa65c346582c7754f2a12bc08c0ede235f59ad98d689f4a637a066"
    sequence = _ListAlias(original["nested"]["sequence"])
    nested = _DictAlias({"sequence": sequence})
    supplied = _DictAlias({"nested": nested, "analysis_digest": digest})
    comparison = replace(
        _comparison(), factor_effect_digest=digest, factor_effect=supplied
    )
    payload = comparison.to_payload()
    assert type(payload["factor_effect"]) is dict
    assert type(payload["factor_effect"]["nested"]) is dict
    assert type(payload["factor_effect"]["nested"]["sequence"]) is list
    sequence[0] = True
    nested["sequence"] = []
    supplied.clear()
    assert json.dumps(payload["factor_effect"], ensure_ascii=False) == json.dumps(
        {**original, "analysis_digest": digest}, ensure_ascii=False
    )
    assert comparison.to_payload() == payload
    assert (
        _comparison_from_payload(json.loads(json.dumps(payload))).digest
        == comparison.digest
    )


@pytest.mark.parametrize("wrap", [dict, _DictAlias, MappingProxyType])
def test_direct_comparison_rejects_key_alias_inside_sequence(wrap) -> None:
    body = {"nested": (wrap({_SchemaAlias("mode"): "valid"}),)}
    digest = content_digest(body)
    with pytest.raises(
        ContractViolationError, match="factor_effect must contain native JSON strings"
    ):
        replace(
            _comparison(),
            factor_effect_digest=digest,
            factor_effect={**body, "analysis_digest": digest},
        )


def test_direct_comparison_rejects_nonreference_root_key_alias() -> None:
    body = {_SchemaAlias("mode"): "valid"}
    digest = content_digest(body)
    with pytest.raises(
        ContractViolationError, match="factor_effect digest reference mismatch"
    ):
        replace(
            _comparison(),
            factor_effect_digest=digest,
            factor_effect={**body, "analysis_digest": digest},
        )


@dataclass
class _FactorContainer:
    nested: object


def test_direct_comparison_rejects_key_alias_in_dataclass() -> None:
    body = {"nested": _FactorContainer({_SchemaAlias("mode"): "valid"})}
    digest = content_digest(body)
    with pytest.raises(
        ContractViolationError, match="factor_effect must contain native JSON strings"
    ):
        replace(
            _comparison(),
            factor_effect_digest=digest,
            factor_effect={**body, "analysis_digest": digest},
        )


def test_native_dataclass_and_mapping_proxy_preserve_identity() -> None:
    body = {"nested": _FactorContainer(MappingProxyType({"mode": "valid"}))}
    expected = b'{"nested":{"nested":{"mode":"valid"}}}'
    digest = sha256(expected).hexdigest()
    comparison = replace(
        _comparison(),
        factor_effect_digest=digest,
        factor_effect={**body, "analysis_digest": digest},
    )
    assert comparison.factor_effect_digest == digest
    assert _comparison_from_payload(comparison.to_payload()).digest == comparison.digest


@pytest.mark.parametrize("bad", ["\ud800", "\udfff", "\ud83d\ude00"])
@pytest.mark.parametrize("as_key", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_comparison_rejects_invalid_utf8_factor_effect(bad, as_key, nested, reader):
    comparison = _comparison()
    invalid = {bad: "value"} if as_key else {"value": bad}
    body = {"nested": [invalid]} if nested else invalid
    effect = {**body, "analysis_digest": comparison.factor_effect_digest}
    if reader:
        payload = comparison.to_payload()
        payload["factor_effect"] = effect
        with pytest.raises(
            ArtifactIntegrityError, match="comparison.json violates"
        ) as error:
            _comparison_from_payload(payload)
        cause = error.value.__cause__
        assert type(cause) is ContractViolationError
        assert str(cause) == "factor_effect must be valid UTF-8"
        assert type(cause.__cause__) is UnicodeEncodeError
    else:
        with pytest.raises(
            ContractViolationError, match="factor_effect must be valid UTF-8"
        ) as error:
            replace(comparison, factor_effect=effect)
        assert type(error.value.__cause__) is UnicodeEncodeError


@pytest.mark.parametrize("wrap", [MappingProxyType, _FactorContainer])
@pytest.mark.parametrize("as_key", [False, True])
def test_direct_comparison_rejects_invalid_utf8_in_canonical_container(wrap, as_key):
    comparison = _comparison()
    invalid = {"\ud800": "value"} if as_key else {"value": "\udfff"}
    effect = {
        "nested": wrap(invalid),
        "analysis_digest": comparison.factor_effect_digest,
    }
    with pytest.raises(
        ContractViolationError, match="factor_effect must be valid UTF-8"
    ) as error:
        replace(comparison, factor_effect=effect)
    assert type(error.value.__cause__) is UnicodeEncodeError


def test_comparison_unicode_factor_effect_preserves_identity(tmp_path):
    body = {"日本語": ["é", "e\u0301", "\U0001f680", ""]}
    expected = json.dumps(
        body, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = sha256(expected).hexdigest()
    comparison = _comparison()
    effect = {**body, "analysis_digest": digest}
    expected_payload = {
        **comparison.to_payload(),
        "factor_effect_digest": digest,
        "factor_effect": effect,
    }
    expected_wire = json.dumps(
        expected_payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    result = replace(comparison, factor_effect_digest=digest, factor_effect=effect)
    assert result.to_payload() == expected_payload
    assert result.digest == sha256(expected_wire).hexdigest()
    wire_path = tmp_path / "comparison.json"
    wire_path.write_bytes(expected_wire)
    restored = _comparison_from_payload(
        json.loads(wire_path.read_text(encoding="utf-8"))
    )
    assert restored.to_payload() == expected_payload
    assert restored.digest == result.digest
    assert restored.factor_effect_digest == result.factor_effect_digest == digest


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_nonfinite_comparison_has_contract_error_taxonomy(bad, nested, reader):
    comparison = _comparison()
    effect = comparison.to_payload()["factor_effect"]
    value = {"values": [bad]} if nested else bad
    effect["score"] = value
    old_digest = comparison.digest
    if reader:
        payload = comparison.to_payload()
        payload["factor_effect"] = effect
        with pytest.raises(ArtifactIntegrityError) as error:
            _comparison_from_payload(payload)
        assert (
            str(error.value) == "comparison.json violates ExperimentComparison contract"
        )
        cause = error.value.__cause__
        assert type(cause) is ContractViolationError
    else:
        with pytest.raises(ContractViolationError) as error:
            replace(comparison, factor_effect=effect)
        cause = error.value
    assert str(cause) == "factor_effect contains invalid canonical JSON"
    assert type(cause.__cause__) is ValueError
    assert str(cause.__cause__) == "canonical JSON floats must be finite"
    assert effect["score"] is value
    assert comparison.digest == old_digest
    assert _comparison_from_payload(comparison.to_payload()).digest == old_digest


@pytest.mark.parametrize("reader", [False, True])
def test_comparison_classifies_integer_encoder_limit_after_native_conversion(reader):
    comparison = _comparison()
    digest = comparison.digest
    effect = comparison.to_payload()["factor_effect"]
    limit = sys.int_info.str_digits_check_threshold
    bad = 10**limit
    effect["score"] = bad
    prior_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(limit)
        if reader:
            payload = comparison.to_payload()
            payload["factor_effect"] = effect
            with pytest.raises(ArtifactIntegrityError) as caught:
                _comparison_from_payload(payload)
            assert (
                str(caught.value)
                == "comparison.json violates ExperimentComparison contract"
            )
            cause = caught.value.__cause__
            assert type(cause) is ContractViolationError
        else:
            with pytest.raises(ContractViolationError) as caught:
                replace(comparison, factor_effect=effect)
            cause = caught.value
        assert str(cause) == "factor_effect contains invalid canonical JSON"
        assert type(cause.__cause__) is ValueError
        assert "digit" in str(cause.__cause__)
        assert effect["score"] is bad
        assert comparison.digest == digest
        assert _comparison_from_payload(comparison.to_payload()).digest == digest
    finally:
        sys.set_int_max_str_digits(prior_limit)
