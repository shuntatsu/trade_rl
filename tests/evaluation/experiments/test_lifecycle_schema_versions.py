"""Lifecycle identities must reject unsupported wire schemas, not reinterpret them."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_failure import _defined_experiment
from tests.evaluation.experiments.test_workflow import _with_baseline
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments import (
    compare_experiment,
    decide_experiment,
    freeze_study,
    inspect_study,
    record_experiment_failure,
    run_experiment,
    verify_experiment,
)
from trade_rl.evaluation.experiments.codec import (
    _candidate_config_payload,
    _decision_from_payload,
    _definition_from_payload,
    _failure_from_payload,
    _freeze_from_payload,
    _verification_from_payload,
)
from trade_rl.evaluation.experiments.contracts.decision import (
    ExperimentDecision,
    ExperimentDecisionKind,
)
from trade_rl.evaluation.experiments.contracts.experiment import (
    ControlledFactor,
    ExperimentDefinition,
    ExperimentFailure,
)
from trade_rl.evaluation.experiments.contracts.study import StudyFreeze, StudyOutcome
from trade_rl.evaluation.experiments.delta import (
    ControlledVerification,
    ControlledVerificationStatus,
)
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)

from .test_contracts import resolved_config

# Literal compatibility vectors captured from the pre-fix baseline
# 082a1c9bf8595f8ad0c8f863bf43ac194f0b66a5, not the current serializer.
_V1_DIGESTS = {
    "ExperimentDefinition": (
        "controlled_experiment_definition_v1",
        "8924008b292e60d8adc14f4ae58237ea12b71d8011bcb7cc635f03f7428e6bf2",
    ),
    "ControlledVerification": (
        "controlled_verification_v1",
        "8bdcec80d16ac131a9899434f5d5d4bd0517f347a54672d89c1f55d363a3b217",
    ),
    "ExperimentDecision": (
        "controlled_experiment_decision_v1",
        "7c65bbf315151f6430adf8f673ca20220f781fa4dbe9c2087965018392f06aa6",
    ),
    "ExperimentFailure": (
        "controlled_experiment_failure_v1",
        "17a11777cda8c8819d73989b9708945442ddf336466b072b0137fe58eb6dc872",
    ),
    "StudyFreeze": (
        "controlled_study_freeze_v1",
        "43f79454ce97cb3888c9c5beb31765d6faf6f4243fd148041b84c897d6b391db",
    ),
}


def _records():
    config = resolved_config()
    now = datetime(2026, 9, 9, tzinfo=UTC)
    definition = ExperimentDefinition(
        study_digest="a" * 64,
        sequence=1,
        hypothesis="test",
        baseline_evidence_digest="b" * 64,
        factor=ControlledFactor.FEATURE_SET,
        candidate_requested_config_digest=content_digest(
            _candidate_config_payload(
                config, resolved_schema_version=config.schema_version
            )
        ),
        candidate_config=config,
    )
    verification = ControlledVerification(
        study_digest=definition.study_digest,
        experiment_digest=definition.digest,
        baseline_evidence_digest=definition.baseline_evidence_digest,
        candidate_evidence_digest="c" * 64,
        factor=definition.factor,
        status=ControlledVerificationStatus.CONTROLLED,
        changed_paths=(("feature_names",),),
        violations=(),
    )
    decision = ExperimentDecision(
        study_digest=definition.study_digest,
        experiment_digest=definition.digest,
        verification_digest=verification.digest,
        comparison_digest="d" * 64,
        decision=ExperimentDecisionKind.ACCEPT_CANDIDATE,
        rationale="test",
        decided_by="tester",
        decided_at=now,
    )
    failure = ExperimentFailure(
        study_digest=definition.study_digest,
        experiment_digest=definition.digest,
        reason="test",
        recorded_by="tester",
        recorded_at=now,
    )
    freeze = StudyFreeze(
        study_digest=definition.study_digest,
        experiment_decision_digests=(decision.digest,),
        outcome=StudyOutcome.WINNER,
        selected_evidence_digest=verification.candidate_evidence_digest,
        selected_strategy="ridge24",
        rationale="test",
        frozen_by="tester",
        frozen_at=now,
    )
    return (
        (definition, _definition_from_payload, ContractViolationError),
        (verification, _verification_from_payload, ArtifactIntegrityError),
        (decision, _decision_from_payload, ContractViolationError),
        (failure, _failure_from_payload, ContractViolationError),
        (freeze, _freeze_from_payload, ContractViolationError),
    )


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_unknown_rejected_by_constructor(record, reader, error):
    with pytest.raises(error, match="schema"):
        replace(
            record, schema_version=record.schema_version.removesuffix("v1") + "v999"
        )


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_unknown_rejected_by_reader(record, reader, error):
    payload = json.loads(canonical_json_bytes(record.to_payload()))
    payload["schema_version"] = record.schema_version.removesuffix("v1") + "v999"
    # No record contains its own digest; all upstream references are unchanged.
    # Check the cause so an unrelated lineage/digest rejection cannot pass.
    with pytest.raises(ArtifactIntegrityError) as raised:
        reader(payload)
    assert type(raised.value.__cause__) is error
    assert str(raised.value.__cause__) == f"unsupported {type(record).__name__} schema"


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_v1_preserves_canonical_identity(record, reader, error):
    payload = canonical_json_bytes(record.to_payload())
    decoded = reader(json.loads(payload))
    assert canonical_json_bytes(decoded.to_payload()) == payload
    schema, digest = _V1_DIGESTS[type(record).__name__]
    assert record.schema_version == schema
    assert decoded.schema_version == schema
    assert record.digest == decoded.digest == digest


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_requires_native_string(record, reader, error):
    class SchemaAlias(str):
        pass

    with pytest.raises(error, match="schema"):
        replace(record, schema_version=SchemaAlias(record.schema_version))


def test_public_inspection_rejects_unknown_freeze_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _ = _with_baseline(tmp_path, monkeypatch)
    frozen = freeze_study(
        root,
        outcome=StudyOutcome.NO_WINNER,
        rationale="synthetic inspection test",
        frozen_by="tester",
        frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    assert inspect_study(root).freeze == frozen
    path = root / "freeze.json"
    payload = json.loads(path.read_bytes())
    payload["schema_version"] = "controlled_study_freeze_v999"
    path.write_bytes(canonical_json_bytes(payload))
    with pytest.raises(
        ArtifactIntegrityError, match="freeze.json violates StudyFreeze contract"
    ) as raised:
        inspect_study(root)
    assert type(raised.value.__cause__) is ContractViolationError
    assert str(raised.value.__cause__) == "unsupported StudyFreeze schema"


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
@pytest.mark.parametrize(
    "invalid",
    [None, 1, True, [], {}, "", " v1"],
    ids=["null", "int", "bool", "array", "object", "empty", "foreign"],
)
def test_lifecycle_schema_invalid_json_types(record, reader, error, invalid):
    payload = json.loads(canonical_json_bytes(record.to_payload()))
    payload["schema_version"] = invalid
    with pytest.raises(ArtifactIntegrityError) as raised:
        reader(payload)
    expected = (
        f"unsupported {type(record).__name__} schema"
        if invalid == " v1"
        else "schema_version must be a non-empty string"
    )
    # The failure decoder only wraps ContractViolationError; its primitive
    # JSON string validation raises ArtifactIntegrityError directly. Other
    # decoders wrap that error in a record-specific integrity error.
    if isinstance(record, ExperimentFailure) and invalid != " v1":
        assert raised.value.__cause__ is None
        assert str(raised.value) == expected
    else:
        assert str(raised.value.__cause__) == expected


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_missing_field(record, reader, error):
    payload = json.loads(canonical_json_bytes(record.to_payload()))
    del payload["schema_version"]
    with pytest.raises(
        ArtifactIntegrityError,
        match="keys differ from contract: missing=.*schema_version",
    ):
        reader(payload)


@pytest.mark.parametrize(
    ("filename", "contract"),
    [
        ("definition.json", "ExperimentDefinition"),
        ("verification.json", "ControlledVerification"),
        ("decision.json", "ExperimentDecision"),
        ("failure.json", "ExperimentFailure"),
    ],
)
def test_public_inspection_rejects_unknown_experiment_record_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, contract: str
) -> None:
    root, dataset_root, _, _ = _defined_experiment(tmp_path, monkeypatch)
    now = datetime(2026, 9, 9, tzinfo=UTC)
    # Build only as far as the record under test. No later record depends on its
    # digest; all other identity references therefore remain valid on corruption.
    if filename == "failure.json":
        record_experiment_failure(
            root, 1, reason="synthetic failure", recorded_by="tester", recorded_at=now
        )
    elif filename in {"verification.json", "decision.json"}:
        run_experiment(root, 1, dataset_root=dataset_root)
        verify_experiment(root, 1)
        if filename == "decision.json":
            compare_experiment(root, 1)
            decide_experiment(
                root,
                1,
                decision=ExperimentDecisionKind.KEEP_BASELINE,
                rationale="synthetic decision",
                decided_by="tester",
                decided_at=now,
            )
    assert inspect_study(root).experiment_sequences == (1,)
    path = root / "experiments" / "0001" / filename
    original = path.read_bytes()
    payload = json.loads(original)
    payload["schema_version"] = _V1_DIGESTS[contract][0].removesuffix("v1") + "v999"
    path.write_bytes(canonical_json_bytes(payload))
    with pytest.raises(ArtifactIntegrityError) as raised:
        inspect_study(root)
    assert str(raised.value.__cause__) == f"unsupported {contract} schema"
    assert path.read_bytes() == canonical_json_bytes(payload)
    path.write_bytes(original)
    assert inspect_study(root).experiment_sequences == (1,)


class _VerificationDigestTrap(str):
    def __eq__(self, other: object) -> bool:
        raise AssertionError("digest compared before native type validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("digest compared before native type validation")

    def __hash__(self) -> int:
        raise AssertionError("digest hashed before native type validation")


@pytest.mark.parametrize(
    "field",
    (
        "study_digest",
        "experiment_digest",
        "baseline_evidence_digest",
        "candidate_evidence_digest",
    ),
)
@pytest.mark.parametrize(
    "alias_type", (type("VerificationDigestAlias", (str,), {}), _VerificationDigestTrap)
)
def test_verification_rejects_non_native_digest(field, alias_type):
    verification = _records()[1][0]
    with pytest.raises(
        ArtifactIntegrityError, match=f"^{field} must be a native string$"
    ):
        replace(verification, **{field: alias_type(getattr(verification, field))})


class _VerificationTupleTrap(tuple):
    def __iter__(self):
        raise AssertionError("tuple iterated before native type validation")

    def __hash__(self):
        raise AssertionError("tuple hashed before native type validation")


@pytest.mark.parametrize(
    "paths",
    [
        None,
        [("feature_names",)],
        ("feature_names",),
        (["feature_names"],),
        ((1,),),
        ((_VerificationDigestTrap("feature_names"),),),
        _VerificationTupleTrap((("feature_names",),)),
        (_VerificationTupleTrap(("feature_names",)),),
    ],
    ids=[
        "null",
        "list",
        "string-row",
        "list-row",
        "integer-part",
        "str-trap",
        "outer-trap",
        "row-trap",
    ],
)
def test_verification_requires_native_changed_path_tuples(paths):
    verification = _records()[1][0]
    with pytest.raises(
        ArtifactIntegrityError, match="^verification changed paths are not canonical$"
    ):
        replace(verification, changed_paths=paths)


@pytest.mark.parametrize(
    "violations",
    [
        None,
        ["mismatch"],
        "mismatch",
        (1,),
        (_VerificationDigestTrap("mismatch"),),
        _VerificationTupleTrap(("mismatch",)),
    ],
    ids=["null", "list", "string", "integer", "str-trap", "tuple-trap"],
)
def test_verification_requires_native_violation_tuple(violations):
    verification = _records()[1][0]
    with pytest.raises(
        ArtifactIntegrityError,
        match="^verification violations must be a native string tuple$",
    ):
        replace(
            verification,
            status=ControlledVerificationStatus.INVALID,
            violations=violations,
        )


def test_verification_native_invalid_record_roundtrip():
    verification = replace(
        _records()[1][0],
        status=ControlledVerificationStatus.INVALID,
        changed_paths=(),
        violations=("mismatch",),
    )
    restored = _verification_from_payload(
        json.loads(canonical_json_bytes(verification.to_payload()))
    )
    assert restored == verification
    assert restored.digest == verification.digest
    assert type(restored.changed_paths) is tuple
    assert type(restored.violations) is tuple
    assert type(restored.violations[0]) is str


class _LifecycleSchemaTrap(str):
    def __bool__(self) -> bool:
        raise AssertionError("schema truthiness before native type validation")

    def __eq__(self, other: object) -> bool:
        raise AssertionError("schema comparison before native type validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("schema comparison before native type validation")

    def __hash__(self) -> int:
        raise AssertionError("schema hashing before native type validation")

    def __str__(self) -> str:
        raise AssertionError("schema coercion before native type validation")


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
@pytest.mark.parametrize(
    "schema_type", [type("SchemaAlias", (str,), {}), _LifecycleSchemaTrap]
)
def test_lifecycle_reader_rejects_foreign_schema_before_operations(
    record, reader, error, schema_type
):
    schema = schema_type(record.schema_version)
    with pytest.raises(error, match="schema"):
        replace(record, schema_version=schema)
    payload = json.loads(canonical_json_bytes(record.to_payload()))
    payload["schema_version"] = schema
    with pytest.raises(ArtifactIntegrityError) as raised:
        reader(payload)
    primitive = (
        raised.value
        if isinstance(record, ExperimentFailure)
        else raised.value.__cause__
    )
    assert type(primitive) is ArtifactIntegrityError
    assert str(primitive) == "schema_version must be a non-empty string"
