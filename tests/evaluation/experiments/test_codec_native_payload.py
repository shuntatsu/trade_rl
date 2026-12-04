"""In-memory Study codecs must admit native JSON before foreign hooks."""

import hashlib
import json
import sys
from datetime import UTC, datetime

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.experiments import codec
from trade_rl.evaluation.experiments.contracts import (
    ExperimentDecision,
    ExperimentDecisionKind,
)
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.inspection import inspect_study
from trade_rl.evaluation.experiments.store import StudyStore


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("foreign class hook")


class _TextTrap(str):
    def __bool__(self):
        raise AssertionError("foreign truthiness hook")


class _DecisionAlias(str):
    def __hash__(self):
        return hash("KEEP_BASELINE")

    def __eq__(self, other):
        return other == "KEEP_BASELINE"


class _DatetimeAlias(str):
    def replace(self, *args, **kwargs):
        return "2026-09-10T00:00:00+00:00"


class _ListAlias(list):
    def __iter__(self):
        return iter([2, 5])


class _ListTrap(list):
    def __iter__(self):
        raise AssertionError("foreign list iterator")


class _DictTrap(dict):
    def get(self, *args, **kwargs):
        raise AssertionError("foreign dict get")

    def __iter__(self):
        raise AssertionError("foreign dict iterator")


def _decision_payload():
    decision = ExperimentDecision(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        verification_digest="c" * 64,
        comparison_digest="d" * 64,
        decision=ExperimentDecisionKind.KEEP_BASELINE,
        rationale="synthetic",
        decided_by="test",
        decided_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    return json.loads(canonical_json_bytes(decision.to_payload()))


@pytest.mark.parametrize("kind", ["alias", "class", "truthiness"])
def test_decision_reader_rejects_non_native_enum_wire(kind):
    payload = _decision_payload()
    payload["decision"] = {
        "alias": lambda: _DecisionAlias("unregistered-decision"),
        "class": _ClassTrap,
        "truthiness": lambda: _TextTrap("KEEP_BASELINE"),
    }[kind]()
    with pytest.raises(ArtifactIntegrityError, match="decision"):
        codec._decision_from_payload(payload)


def test_decision_reader_rejects_timestamp_substitution():
    payload = _decision_payload()
    payload["decided_at"] = _DatetimeAlias("not-a-timestamp")
    with pytest.raises(
        ArtifactIntegrityError,
        match="decision.json violates ExperimentDecision contract",
    ) as caught:
        codec._decision_from_payload(payload)
    assert type(caught.value.__cause__) is ArtifactIntegrityError
    assert str(caught.value.__cause__) == "decided_at must be a non-empty string"


@pytest.mark.parametrize("kind", ["alias", "iterator", "class"])
def test_study_reader_rejects_non_native_seed_roster(kind):
    payload = study_plan().to_payload()
    payload["ppo_seeds"] = {
        "alias": lambda: _ListAlias([999]),
        "iterator": lambda: _ListTrap([2, 5]),
        "class": _ClassTrap,
    }[kind]()
    with pytest.raises(ArtifactIntegrityError, match="ppo_seeds"):
        codec._study_plan_from_payload(payload)


@pytest.mark.parametrize("field", ["signal_name", "fit_cutoff", "feature_names"])
@pytest.mark.parametrize("kind", ["class", "truthiness"])
def test_resolved_reader_rejects_text_before_hooks(field, kind):
    payload = resolved_config().to_payload()
    value = _ClassTrap() if kind == "class" else _TextTrap("signal")
    payload[field] = [value, "volatility"] if field == "feature_names" else value
    with pytest.raises(ArtifactIntegrityError, match=field):
        codec._resolved_from_payload(payload, field="run")


@pytest.mark.parametrize(
    "reader",
    [
        codec._study_plan_from_payload,
        codec._definition_from_payload,
        codec._verification_from_payload,
        codec._comparison_from_payload,
        codec._decision_from_payload,
        codec._failure_from_payload,
        codec._freeze_from_payload,
        lambda payload: codec._resolved_from_payload(payload, field="run"),
        lambda payload: codec._analysis_binding_from_payload(
            payload, expected_evidence_fingerprint="a" * 64
        ),
    ],
)
def test_codec_roots_reject_foreign_dict_before_access(reader):
    with pytest.raises(ArtifactIntegrityError, match="JSON object"):
        reader(_DictTrap())


def test_resolved_reader_rejects_dict_key_subclass():
    payload = resolved_config().to_payload()

    class KeyAlias(str):
        pass

    payload[KeyAlias("signal_name")] = payload.pop("signal_name")
    with pytest.raises(ArtifactIntegrityError, match="JSON object"):
        codec._resolved_from_payload(payload, field="run")


def test_public_inspection_rejects_foreign_study_payload(tmp_path, monkeypatch):
    plan = study_plan()
    store = StudyStore(tmp_path / "study")
    with store.mutation_lock():
        store.publish_json_once("plan.json", plan.to_payload())
    # Only replace the native read boundary; exercise real inspection and codec.
    payload = plan.to_payload()
    payload["ppo_seeds"] = _ListAlias([999])
    monkeypatch.setattr(StudyStore, "read_json", lambda self, relative: payload)
    with pytest.raises(ArtifactIntegrityError, match="ppo_seeds"):
        inspect_study(store.root)


def test_native_study_run_decision_roundtrips():
    for original, reader in (
        (study_plan().to_payload(), codec._study_plan_from_payload),
        (
            resolved_config().to_payload(),
            lambda p: codec._resolved_from_payload(p, field="run"),
        ),
        (_decision_payload(), codec._decision_from_payload),
    ):
        encoded = canonical_json_bytes(original)
        restored = reader(json.loads(encoded))
        assert canonical_json_bytes(restored.to_payload()) == encoded
        assert restored.digest == hashlib.sha256(encoded).hexdigest()


class _SchemaAlias(str):
    def __new__(cls, value, expected):
        result = super().__new__(cls, value)
        result.expected = expected
        return result

    def __eq__(self, other):
        return self.expected == other

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(self.expected)


class _AllTextHooksTrap(str):
    def __eq__(self, other):
        raise AssertionError("foreign equality hook")

    def __ne__(self, other):
        raise AssertionError("foreign inequality hook")

    def __hash__(self):
        raise AssertionError("foreign hash hook")

    def __bool__(self):
        raise AssertionError("foreign truthiness hook")


def _wire_digest(payload):
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _binding_payload(
    *,
    outer_schema="controlled_evidence_analysis_binding_v1",
    inner_schema="controlled_evidence_analysis_v1",
):
    analysis = {"schema_version": inner_schema, "seeds": [2, 5]}
    analysis["analysis_digest"] = _wire_digest(analysis)
    binding = {
        "schema_version": outer_schema,
        "evidence_fingerprint": "a" * 64,
        "analysis": analysis,
    }
    binding["analysis_digest"] = _wire_digest(binding)
    return binding


@pytest.mark.parametrize("where", ["outer", "inner"])
@pytest.mark.parametrize("kind", ["alias", "comparison", "class"])
def test_analysis_binding_rejects_schema_hooks(where, kind):
    registered = {
        "outer": "controlled_evidence_analysis_binding_v1",
        "inner": "controlled_evidence_analysis_v1",
    }[where]
    if kind == "alias":
        schema = _SchemaAlias("unregistered-schema", registered)
        binding = _binding_payload(**{f"{where}_schema": schema})
    else:
        binding = _binding_payload()
        owner = binding if where == "outer" else binding["analysis"]
        owner["schema_version"] = (
            _AllTextHooksTrap(registered) if kind == "comparison" else _ClassTrap()
        )
    with pytest.raises(ArtifactIntegrityError, match="schema"):
        codec._analysis_binding_from_payload(
            binding, expected_evidence_fingerprint="a" * 64
        )


def test_analysis_binding_preserves_native_digest():
    binding = _binding_payload()
    restored = codec._analysis_binding_from_payload(
        binding, expected_evidence_fingerprint="a" * 64
    )
    assert restored.analysis == binding["analysis"]
    assert restored.analysis_digest == binding["analysis_digest"]


@pytest.mark.parametrize(
    "field",
    [
        "study_digest",
        "experiment_digest",
        "verification_digest",
        "baseline_evidence_digest",
        "candidate_evidence_digest",
        "baseline_analysis_digest",
        "candidate_analysis_digest",
        "factor_effect_digest",
        "schema_version",
    ],
)
@pytest.mark.parametrize("kind", ["class", "truthiness", "comparison"])
def test_comparison_reader_preserves_owner_diagnostic_before_hooks(field, kind):
    from tests.evaluation.experiments.test_comparison_schema_identity import _comparison
    from trade_rl.evaluation.experiments.errors import ContractViolationError

    payload = _comparison().to_payload()
    native = payload[field]
    payload[field] = {
        "class": _ClassTrap,
        "truthiness": lambda: _TextTrap(native),
        "comparison": lambda: _AllTextHooksTrap(native),
    }[kind]()
    with pytest.raises(
        ArtifactIntegrityError, match="comparison.json violates"
    ) as caught:
        codec._comparison_from_payload(payload)
    assert type(caught.value.__cause__) is ContractViolationError
    assert str(caught.value.__cause__) == (
        "unsupported ExperimentComparison schema"
        if field == "schema_version"
        else f"{field} must be a lowercase SHA-256 digest"
    )


class _NestedMappingAlias(dict):
    def items(self):
        return {"score": 1}.items()


class _NestedMappingTrap(dict):
    def items(self):
        raise AssertionError("foreign nested mapping hook")


class _NestedIntTrap(int):
    def __float__(self):
        raise AssertionError("foreign nested integer conversion")


class _NestedFloatTrap(float):
    def __float__(self):
        raise AssertionError("foreign nested float conversion")


@pytest.mark.parametrize("reader", ["comparison", "analysis"])
@pytest.mark.parametrize(
    "kind",
    [
        "list-alias",
        "list-trap",
        "mapping-alias",
        "mapping-trap",
        "class",
        "tuple",
        "set",
        "bytes",
        "nonstring-key",
        "key",
        "text",
        "int",
        "float",
        "cycle",
    ],
)
def test_nested_evidence_reader_requires_native_json_before_hashing(reader, kind):
    from tests.evaluation.experiments.test_comparison_schema_identity import _comparison

    # Compute the declared digests exclusively from the native wire values.
    # The malformed object is introduced only after those digests are fixed.
    native = {
        "list-alias": [2, 5],
        "list-trap": [2, 5],
        "tuple": [2, 5],
        "text": "native",
        "int": 1,
        "float": 1.0,
    }.get(kind, {"score": 1})
    if reader == "comparison":
        payload = _comparison().to_payload()
        body = {"schema_version": "synthetic-test-only", "nested": {"value": native}}
        digest = _wire_digest(body)
        effect = {**body, "analysis_digest": digest}
        payload.update(factor_effect=effect, factor_effect_digest=digest)
        target = effect["nested"]
    else:
        payload = _binding_payload()
        analysis = payload["analysis"]
        analysis["nested"] = {"value": native}
        analysis["analysis_digest"] = _wire_digest(
            {k: v for k, v in analysis.items() if k != "analysis_digest"}
        )
        payload["analysis_digest"] = _wire_digest(
            {k: v for k, v in payload.items() if k != "analysis_digest"}
        )
        target = analysis["nested"]
    cycle = []
    cycle.append(cycle)
    target["value"] = {
        "list-alias": lambda: _ListAlias([999]),
        "list-trap": lambda: _ListTrap(native),
        "mapping-alias": lambda: _NestedMappingAlias({"score": 999}),
        "mapping-trap": lambda: _NestedMappingTrap(native),
        "class": _ClassTrap,
        "tuple": lambda: (2, 5),
        "set": lambda: {2, 5},
        "bytes": lambda: b"wire",
        "nonstring-key": lambda: {7: "wire"},
        "key": lambda: {_SchemaAlias("score", "score"): 1},
        "text": lambda: _AllTextHooksTrap("native"),
        "int": lambda: _NestedIntTrap(1),
        "float": lambda: _NestedFloatTrap(1.0),
        "cycle": lambda: cycle,
    }[kind]()
    from trade_rl.evaluation.experiments.errors import ContractViolationError

    field = "factor_effect" if reader == "comparison" else "analysis"
    diagnostic = (
        f"{field} contains a JSON cycle"
        if kind == "cycle"
        else f"{field} must contain native JSON "
        + (
            "strings"
            if kind in {"key", "nonstring-key", "text"}
            else "numbers"
            if kind in {"int", "float"}
            else "values"
        )
    )
    with pytest.raises(ArtifactIntegrityError) as caught:
        if reader == "comparison":
            codec._comparison_from_payload(payload)
        else:
            codec._analysis_binding_from_payload(
                payload, expected_evidence_fingerprint="a" * 64
            )
    assert type(caught.value.__cause__) is ContractViolationError
    assert str(caught.value.__cause__) == diagnostic
    assert str(caught.value) == (
        "comparison.json violates ExperimentComparison contract"
        if reader == "comparison"
        else diagnostic
    )


@pytest.mark.parametrize("reader", ["comparison", "analysis"])
def test_native_nested_evidence_reader_preserves_wire_identity(reader):
    from tests.evaluation.experiments.test_comparison_schema_identity import _comparison

    shared = [False, 0, 1.0, -0.0, "", "日本語", None]
    nested = {"first": shared, "second": shared, "object": {"score": 1}}
    if reader == "comparison":
        body = {"schema_version": "synthetic-test-only", "nested": nested}
        digest = _wire_digest(body)
        payload = _comparison().to_payload()
        payload.update(
            factor_effect={**body, "analysis_digest": digest},
            factor_effect_digest=digest,
        )
        restored = codec._comparison_from_payload(payload)
        assert _wire_digest(restored.to_payload()) == _wire_digest(payload)
        assert restored.factor_effect_digest == digest
    else:
        payload = _binding_payload()
        analysis = payload["analysis"]
        analysis["nested"] = nested
        analysis["analysis_digest"] = _wire_digest(
            {k: v for k, v in analysis.items() if k != "analysis_digest"}
        )
        payload["analysis_digest"] = _wire_digest(
            {k: v for k, v in payload.items() if k != "analysis_digest"}
        )
        restored = codec._analysis_binding_from_payload(
            payload, expected_evidence_fingerprint="a" * 64
        )
        assert _wire_digest(restored.analysis) == _wire_digest(analysis)
        assert restored.analysis_digest == payload["analysis_digest"]


@pytest.mark.parametrize("reader", ["comparison", "analysis"])
@pytest.mark.parametrize("kind", ["array", "object"])
def test_decoded_deep_evidence_has_integrity_error(reader, kind):
    from tests.evaluation.experiments.test_comparison_schema_identity import _comparison

    # Exercise the real decoder followed by the real recursive canonicalizer.
    # A scoped limit models platforms where conversion exhausts recursion
    # before the decoder. The input is small and the process limit is restored.
    depth = 600
    nested = "[" * depth + "0" + "]" * depth
    if kind == "object":
        nested = '{"x":' * depth + "0" + "}" * depth
    if reader == "comparison":
        payload = _comparison().to_payload()
        payload["factor_effect"]["deep"] = None
    else:
        payload = _binding_payload()
        payload["analysis"]["deep"] = None
    wire = json.dumps(payload).replace('"deep": null', '"deep": ' + nested)
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(1000)
        decoded = strict_json_loads(wire)
        assert type(decoded) is dict
        sys.setrecursionlimit(400)
        with pytest.raises(ArtifactIntegrityError) as caught:
            if reader == "comparison":
                codec._comparison_from_payload(decoded)
            else:
                codec._analysis_binding_from_payload(
                    decoded, expected_evidence_fingerprint="a" * 64
                )
    finally:
        sys.setrecursionlimit(old_limit)
    assert type(caught.value.__cause__) is RecursionError
    expected = (
        "comparison.json violates ExperimentComparison contract"
        if reader == "comparison"
        else "analysis binding exceeds canonical JSON recursion limit"
    )
    assert str(caught.value) == expected
    # Normal schema/identity validation still works after the failed read.
    if reader == "comparison":
        valid = _comparison()
        assert codec._comparison_from_payload(valid.to_payload()).digest == valid.digest
    else:
        valid_binding = _binding_payload()
        assert (
            codec._analysis_binding_from_payload(
                valid_binding, expected_evidence_fingerprint="a" * 64
            ).analysis_digest
            == valid_binding["analysis_digest"]
        )


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "\ud800",
        "\ud83d\ude00",
        {"\udfff": "value"},
    ],
)
def test_analysis_binding_rejects_unserializable_native_json(bad):
    payload = _binding_payload()
    payload["analysis"]["nested"] = {"values": [bad]}
    original_digests = (
        payload["analysis_digest"],
        payload["analysis"]["analysis_digest"],
    )
    with pytest.raises(
        ArtifactIntegrityError, match="analysis binding contains invalid canonical JSON"
    ) as caught:
        codec._analysis_binding_from_payload(
            payload, expected_evidence_fingerprint="a" * 64
        )
    expected = ValueError if type(bad) is float else UnicodeEncodeError
    assert type(caught.value.__cause__) is expected
    assert str(caught.value) == "analysis binding contains invalid canonical JSON"
    # A failed read must not rewrite the caller's binding or digest.
    assert payload["analysis"]["nested"]["values"][0] is bad
    assert (
        payload["analysis_digest"],
        payload["analysis"]["analysis_digest"],
    ) == original_digests


def test_analysis_binding_classifies_outer_digest_encoding_after_valid_inner():
    payload = _binding_payload()
    # The inner analysis has a valid independent wire digest. The matching
    # synthetic fingerprint fails only when the outer binding is encoded.
    body = {k: v for k, v in payload["analysis"].items() if k != "analysis_digest"}
    assert _wire_digest(body) == payload["analysis"]["analysis_digest"]
    fingerprint = "synthetic\ud800"
    payload["evidence_fingerprint"] = fingerprint
    original_wire = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    with pytest.raises(ArtifactIntegrityError) as caught:
        codec._analysis_binding_from_payload(
            payload, expected_evidence_fingerprint=fingerprint
        )
    assert type(caught.value.__cause__) is UnicodeEncodeError
    assert str(caught.value) == "analysis binding contains invalid canonical JSON"
    assert json.dumps(payload, ensure_ascii=True, sort_keys=True) == original_wire
