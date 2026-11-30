"""Native schema identity at the research context boundary (synthetic only)."""

from __future__ import annotations

import hashlib
import json

import pytest

from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.evaluation.experiments.errors import ContractViolationError

_SCHEMA = "study_research_context_v1"


class _SchemaAlias(str):
    def __ne__(self, other: object) -> bool:
        return False


@pytest.mark.parametrize(
    "schema", [_SchemaAlias("unknown_schema"), _SchemaAlias(_SCHEMA)]
)
@pytest.mark.parametrize("reader", [False, True])
def test_context_rejects_non_native_schema(schema: str, reader: bool) -> None:
    with pytest.raises(
        ContractViolationError, match="unsupported research context schema_version"
    ):
        if reader:
            StudyResearchContext.from_payload(
                {
                    "schema_version": schema,
                    "parent_context_digests": [],
                    "consumed_evidence": [],
                }
            )
        else:
            StudyResearchContext((), (), schema_version=schema)


def test_context_native_schema_bytes_and_identity() -> None:
    payload = {
        "schema_version": _SCHEMA,
        "parent_context_digests": ["a" * 64],
        "consumed_evidence": [],
    }
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    context = StudyResearchContext(("a" * 64,), ())
    assert type(context.schema_version) is str
    assert context.to_payload() == payload
    assert context.digest == hashlib.sha256(expected).hexdigest()
    assert StudyResearchContext.from_payload(json.loads(expected)) == context
    with pytest.raises(
        ContractViolationError, match="unsupported research context schema_version"
    ):
        StudyResearchContext((), (), schema_version="unknown_schema")


class _HashAlias(str):
    def __hash__(self) -> int:
        return 1


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize(
    "parents",
    [(_SchemaAlias("a" * 64),), ("a" * 64, _HashAlias("a" * 64))],
)
def test_context_rejects_non_native_parent_digest(
    parents: tuple[str, ...], reader: bool
) -> None:
    with pytest.raises(ContractViolationError, match="parent_context_digests"):
        if reader:
            StudyResearchContext.from_payload(
                {
                    "schema_version": _SCHEMA,
                    "parent_context_digests": list(parents),
                    "consumed_evidence": [],
                }
            )
        else:
            StudyResearchContext(parents, ())


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("alias", [_SchemaAlias("a" * 64), _HashAlias("a" * 64)])
def test_consumed_evidence_rejects_non_native_digest(alias: str, reader: bool) -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    start = "2020-01-01T00:00:00.000000000"
    stop = "2020-01-02T00:00:00.000000000"
    with pytest.raises(ContractViolationError, match="evidence_digest"):
        if reader:
            ConsumedEvidence.from_payload(
                {
                    "evidence_kind": "EVIDENCE_SET",
                    "evidence_digest": alias,
                    "development_start": start,
                    "development_stop_exclusive": stop,
                    "uses": ["MODEL_SELECTION"],
                }
            )
        else:
            ConsumedEvidence(
                EvidenceKind.EVIDENCE_SET,
                alias,
                start,
                stop,
                (EvidenceUse.MODEL_SELECTION,),
            )


def test_context_native_nonempty_lineage_oracle() -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    start = "2020-01-01T00:00:00.000000000"
    stop = "2020-01-02T00:00:00.000000000"
    evidence = ConsumedEvidence(
        EvidenceKind.EVIDENCE_SET,
        "c" * 64,
        start,
        stop,
        (EvidenceUse.MODEL_SELECTION,),
    )
    context = StudyResearchContext(("b" * 64, "a" * 64), (evidence,))
    payload = {
        "schema_version": _SCHEMA,
        "parent_context_digests": ["a" * 64, "b" * 64],
        "consumed_evidence": [
            {
                "evidence_kind": "EVIDENCE_SET",
                "evidence_digest": "c" * 64,
                "development_start": start,
                "development_stop_exclusive": stop,
                "uses": ["MODEL_SELECTION"],
            }
        ],
    }
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert context.to_payload() == payload
    assert context.digest == hashlib.sha256(expected.encode()).hexdigest()
    restored = StudyResearchContext.from_payload(json.loads(expected))
    assert restored == context
    assert type(restored.schema_version) is str
    assert all(type(item) is str for item in restored.parent_context_digests)
    assert type(restored.consumed_evidence[0].evidence_digest) is str
    with pytest.raises(ContractViolationError, match="unique values"):
        StudyResearchContext(("a" * 64, "a" * 64), ())


def test_context_rejects_unvalidated_consumed_tuple_member() -> None:
    from trade_rl.evaluation.experiments.contracts.research import ConsumedEvidence

    class ForeignEvidence:
        evidence_digest = "d" * 64

    class ChangingTuple(tuple):
        def __iter__(self):
            if not getattr(self, "iterated", False):
                self.iterated = True
                return iter(())
            return iter((ForeignEvidence(),))

    from typing import cast

    supplied = cast(tuple[ConsumedEvidence, ...], ChangingTuple((ForeignEvidence(),)))
    with pytest.raises(ContractViolationError, match="consumed_evidence"):
        StudyResearchContext((), supplied)


def test_context_rejects_direct_parent_list() -> None:
    from typing import cast

    parents = cast(tuple[str, ...], ["a" * 64, _HashAlias("a" * 64)])
    with pytest.raises(
        ContractViolationError, match="parent_context_digests must be a tuple"
    ):
        StudyResearchContext(parents, ())


def test_context_rejects_consumed_evidence_subclass() -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    class ForeignEvidence(ConsumedEvidence):
        def to_payload(self) -> dict[str, object]:
            return {}

    evidence = ForeignEvidence(
        EvidenceKind.EVIDENCE_SET,
        "d" * 64,
        "2020-01-01T00:00:00.000000000",
        "2020-01-02T00:00:00.000000000",
        (EvidenceUse.MODEL_SELECTION,),
    )
    with pytest.raises(ContractViolationError, match="consumed_evidence"):
        StudyResearchContext((), (evidence,))


def test_context_multi_evidence_order_duplicate_and_nested_reader() -> None:
    from trade_rl.evaluation.experiments.contracts.research import ConsumedEvidence

    first = {
        "evidence_kind": "EVIDENCE_SET",
        "evidence_digest": "a" * 64,
        "development_start": "2020-01-01T00:00:00.000000000",
        "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
        "uses": ["MODEL_SELECTION"],
    }
    second = {**first, "evidence_digest": "b" * 64}
    a, b = (ConsumedEvidence.from_payload(item) for item in (first, second))
    context = StudyResearchContext((), (b, a))
    payload = {
        "schema_version": _SCHEMA,
        "parent_context_digests": [],
        "consumed_evidence": [first, second],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert context.to_payload() == payload
    assert context.digest == hashlib.sha256(encoded.encode()).hexdigest()
    assert StudyResearchContext.from_payload(json.loads(encoded)) == context
    with pytest.raises(ContractViolationError, match="unique evidence digests"):
        StudyResearchContext((), (a, a))
    with pytest.raises(ContractViolationError, match="unique evidence digests"):
        StudyResearchContext.from_payload(
            {**payload, "consumed_evidence": [first, first]}
        )
    with pytest.raises(ContractViolationError, match="evidence_digest"):
        StudyResearchContext.from_payload(
            {
                **payload,
                "consumed_evidence": [
                    {**first, "evidence_digest": _HashAlias("a" * 64)},
                    second,
                ],
            }
        )


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("field", ["development_start", "development_stop_exclusive"])
@pytest.mark.parametrize("noncanonical", [False, True])
def test_consumed_evidence_rejects_non_native_timestamp(
    field: str, reader: bool, noncanonical: bool
) -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    start = "2020-01-01T00:00:00.000000000"
    stop = "2020-01-02T00:00:00.000000000"
    if field == "development_start":
        start = _SchemaAlias(start[:19] if noncanonical else start)
    else:
        stop = _SchemaAlias(stop[:19] if noncanonical else stop)
    with pytest.raises(ContractViolationError, match=field):
        if reader:
            ConsumedEvidence.from_payload(
                {
                    "evidence_kind": "EVIDENCE_SET",
                    "evidence_digest": "a" * 64,
                    "development_start": start,
                    "development_stop_exclusive": stop,
                    "uses": ["MODEL_SELECTION"],
                }
            )
        else:
            ConsumedEvidence(
                EvidenceKind.EVIDENCE_SET,
                "a" * 64,
                start,
                stop,
                (EvidenceUse.MODEL_SELECTION,),
            )


def test_context_rejects_parent_tuple_with_hidden_members() -> None:
    class EmptyTuple(tuple):
        def __iter__(self):
            return iter(())

    parents = EmptyTuple(("b" * 64,))
    assert tuple.__len__(parents) == 1
    with pytest.raises(ContractViolationError, match="parent_context_digests"):
        StudyResearchContext(parents, ())


def test_consumed_evidence_rejects_changing_uses_tuple() -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    class ChangingTuple(tuple):
        def __iter__(self):
            self.calls = getattr(self, "calls", 0) + 1
            return tuple.__iter__(self) if self.calls <= 2 else iter(())

    uses = ChangingTuple((EvidenceUse.MODEL_SELECTION,))
    with pytest.raises(ContractViolationError, match="uses"):
        ConsumedEvidence(
            EvidenceKind.EVIDENCE_SET,
            "a" * 64,
            "2020-01-01T00:00:00.000000000",
            "2020-01-02T00:00:00.000000000",
            uses,
        )


def test_context_native_multi_use_order_and_digest() -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    evidence = ConsumedEvidence(
        EvidenceKind.EVIDENCE_SET,
        "a" * 64,
        "2020-01-01T00:00:00.000000000",
        "2020-01-02T00:00:00.000000000",
        (EvidenceUse.MODEL_SELECTION, EvidenceUse.EVALUATION_DESIGN),
    )
    context = StudyResearchContext(("c" * 64, "b" * 64), (evidence,))
    expected = {
        "schema_version": _SCHEMA,
        "parent_context_digests": ["b" * 64, "c" * 64],
        "consumed_evidence": [
            {
                "evidence_kind": "EVIDENCE_SET",
                "evidence_digest": "a" * 64,
                "development_start": "2020-01-01T00:00:00.000000000",
                "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
                "uses": ["EVALUATION_DESIGN", "MODEL_SELECTION"],
            }
        ],
    }
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":"))
    assert context.to_payload() == expected
    assert context.digest == hashlib.sha256(encoded.encode()).hexdigest()
    assert StudyResearchContext.from_payload(json.loads(encoded)) == context


@pytest.mark.parametrize("field", ["evidence_kind", "uses"])
def test_consumed_evidence_rejects_enum_identity_proxy(field: str) -> None:
    from typing import cast

    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    class KindProxy:
        @property
        def __class__(self) -> type[EvidenceKind]:
            return EvidenceKind

        value = "NOT_A_KIND"

    class UseProxy:
        @property
        def __class__(self) -> type[EvidenceUse]:
            return EvidenceUse

        value = "NOT_A_USE"

    kind = (
        cast(EvidenceKind, KindProxy())
        if field == "evidence_kind"
        else EvidenceKind.EVIDENCE_SET
    )
    uses = (
        (cast(EvidenceUse, UseProxy()),)
        if field == "uses"
        else (EvidenceUse.MODEL_SELECTION,)
    )
    with pytest.raises(ContractViolationError, match=field + ".*unsupported"):
        ConsumedEvidence(
            kind,
            "a" * 64,
            "2020-01-01T00:00:00.000000000",
            "2020-01-02T00:00:00.000000000",
            uses,
        )


@pytest.mark.parametrize("field", ["evidence_kind", "uses"])
@pytest.mark.parametrize("nested", [False, True])
def test_reader_rejects_enum_wire_alias(field: str, nested: bool) -> None:
    from trade_rl.evaluation.experiments.contracts.research import ConsumedEvidence

    class EnumAlias(str):
        def __hash__(self) -> int:
            return hash(
                "EVIDENCE_SET" if field == "evidence_kind" else "MODEL_SELECTION"
            )

        def __eq__(self, other: object) -> bool:
            return other == (
                "EVIDENCE_SET" if field == "evidence_kind" else "MODEL_SELECTION"
            )

    evidence = {
        "evidence_kind": "EVIDENCE_SET",
        "evidence_digest": "a" * 64,
        "development_start": "2020-01-01T00:00:00.000000000",
        "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
        "uses": ["MODEL_SELECTION"],
    }
    assert ConsumedEvidence.from_payload(evidence).to_payload() == evidence
    payload = dict(evidence)
    payload[field] = (
        EnumAlias("NOT_A_KIND")
        if field == "evidence_kind"
        else [EnumAlias("NOT_A_USE")]
    )
    with pytest.raises(ContractViolationError, match=field):
        ConsumedEvidence.from_payload(json.loads(json.dumps(payload)))
    with pytest.raises(ContractViolationError, match=field):
        if nested:
            StudyResearchContext.from_payload(
                {
                    "schema_version": _SCHEMA,
                    "parent_context_digests": [],
                    "consumed_evidence": [payload],
                }
            )
        else:
            ConsumedEvidence.from_payload(payload)


def test_reader_rejects_uses_list_alias_before_iteration() -> None:
    from trade_rl.evaluation.experiments.contracts.research import ConsumedEvidence

    class UsesAlias(list):
        def __iter__(self):
            return iter(["MODEL_SELECTION"])

    payload = {
        "evidence_kind": "EVIDENCE_SET",
        "evidence_digest": "a" * 64,
        "development_start": "2020-01-01T00:00:00.000000000",
        "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
        "uses": UsesAlias(["NOT_A_USE"]),
    }
    assert list.__getitem__(payload["uses"], 0) == "NOT_A_USE"
    with pytest.raises(ContractViolationError, match="uses"):
        ConsumedEvidence.from_payload(payload)


@pytest.mark.parametrize("field", ["parent_context_digests", "consumed_evidence"])
def test_context_reader_rejects_list_alias_before_iteration(field: str) -> None:
    class HiddenList(list):
        def __iter__(self):
            return iter([])

    payload = StudyResearchContext((), ()).to_payload()
    payload[field] = HiddenList(["invalid"])
    assert list.__getitem__(payload[field], 0) == "invalid"
    with pytest.raises(
        ContractViolationError,
        match=field if field == "parent_context_digests" else "consumed evidence",
    ):
        StudyResearchContext.from_payload(
            json.loads(
                json.dumps(
                    {**payload, field: list.__getitem__(payload[field], slice(None))}
                )
            )
        )
    with pytest.raises(ContractViolationError, match=field):
        StudyResearchContext.from_payload(payload)


@pytest.mark.parametrize("reader", ["context", "evidence"])
def test_reader_rejects_dict_alias_before_lookup(reader: str) -> None:
    from trade_rl.evaluation.experiments.contracts.research import ConsumedEvidence

    class HiddenDict(dict):
        def __getitem__(self, key):
            if key == field:
                return valid
            return super().__getitem__(key)

    if reader == "context":
        decode = StudyResearchContext.from_payload
        payload = StudyResearchContext((), ()).to_payload()
        field = "schema_version"
        valid = _SCHEMA
    else:
        decode = ConsumedEvidence.from_payload
        payload = {
            "evidence_kind": "EVIDENCE_SET",
            "evidence_digest": "a" * 64,
            "development_start": "2020-01-01T00:00:00.000000000",
            "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
            "uses": ["MODEL_SELECTION"],
        }
        field = "evidence_kind"
        valid = "EVIDENCE_SET"
    assert decode(payload).to_payload() == payload
    alias = HiddenDict({**payload, field: "unsupported"})
    assert dict.__getitem__(alias, field) == "unsupported"
    with pytest.raises(ContractViolationError, match="JSON object"):
        decode(alias)


@pytest.mark.parametrize("reader", ["context", "evidence"])
def test_reader_rejects_non_native_key(reader: str) -> None:
    from trade_rl.evaluation.experiments.contracts.research import ConsumedEvidence

    class KeyAlias(str):
        pass

    if reader == "context":
        decode = StudyResearchContext.from_payload
        payload = StudyResearchContext((), ()).to_payload()
        field = "schema_version"
    else:
        decode = ConsumedEvidence.from_payload
        payload = {
            "evidence_kind": "EVIDENCE_SET",
            "evidence_digest": "a" * 64,
            "development_start": "2020-01-01T00:00:00.000000000",
            "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
            "uses": ["MODEL_SELECTION"],
        }
        field = "evidence_kind"
    assert decode(payload).to_payload() == payload
    alias = {
        KeyAlias(key) if key == field else key: item for key, item in payload.items()
    }
    with pytest.raises(ContractViolationError, match="JSON object"):
        decode(alias)
