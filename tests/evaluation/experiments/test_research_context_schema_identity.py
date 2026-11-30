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
