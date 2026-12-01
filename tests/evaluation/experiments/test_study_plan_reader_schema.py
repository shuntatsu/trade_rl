"""Study plan reader rejects non-JSON schema values before dispatch."""

import hashlib
import json

import pytest

from tests.evaluation.experiments.test_contracts import study_plan
from trade_rl.evaluation.experiments.codec import _study_plan_from_payload
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError


class _Alias(str):
    def __eq__(self, other: object) -> bool:
        return "controlled_study_plan_v1" == other

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash("controlled_study_plan_v1")


class _DispatchTrap(str):
    def __eq__(self, other: object) -> bool:
        raise AssertionError("compared before native schema validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("compared before native schema validation")

    def __hash__(self) -> int:
        raise AssertionError("hashed before native schema validation")


@pytest.mark.parametrize(
    "schema", [_Alias("unknown"), _Alias("controlled_study_plan_v1")]
)
def test_reader_rejects_non_native_schema(schema: str) -> None:
    payload = study_plan().to_payload()
    payload["schema_version"] = schema
    with pytest.raises(ArtifactIntegrityError, match="schema_version"):
        _study_plan_from_payload(payload)


@pytest.mark.parametrize("version", range(1, 7))
def test_reader_rejects_before_dispatch(version: int) -> None:
    payload = study_plan().to_payload()
    payload["schema_version"] = _DispatchTrap(f"controlled_study_plan_v{version}")
    with pytest.raises(ArtifactIntegrityError, match="schema_version"):
        _study_plan_from_payload(payload)


def test_native_study_plan_roundtrip() -> None:
    plan = study_plan()
    payload = plan.to_payload()
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    restored = _study_plan_from_payload(json.loads(raw))
    assert restored.to_payload() == payload
    assert restored.digest == plan.digest == hashlib.sha256(raw).hexdigest()
