"""Immutable comparison contract for one controlled Experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from trade_rl.artifacts.canonical import (
    JsonValue,
    NonNativeMappingKeyError,
    freeze_json_value,
    to_json_value,
)
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts._common import contract_sha256
from trade_rl.evaluation.experiments.errors import ContractViolationError

_COMPARISON_SCHEMA = "controlled_experiment_comparison_v1"


def _require_native_scalars(value: JsonValue) -> None:
    """Reject scalar aliases surviving canonical conversion, including nested keys."""
    if isinstance(value, str):
        if type(value) is not str:
            raise ContractViolationError(
                "factor_effect must contain native JSON strings"
            )
    elif isinstance(value, (int, float)):
        if (
            type(value) is not bool
            and type(value) is not int
            and type(value) is not float
        ):
            raise ContractViolationError(
                "factor_effect must contain native JSON numbers"
            )
    elif isinstance(value, dict):
        for key, child in value.items():
            _require_native_scalars(key)
            _require_native_scalars(child)
    elif isinstance(value, list):
        for child in value:
            _require_native_scalars(child)


@dataclass(frozen=True, slots=True)
class ExperimentComparison:
    """Digest-bound baseline-vs-candidate factor-effect evidence."""

    study_digest: str
    experiment_digest: str
    baseline_evidence_digest: str
    candidate_evidence_digest: str
    verification_digest: str
    baseline_analysis_digest: str
    candidate_analysis_digest: str
    factor_effect_digest: str
    factor_effect: object
    schema_version: str = _COMPARISON_SCHEMA

    def __post_init__(self) -> None:
        for value, field in (
            (self.study_digest, "study_digest"),
            (self.experiment_digest, "experiment_digest"),
            (self.baseline_evidence_digest, "baseline_evidence_digest"),
            (self.candidate_evidence_digest, "candidate_evidence_digest"),
            (self.verification_digest, "verification_digest"),
            (self.baseline_analysis_digest, "baseline_analysis_digest"),
            (self.candidate_analysis_digest, "candidate_analysis_digest"),
            (self.factor_effect_digest, "factor_effect_digest"),
        ):
            if type(value) is not str:
                raise ContractViolationError(
                    f"{field} must be a lowercase SHA-256 digest"
                )
            contract_sha256(value, field=field)
        schema_version = self.schema_version
        if type(schema_version) is not str or schema_version != _COMPARISON_SCHEMA:
            raise ContractViolationError("unsupported ExperimentComparison schema")
        try:
            payload = to_json_value(self.factor_effect, require_native_keys=True)
        except NonNativeMappingKeyError as error:
            if error.root:
                raise ContractViolationError(
                    "factor_effect digest reference mismatch"
                ) from error
            raise ContractViolationError(
                "factor_effect must contain native JSON strings"
            ) from error
        except ValueError as error:
            raise ContractViolationError(
                "factor_effect contains invalid canonical JSON"
            ) from error
        if not isinstance(payload, dict):
            raise ContractViolationError("factor_effect must be a JSON object")
        if any(type(key) is not str for key in payload):
            raise ContractViolationError("factor_effect digest reference mismatch")
        analysis_digest = payload.get("analysis_digest")
        if (
            type(analysis_digest) is not str
            or analysis_digest != self.factor_effect_digest
        ):
            raise ContractViolationError("factor_effect digest reference mismatch")
        _require_native_scalars(payload)
        body = dict(payload)
        body.pop("analysis_digest", None)
        try:
            actual_digest = content_digest(body)
        except UnicodeEncodeError as error:
            raise ContractViolationError("factor_effect must be valid UTF-8") from error
        except ValueError as error:
            raise ContractViolationError(
                "factor_effect contains invalid canonical JSON"
            ) from error
        if actual_digest != self.factor_effect_digest:
            raise ContractViolationError("factor_effect content digest mismatch")
        object.__setattr__(self, "factor_effect", freeze_json_value(payload))
        object.__setattr__(self, "schema_version", schema_version)

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "study_digest": self.study_digest,
            "experiment_digest": self.experiment_digest,
            "baseline_evidence_digest": self.baseline_evidence_digest,
            "candidate_evidence_digest": self.candidate_evidence_digest,
            "verification_digest": self.verification_digest,
            "baseline_analysis_digest": self.baseline_analysis_digest,
            "candidate_analysis_digest": self.candidate_analysis_digest,
            "factor_effect_digest": self.factor_effect_digest,
            "factor_effect": cast(dict[str, object], to_json_value(self.factor_effect)),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.to_payload())


__all__ = ["ExperimentComparison"]
