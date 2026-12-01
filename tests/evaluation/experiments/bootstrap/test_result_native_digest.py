"""Synthetic identity-only tests for canonical bootstrap result metadata."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from trade_rl.evaluation.experiments.bootstrap.workflow import (
    CanonicalM2BootstrapResult,
    _inspect_manifest,
)


class _DigestAlias(str):
    """A valid-looking digest with non-native comparison semantics."""

    def __eq__(self, other: object) -> bool:
        raise AssertionError("identity comparison executed on non-native digest")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("identity comparison executed on non-native digest")

    def __hash__(self) -> int:
        raise AssertionError("identity hash executed on non-native digest")


@pytest.fixture
def result(tmp_path: Path) -> CanonicalM2BootstrapResult:
    return CanonicalM2BootstrapResult(
        root=tmp_path,
        config_digest="1" * 64,
        bootstrap_digest="2" * 64,
        dataset_id="3" * 64,
        dataset_artifact_digest="4" * 64,
        study_digest="5" * 64,
    )


_FIELDS = (
    "config_digest",
    "bootstrap_digest",
    "dataset_id",
    "dataset_artifact_digest",
    "study_digest",
)


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize(
    "alias_type", [type("DigestSubclass", (str,), {}), _DigestAlias]
)
def test_result_rejects_non_native_digest(
    result: CanonicalM2BootstrapResult, field: str, alias_type: type[str]
) -> None:
    alias = alias_type(getattr(result, field))
    with pytest.raises(ValueError, match=rf"{field} must be a .*SHA-256 digest"):
        replace(result, **{field: alias})


def test_native_digest_identity_preserved(result: CanonicalM2BootstrapResult) -> None:
    for field, digit in zip(_FIELDS, "12345", strict=True):
        value = getattr(result, field)
        assert type(value) is str
        assert value == digit * 64


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize(
    "invalid", [None, b"a" * 64, 123, True, "", "a" * 63, "A" * 64, "g" * 64]
)
def test_result_rejects_invalid_digest_values(
    result: CanonicalM2BootstrapResult, field: str, invalid: object
) -> None:
    with pytest.raises(ValueError, match=rf"{field} must be a .*SHA-256 digest"):
        replace(result, **{field: invalid})


def _digest(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _manifest_body(version: int) -> dict[str, object]:
    roster = [
        {"url": "https://example.invalid/test", "sha256": "a" * 64, "size_bytes": 1}
    ]
    body: dict[str, object] = {
        "schema_version": f"canonical_m2_bootstrap_manifest_v{version}",
        "bootstrap_config_digest": "1" * 64,
        "vision_plan_digest": "2" * 64,
        "raw_source_roster": roster,
        "raw_source_roster_digest": _digest(roster),
        "metadata_evidence": {},
        "dataset_id": "3" * 64,
        "dataset_artifact_schema": "market_dataset_artifact_v1",
        "dataset_artifact_digest": "4" * 64,
        "study_digest": "5" * 64,
        "implementation_digest": "6" * 64,
        "runtime_environment_digest": "7" * 64,
    }
    if version == 2:
        body["vision_resolution_digest"] = "8" * 64
    return body


_MANIFEST_DIGEST_FIELDS = (
    "bootstrap_digest",
    "bootstrap_config_digest",
    "vision_plan_digest",
    "raw_source_roster_digest",
    "dataset_id",
    "dataset_artifact_digest",
    "study_digest",
    "implementation_digest",
    "runtime_environment_digest",
)


@pytest.mark.parametrize(
    ("version", "field"),
    [(version, field) for version in (1, 2) for field in _MANIFEST_DIGEST_FIELDS]
    + [(2, "vision_resolution_digest")],
)
@pytest.mark.parametrize("invalid", [None, "A" * 64])
def test_manifest_reader_rejects_invalid_digest_values(
    tmp_path: Path, version: int, field: str, invalid: object
) -> None:
    body = _manifest_body(version)
    if field != "bootstrap_digest":
        body[field] = invalid
    payload = {**body, "bootstrap_digest": _digest(body)}
    if field == "bootstrap_digest":
        payload[field] = invalid
    (tmp_path / "bootstrap-manifest.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=rf"{field} must be a .*SHA-256 digest"):
        _inspect_manifest(tmp_path)


@pytest.mark.parametrize("version", [1, 2])
def test_manifest_reader_preserves_native_digest_identity(
    tmp_path: Path, version: int
) -> None:
    body = _manifest_body(version)
    payload = {**body, "bootstrap_digest": _digest(body)}
    (tmp_path / "bootstrap-manifest.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    actual = _inspect_manifest(tmp_path)
    assert actual == payload
    for field in (
        *_MANIFEST_DIGEST_FIELDS,
        "schema_version",
        "dataset_artifact_schema",
    ):
        assert type(actual[field]) is str
    if version == 2:
        assert type(actual["vision_resolution_digest"]) is str
    assert type(actual["raw_source_roster"]) is list
    for row in actual["raw_source_roster"]:
        assert type(row) is dict
        assert type(row["sha256"]) is str
