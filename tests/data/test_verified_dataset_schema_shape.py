"""Synthetic Dataset manifests; never read economic artifacts."""

import json
from pathlib import Path

import pytest

from tests.data.test_market_dataset_artifact import _dataset
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import (
    load_market_dataset_artifact,
    load_published_market_dataset_artifact,
    write_market_dataset_files,
)
from trade_rl.data.artifacts.verified_bytes import load_dataset_from_verified_bytes


@pytest.mark.parametrize(
    "schema",
    [
        [],
        {},
        ["market_dataset_artifact_v3"],
        {"version": 3},
        None,
        3,
        True,
        3.5,
        "unknown",
    ],
)
def test_verified_manifest_rejects_invalid_schema(
    tmp_path: Path, schema: object
) -> None:
    dataset = _dataset()
    artifact = write_market_dataset_files(tmp_path, dataset)
    original = artifact.manifest_path.read_bytes()
    arrays = artifact.arrays_path.read_bytes()
    manifest = json.loads(original)
    manifest["schema_version"] = schema
    manifest.pop("artifact_digest")
    manifest["artifact_digest"] = content_digest(manifest)
    changed = canonical_json_bytes(manifest)
    # Valid self-digest isolates the schema boundary; invalid array bytes
    # must not be examined before rejecting the manifest.
    with pytest.raises(ValueError, match="unsupported dataset artifact schema"):
        load_dataset_from_verified_bytes(changed, b"not an array archive")
    assert artifact.manifest_path.read_bytes() == original
    assert artifact.arrays_path.read_bytes() == arrays
    restored, digest = load_dataset_from_verified_bytes(original, arrays)
    assert restored.dataset_id == dataset.dataset_id
    assert digest == artifact.artifact_digest


@pytest.mark.parametrize("reader", ["file", "published"])
@pytest.mark.parametrize(
    "schema",
    [
        [],
        {},
        ["market_dataset_artifact_v3"],
        {"version": 3},
        None,
        3,
        True,
        3.5,
        "unknown",
    ],
)
def test_file_manifest_rejects_invalid_schema(
    tmp_path: Path, schema: object, reader: str
) -> None:
    dataset = _dataset()
    artifact = write_market_dataset_files(tmp_path, dataset)
    original = artifact.manifest_path.read_bytes()
    arrays = artifact.arrays_path.read_bytes()
    manifest = json.loads(original)
    manifest["schema_version"] = schema
    manifest.pop("artifact_digest")
    manifest["artifact_digest"] = content_digest(manifest)
    changed = canonical_json_bytes(manifest)
    artifact.manifest_path.write_bytes(changed)
    load = (
        load_market_dataset_artifact
        if reader == "file"
        else load_published_market_dataset_artifact
    )
    with pytest.raises(ValueError, match="unsupported dataset artifact schema"):
        load(tmp_path)
    assert artifact.manifest_path.read_bytes() == changed
    assert artifact.arrays_path.read_bytes() == arrays
    artifact.manifest_path.write_bytes(original)
    if reader == "file":
        restored = load_market_dataset_artifact(tmp_path)
    else:
        restored_artifact, restored = load_published_market_dataset_artifact(tmp_path)
        assert restored_artifact.artifact_digest == artifact.artifact_digest
    assert restored.dataset_id == dataset.dataset_id


@pytest.mark.parametrize("reader", ["file", "published", "bytes"])
def test_invalid_schema_does_not_bypass_manifest_digest(
    tmp_path: Path, reader: str
) -> None:
    artifact = write_market_dataset_files(tmp_path, _dataset())
    manifest = json.loads(artifact.manifest_path.read_bytes())
    manifest["schema_version"] = []
    # Deliberately preserve the original digest: it must fail before the
    # schema lookup, even though the replacement field is unhashable.
    changed = canonical_json_bytes(manifest)
    artifact.manifest_path.write_bytes(changed)
    with pytest.raises(ValueError, match="dataset manifest digest mismatch"):
        if reader == "file":
            load_market_dataset_artifact(tmp_path)
        elif reader == "published":
            load_published_market_dataset_artifact(tmp_path)
        else:
            load_dataset_from_verified_bytes(changed, b"not an array archive")
