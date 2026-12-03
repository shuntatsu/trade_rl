"""Synthetic verified-byte manifests; never read economic artifacts."""

import json
from pathlib import Path

import pytest

from tests.data.test_market_dataset_artifact import _dataset
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import write_market_dataset_files
from trade_rl.data.artifacts.verified_bytes import load_dataset_from_verified_bytes


@pytest.mark.parametrize("schema", [[], {}, ["dataset_artifact_v3"], {"version": 3}])
def test_verified_manifest_rejects_unhashable_schema(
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
