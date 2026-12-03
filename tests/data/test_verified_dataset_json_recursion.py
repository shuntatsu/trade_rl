"""Synthetic malformed manifest bytes only; no Dataset acquisition or research."""

import json
import traceback
from pathlib import Path

import pytest

from tests.data.test_market_dataset_artifact import _dataset
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import write_market_dataset_files
from trade_rl.data.artifacts.verified_bytes import load_dataset_from_verified_bytes

_NESTINGS = [("[", "]"), ('{"x":', "}")]


def _nested_json(root: str, opening: str, closing: str, depth: int) -> str:
    assert root.endswith("}")
    return root[:-1] + ',"nested":' + opening * depth + "0" + closing * depth + "}"


def _canonical_overflow(root: str, opening: str, closing: str) -> str:
    # The C decoder and recursive Python canonicalizer have different stack
    # budgets. Establish an actual decoder-success / canonicalizer-failure
    # witness instead of assuming an identical depth on every supported host.
    for depth in (256, 384, 512, 640, 768, 896, 1024, 1536, 2048):
        candidate = _nested_json(root, opening, closing, depth)
        try:
            decoded = strict_json_loads(candidate)
        except RecursionError:
            continue
        try:
            content_digest(decoded)
        except RecursionError:
            return candidate
    pytest.fail("no decoder-success/canonicalizer-overflow witness")


@pytest.mark.parametrize("opening,closing", _NESTINGS)
def test_verified_manifest_decoder_classifies_recursion(
    opening: str, closing: str
) -> None:
    manifest = _nested_json('{"artifact_digest":"x"}', opening, closing, 10000)
    with pytest.raises(
        ValueError, match="dataset manifest exceeds JSON recursion limit"
    ) as error:
        load_dataset_from_verified_bytes(manifest.encode(), b"not opened")
    assert isinstance(error.value.__cause__, RecursionError)


@pytest.mark.parametrize("opening,closing", _NESTINGS)
def test_verified_manifest_digest_classifies_recursion(
    opening: str, closing: str
) -> None:
    manifest = _canonical_overflow('{"artifact_digest":"x"}', opening, closing)
    with pytest.raises(
        ValueError, match="dataset manifest exceeds canonical JSON recursion limit"
    ) as error:
        load_dataset_from_verified_bytes(manifest.encode(), b"not opened")
    cause = error.value.__cause__
    assert isinstance(cause, RecursionError)
    assert "content_digest" in {
        frame.name for frame in traceback.extract_tb(cause.__traceback__)
    }


@pytest.mark.parametrize("opening,closing", _NESTINGS)
@pytest.mark.parametrize("stage", ["decode", "restore"])
def test_verified_embedded_identity_classifies_recursion(
    tmp_path: Path, opening: str, closing: str, stage: str
) -> None:
    dataset = _dataset()
    artifact = write_market_dataset_files(tmp_path, dataset)
    original = artifact.manifest_path.read_bytes()
    arrays = artifact.arrays_path.read_bytes()
    manifest = json.loads(original)
    identity = manifest["dataset"]["identity_payload_json"]
    if stage == "decode":
        changed_identity = _nested_json(identity, opening, closing, 10000)
        message = "dataset identity payload exceeds JSON recursion limit"
        expected_frame = "parse_identity_json"
    else:
        changed_identity = _canonical_overflow(identity, opening, closing)
        message = "dataset reconstruction exceeds recursion limit"
        expected_frame = "canonical_identity_json"
    manifest["dataset"]["identity_payload_json"] = changed_identity
    manifest.pop("artifact_digest")
    manifest["artifact_digest"] = content_digest(manifest)
    changed = canonical_json_bytes(manifest)
    with pytest.raises(ValueError, match=message) as error:
        load_dataset_from_verified_bytes(changed, arrays)
    cause = error.value.__cause__
    assert isinstance(cause, RecursionError)
    assert expected_frame in {
        frame.name for frame in traceback.extract_tb(cause.__traceback__)
    }
    assert artifact.manifest_path.read_bytes() == original
    assert artifact.arrays_path.read_bytes() == arrays
    restored, digest = load_dataset_from_verified_bytes(original, arrays)
    assert restored.dataset_id == dataset.dataset_id
    assert digest == artifact.artifact_digest
