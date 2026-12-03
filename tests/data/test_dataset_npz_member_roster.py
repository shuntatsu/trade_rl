"""Physical Dataset array roster tests using only synthetic artifacts."""

import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tests.data.test_market_dataset_artifact import _dataset, _dataset_v7
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import (
    MarketDataset,
    load_market_dataset_artifact,
    load_published_market_dataset_artifact,
    write_market_dataset_files,
)
from trade_rl.data.artifacts.verified_bytes import load_dataset_from_verified_bytes


def _members(payload: bytes) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return [
            (member.filename, archive.read(member)) for member in archive.infolist()
        ]


def _pack(
    members: list[tuple[str, bytes]], compression: int = zipfile.ZIP_STORED
) -> bytes:
    buffer = io.BytesIO()
    with (
        warnings.catch_warnings(),
        zipfile.ZipFile(buffer, "w", compression=compression) as archive,
    ):
        warnings.filterwarnings(
            "ignore", message="Duplicate name: .*", category=UserWarning
        )
        for name, payload in members:
            archive.writestr(name, payload)
    return buffer.getvalue()


def _rebound_manifest(original: bytes, arrays: bytes) -> tuple[bytes, str]:
    manifest = json.loads(original)
    manifest["arrays_digest"] = hashlib.sha256(arrays).hexdigest()
    manifest.pop("artifact_digest")
    digest = content_digest(manifest)
    manifest["artifact_digest"] = digest
    return canonical_json_bytes(manifest), digest


def _load(
    root: Path, reader: str, manifest: bytes, arrays: bytes
) -> tuple[MarketDataset, str | None]:
    if reader == "bytes":
        return load_dataset_from_verified_bytes(manifest, arrays)
    (root / "manifest.json").write_bytes(manifest)
    (root / "arrays.npz").write_bytes(arrays)
    if reader == "file":
        return load_market_dataset_artifact(root), None
    artifact, dataset = load_published_market_dataset_artifact(root)
    return dataset, artifact.artifact_digest


@pytest.mark.parametrize("reader", ["file", "published", "bytes"])
@pytest.mark.parametrize("schema", ["v3", "v4"])
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("duplicate-same", "duplicate members"),
        ("duplicate-conflicting", "duplicate members"),
        ("alias-conflicting", "array names do not match manifest"),
        ("extensionless", "array names do not match manifest"),
        ("embedded-nul", "array names do not match manifest"),
        ("bare-npy", "expected NPZ"),
        ("missing", "array names do not match manifest"),
        ("extra", "array names do not match manifest"),
    ],
)
def test_dataset_reader_requires_exact_physical_array_roster(
    tmp_path: Path, schema: str, reader: str, case: str, message: str
) -> None:
    dataset = _dataset() if schema == "v3" else _dataset_v7()
    artifact = write_market_dataset_files(tmp_path, dataset)
    original = artifact.manifest_path.read_bytes()
    arrays = artifact.arrays_path.read_bytes()
    members = _members(arrays)
    close = dict(members)["close.npy"]
    alternative = io.BytesIO()
    np.save(alternative, dataset.close + 1, allow_pickle=False)
    other = alternative.getvalue()
    if case == "duplicate-same":
        changed = _pack([("close.npy", close), *members])
    elif case == "duplicate-conflicting":
        changed = _pack([("close.npy", other), *members])
    elif case == "alias-conflicting":
        changed = _pack(
            [(name, other if name == "close.npy" else raw) for name, raw in members]
            + [("close", close)]
        )
    elif case == "extensionless":
        changed = _pack(
            [("close" if name == "close.npy" else name, raw) for name, raw in members]
        )
    elif case == "embedded-nul":
        # ZipInfo.filename truncates NUL; preserve the physical filename length
        # by replacing the same-length marker in both ZIP headers.
        renamed = _pack(
            [
                ("close.npyXjunk" if name == "close.npy" else name, raw)
                for name, raw in members
            ]
        )
        assert renamed.count(b"close.npyXjunk") == 2
        changed = renamed.replace(b"close.npyXjunk", b"close.npy\x00junk")
    elif case == "bare-npy":
        changed = close
    elif case == "missing":
        changed = _pack([(name, raw) for name, raw in members if name != "close.npy"])
    else:
        assert case == "extra"
        changed = _pack([*members, ("extra.npy", close)])
    manifest, digest = _rebound_manifest(original, changed)
    assert digest != artifact.artifact_digest
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, reader, manifest, changed)
    assert artifact.manifest_path.read_bytes() == (
        original if reader == "bytes" else manifest
    )
    assert artifact.arrays_path.read_bytes() == (
        arrays if reader == "bytes" else changed
    )
    restored, observed = _load(tmp_path, reader, original, arrays)
    assert restored.dataset_id == dataset.dataset_id
    np.testing.assert_array_equal(restored.close, dataset.close)
    if reader != "file":
        assert observed == artifact.artifact_digest


@pytest.mark.parametrize("reader", ["file", "published", "bytes"])
@pytest.mark.parametrize("schema", ["v3", "v4"])
def test_dataset_reader_preserves_valid_repacked_array_identity(
    tmp_path: Path, schema: str, reader: str
) -> None:
    dataset = _dataset() if schema == "v3" else _dataset_v7()
    artifact = write_market_dataset_files(tmp_path, dataset)
    original = artifact.manifest_path.read_bytes()
    arrays = artifact.arrays_path.read_bytes()
    # Raw bytes and manifest digest change; semantic Dataset identity must not.
    repacked = _pack(list(reversed(_members(arrays))), zipfile.ZIP_DEFLATED)
    assert repacked != arrays
    manifest, digest = _rebound_manifest(original, repacked)
    assert digest != artifact.artifact_digest
    restored, observed = _load(tmp_path, reader, manifest, repacked)
    assert restored.dataset_id == dataset.dataset_id
    np.testing.assert_array_equal(restored.close, dataset.close)
    if reader != "file":
        assert observed == digest
