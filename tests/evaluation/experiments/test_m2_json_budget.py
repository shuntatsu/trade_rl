"""Bounded M2 metadata JSON, independently of decoded object validity."""

from pathlib import Path

import pytest

from trade_rl.artifacts import verified_file
from trade_rl.evaluation.experiments.bootstrap import _json_reader, binance, workflow
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.evidence import _read_manifest
from trade_rl.evaluation.experiments.store import StudyStore


def test_production_json_budget_accepts_actual_exact_size(tmp_path: Path) -> None:
    from trade_rl.evaluation.experiments import _json_io

    limit = 64 * 1024 * 1024
    assert _json_io.MAX_M2_JSON_BYTES == limit
    path = tmp_path / "exact-size.bin"
    # Exercise the real descriptor read at the policy limit, independently
    # of JSON parsing/decoded heap size.
    with path.open("wb") as handle:
        handle.truncate(limit)
    assert len(_json_io.read_m2_json_snapshot(path, field="metadata")) == limit
    with path.open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="byte limit"):
        _json_io.read_m2_json_snapshot(path, field="metadata")


@pytest.mark.parametrize("reader", ["store", "bootstrap", "evidence"])
def test_oversized_initial_json_rejected_before_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    # A sparse synthetic file tests the actual production limit without
    # allocating or reading a large payload in the test process.
    store = StudyStore(tmp_path / "study")
    target = store.root / "manifest.json"
    with target.open("wb") as handle:
        handle.truncate(64 * 1024 * 1024 + 1)
    original_open = verified_file.open_regular_binary

    def refuse_open(path: Path, *, field: str, buffering: int = -1):
        if path == target:
            pytest.fail("oversized JSON reached descriptor open")
        return original_open(path, field=field, buffering=buffering)

    monkeypatch.setattr(verified_file, "open_regular_binary", refuse_open)
    error = ValueError if reader == "bootstrap" else ArtifactIntegrityError
    with pytest.raises(error, match="byte limit"):
        if reader == "store":
            store.read_json("manifest.json")
        elif reader == "bootstrap":
            _json_reader._read_json_object(target, label="bootstrap config")
        else:
            _read_manifest(store.root)
    assert target.stat().st_size == 64 * 1024 * 1024 + 1


@pytest.mark.parametrize("writer", ["store", "vision", "bootstrap"])
def test_oversized_json_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    # Use a small test budget, leaving real policy and actual file-size
    # rejection independently covered by the sparse-file regression above.
    from trade_rl.evaluation.experiments import _json_io

    monkeypatch.setattr(_json_io, "MAX_M2_JSON_BYTES", 32)
    store = StudyStore(tmp_path / "study")
    path = store.root / "manifest.json"
    value = {"value": "x" * 32}
    with pytest.raises(ValueError, match="byte limit"):
        if writer == "store":
            store.publish_json_once("manifest.json", value)
        elif writer == "vision":
            binance._write_json(path, value)
        else:
            workflow._write_json(path, value)
    assert not path.exists()
    assert not list(store.root.glob(".manifest.json.staging-*"))


@pytest.mark.parametrize("writer", ["store", "vision", "bootstrap"])
def test_json_budget_counts_wire_bytes_and_accepts_exact_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    import json
    import os

    from trade_rl.evaluation.experiments import _json_io

    store = StudyStore(tmp_path / "study")
    path = store.root / "manifest.json"
    value = {"value": "日本語"}
    if writer == "store":
        expected = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

        def publish():
            store.publish_json_once("manifest.json", value)

    else:
        expected = (
            json.dumps(value, sort_keys=True, separators=(",", ":")) + os.linesep
        ).encode("utf-8")

        def publish():
            (binance if writer == "vision" else workflow)._write_json(path, value)

    monkeypatch.setattr(_json_io, "MAX_M2_JSON_BYTES", len(expected) - 1)
    with pytest.raises(ValueError, match="byte limit"):
        publish()
    assert not path.exists()
    monkeypatch.setattr(_json_io, "MAX_M2_JSON_BYTES", len(expected))
    publish()
    assert path.read_bytes() == expected
    assert store.read_json("manifest.json") == value
    assert _json_reader._read_json_object(path, label="bootstrap config") == value
    assert _read_manifest(store.root) == value
    monkeypatch.setattr(_json_io, "MAX_M2_JSON_BYTES", len(expected) - 1)
    with pytest.raises(ArtifactIntegrityError, match="byte limit"):
        store.read_json("manifest.json")
    with pytest.raises(ValueError, match="byte limit"):
        _json_reader._read_json_object(path, label="bootstrap config")
    with pytest.raises(ArtifactIntegrityError, match="byte limit"):
        _read_manifest(store.root)
    assert path.read_bytes() == expected


def test_evidence_writer_rejects_oversized_manifest_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.evaluation.experiments.test_evidence_identity import _published_evidence
    from trade_rl.evaluation.experiments import _json_io

    monkeypatch.setattr(_json_io, "MAX_M2_JSON_BYTES", 32)
    with pytest.raises(ValueError, match="EvidenceSet manifest.*byte limit"):
        _published_evidence(tmp_path, monkeypatch)
    assert not (tmp_path / "study/evidence/baseline").exists()
    assert not list((tmp_path / "study").glob(".baseline.staging-*"))


def test_evidence_manifest_exact_limit_and_one_byte_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.evaluation.experiments.test_evidence_identity import _published_evidence
    from trade_rl.evaluation.experiments import _json_io

    # Independently measure native wire length using the synthetic fixture
    # before configuring the test boundary.
    with monkeypatch.context() as local:
        store, _, _ = _published_evidence(tmp_path / "calibration", local)
        limit = (store.root / "evidence/baseline/manifest.json").stat().st_size
    with monkeypatch.context() as local:
        local.setattr(_json_io, "MAX_M2_JSON_BYTES", limit)
        store, _, result = _published_evidence(tmp_path / "exact", local)
        path = store.root / "evidence/baseline/manifest.json"
        assert path.stat().st_size == limit
        assert _read_manifest(path.parent)["fingerprint"] == result.fingerprint
    with monkeypatch.context() as local:
        local.setattr(_json_io, "MAX_M2_JSON_BYTES", limit - 1)
        with pytest.raises(ValueError, match="EvidenceSet manifest.*byte limit"):
            _published_evidence(tmp_path / "over", local)
        assert not (tmp_path / "over/study/evidence/baseline").exists()
