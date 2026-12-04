"""Synthetic terminal codecs must not discard fractional timestamp precision."""

import json

import pytest

from tests.evaluation.experiments.test_terminal_native_datetime import _terminal
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.experiments import codec
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
@pytest.mark.parametrize(
    "wire",
    [
        "2026-01-02T03:04:05.1234567Z",
        "2026-01-02T03:04:05,1234567Z",
        "2026-01-02T03:04:05-01:00:00.1234567",
        "2026-01-02T03:04:05+01:00:00.1234567",
        "2026-01-02T03:04:05+00:00:00.123456",
        "2026-01-02T03:04:05-00:00:00.123456",
    ],
)
def test_terminal_codec_rejects_lossy_fraction(owner, wire):
    artifact, field = _terminal(owner)
    payload = json.loads(canonical_json_bytes(artifact.to_payload()))
    payload[field] = wire
    reader = getattr(codec, f"_{owner}_from_payload")
    with pytest.raises(ArtifactIntegrityError) as caught:
        reader(payload)
    error = caught.value.__cause__ or caught.value
    assert field in str(error)
    assert "losslessly representable" in str(error)


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
@pytest.mark.parametrize(
    "wire, expected",
    [
        ("2026-01-02T03:04:05.123456000Z", "2026-01-02T03:04:05.123456Z"),
        ("2026-01-02T04:04:05.123456+01:00", "2026-01-02T03:04:05.123456Z"),
        ("2026-01-02T04:04:05+01:00:00.123456000", "2026-01-02T03:04:04.876544Z"),
        ("2026-01-02T02:04:05-01:00:00.123456", "2026-01-02T03:04:05.123456Z"),
        ("2026-01-02T03:04:05-00:00:01.123456", "2026-01-02T03:04:06.123456Z"),
        ("2026-01-02T04:04:05+010000,123456", "2026-01-02T03:04:04.876544Z"),
        ("2026-01-02T04:04:05+01:00:00.1", "2026-01-02T03:04:04.900000Z"),
    ],
)
def test_terminal_codec_preserves_representable_fraction(owner, wire, expected):
    artifact, field = _terminal(owner)
    payload = json.loads(canonical_json_bytes(artifact.to_payload()))
    payload[field] = wire
    reader = getattr(codec, f"_{owner}_from_payload")
    result = reader(payload)
    normalized = json.loads(canonical_json_bytes(result.to_payload()))
    assert normalized[field] == expected
    assert reader(normalized).digest == result.digest
