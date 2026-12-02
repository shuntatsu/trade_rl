"""Falsification contracts for persisted Binance Vision repair evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from tests.evaluation.experiments.bootstrap.test_binance_repair import (
    _config,
    _freeze,
    _open_ms,
)
from trade_rl.evaluation.experiments.bootstrap import binance
from trade_rl.evaluation.experiments.bootstrap.binance import (
    _inspect_frozen_binance_source,
)
from trade_rl.integrations.binance import BinanceTransportError, vision_cache_path

# These tests mutate only source-evidence contracts, never strategy outcomes.


def _resolution(root: Path) -> dict[str, object]:
    payload = json.loads((root / "vision-resolution.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _repair_url(root: Path) -> str:
    payload = _resolution(root)
    repairs = payload["repairs"]
    assert isinstance(repairs, list) and len(repairs) == 1
    repair = repairs[0]
    assert isinstance(repair, dict)
    urls = repair["daily_urls"]
    assert isinstance(urls, list) and len(urls) >= 1
    return str(urls[0])


def test_resolution_tamper_is_recomputed_from_primary_evidence(tmp_path: Path) -> None:
    missing = _open_ms(9, 4)
    root, _live, _frozen = _freeze(tmp_path, missing_primary_opens=(missing,))
    path = root / "vision-resolution.json"
    payload = _resolution(root)
    repairs = payload["repairs"]
    assert isinstance(repairs, list)
    repair = repairs[0]
    assert isinstance(repair, dict)
    repair["missing_open_ms"] = [missing + 60 * 60 * 1_000]
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="resolution"):
        _inspect_frozen_binance_source(_config(), root)


def test_repair_url_order_tamper_is_rejected(tmp_path: Path) -> None:
    first = _open_ms(8, 2)
    second = _open_ms(18, 7)
    root, _live, _frozen = _freeze(
        tmp_path,
        missing_primary_opens=(first, second),
    )
    path = root / "vision-resolution.json"
    payload = _resolution(root)
    repairs = payload["repairs"]
    assert isinstance(repairs, list)
    repair = repairs[0]
    assert isinstance(repair, dict)
    urls = repair["daily_urls"]
    assert isinstance(urls, list) and len(urls) == 2
    repair["daily_urls"] = list(reversed(urls))
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="resolution"):
        _inspect_frozen_binance_source(_config(), root)


def test_repair_sidecar_digest_tamper_is_rejected(tmp_path: Path) -> None:
    root, _live, _frozen = _freeze(
        tmp_path,
        missing_primary_opens=(_open_ms(11, 6),),
    )
    cache = vision_cache_path(root / "vision-cache", _repair_url(root))
    sidecar = cache.with_suffix(".json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["sha256"] = "0" * 64
    sidecar.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(BinanceTransportError, match="digest|mismatch"):
        _inspect_frozen_binance_source(_config(), root)


def test_offline_reinspection_and_repair_load_do_not_use_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _live, _frozen = _freeze(
        tmp_path,
        missing_primary_opens=(_open_ms(14, 9),),
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("offline inspection used network"),
    )

    frozen = _inspect_frozen_binance_source(_config(), root)
    config = _config()
    rows, source = frozen.composite_transport.load_klines(
        market=config.market,
        symbol="TESTUSDT",
        interval="1h",
        start_ms=int(config.data_start.timestamp() * 1_000),
        end_ms=int(config.data_stop_exclusive.timestamp() * 1_000),
        mode="vision",
    )

    assert source == "vision"
    assert len(rows) == 31 * 24


def test_offline_inspection_rejects_self_consistent_repair_overlap_conflict(
    tmp_path: Path,
) -> None:
    missing = _open_ms(21, 8)
    overlap = _open_ms(21, 9)
    root, live, _frozen = _freeze(tmp_path, missing_primary_opens=(missing,))
    repair_url = _repair_url(root)
    live.conflicting_daily_open = overlap
    payload = live._payload(repair_url)
    cache = vision_cache_path(root / "vision-cache", repair_url)
    cache.write_bytes(payload)
    sidecar = cache.with_suffix(".json")
    evidence = json.loads(sidecar.read_text(encoding="utf-8"))
    evidence["sha256"] = hashlib.sha256(payload).hexdigest()
    evidence["size_bytes"] = len(payload)
    sidecar.write_text(json.dumps(evidence, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="conflict|overlap"):
        _inspect_frozen_binance_source(_config(), root)


def test_resolution_rejects_float_timestamp_alias(tmp_path: Path) -> None:
    missing = _open_ms(9, 4)
    root, _live, frozen = _freeze(tmp_path, missing_primary_opens=(missing,))
    path = root / "vision-resolution.json"
    payload = _resolution(root)
    repairs = payload["repairs"]
    assert isinstance(repairs, list)
    repair = repairs[0]
    assert isinstance(repair, dict)
    assert repair["missing_open_ms"] == [missing]
    assert type(repair["missing_open_ms"][0]) is int
    # A native JSON number with a different canonical representation compares
    # equal in Python but is not the preregistered integer millisecond identity.
    repair["missing_open_ms"] = [float(missing)]
    assert float(missing) == missing
    wire = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(wire).hexdigest() != frozen.vision_resolution_digest
    path.write_bytes(wire)

    with pytest.raises(ValueError, match="resolution"):
        _inspect_frozen_binance_source(_config(), root)


def test_resolution_accepts_reordered_members_and_whitespace(tmp_path: Path) -> None:
    root, _live, frozen = _freeze(tmp_path, missing_primary_opens=(_open_ms(9, 4),))
    path = root / "vision-resolution.json"
    payload = _resolution(root)
    path.write_text(
        json.dumps(dict(reversed(tuple(payload.items()))), indent=2),
        encoding="utf-8",
    )

    observed = _inspect_frozen_binance_source(_config(), root)

    wire = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    assert observed.vision_resolution_digest == hashlib.sha256(wire).hexdigest()
    assert observed.vision_resolution_digest == frozen.vision_resolution_digest


@pytest.mark.parametrize("extra", ([0], {"x": 0}), ids=("array", "object"))
def test_resolution_classifies_post_decode_recursion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: object
) -> None:
    root, _live, frozen = _freeze(tmp_path, missing_primary_opens=(_open_ms(9, 4),))
    path = root / "vision-resolution.json"
    original = path.read_bytes()
    payload = _resolution(root)
    payload["extra"] = extra
    malformed = json.dumps(payload).encode()
    path.write_bytes(malformed)
    canonical = binance.canonical_json_bytes
    failure = RecursionError("synthetic canonical recursion")

    def fail_observed(value: object) -> bytes:
        if isinstance(value, dict) and value == payload:
            raise failure
        return canonical(value)

    with monkeypatch.context() as patch:
        patch.setattr(binance, "canonical_json_bytes", fail_observed)
        with pytest.raises(ValueError, match="Vision resolution.*recursion") as caught:
            _inspect_frozen_binance_source(_config(), root)
    assert caught.value.__cause__ is failure
    assert path.read_bytes() == malformed
    path.write_bytes(original)
    assert _inspect_frozen_binance_source(_config(), root).vision_resolution_digest == (
        frozen.vision_resolution_digest
    )


def test_resolution_does_not_classify_generated_side_recursion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _live, frozen = _freeze(tmp_path, missing_primary_opens=(_open_ms(9, 4),))
    path = root / "vision-resolution.json"
    original = path.read_bytes()
    build_expected = binance._vision_resolution_payload
    canonical = binance.canonical_json_bytes
    failure = RecursionError("internal generated resolution recursion")
    generated: list[object] = []

    def capture_expected(*args, **kwargs):
        value = build_expected(*args, **kwargs)
        generated.append(value)
        return value

    def fail_generated(value: object) -> bytes:
        if generated and value is generated[-1]:
            raise failure
        return canonical(value)

    with monkeypatch.context() as patch:
        patch.setattr(binance, "_vision_resolution_payload", capture_expected)
        patch.setattr(binance, "canonical_json_bytes", fail_generated)
        with pytest.raises(RecursionError) as caught:
            _inspect_frozen_binance_source(_config(), root)
    assert caught.value is failure
    assert len(generated) == 1
    assert path.read_bytes() == original
    assert _inspect_frozen_binance_source(_config(), root).vision_resolution_digest == (
        frozen.vision_resolution_digest
    )


def test_resolution_real_post_decode_object_recursion(tmp_path: Path) -> None:
    root, _live, frozen = _freeze(tmp_path, missing_primary_opens=(_open_ms(9, 4),))
    path = root / "vision-resolution.json"
    original = path.read_bytes()
    wire = json.dumps(_resolution(root), separators=(",", ":")).encode()
    malformed = wire[:-1] + b',"extra":' + b'{"x":' * 300 + b"0" + b"}" * 301
    path.write_bytes(malformed)
    # Isolate stack settings from pytest. Assert the real decoder succeeds
    # and the real canonical conversion exhausts the stack before testing
    # the inspector; this is not a fixed application-level depth limit.
    script = """\
import sys
from pathlib import Path
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.experiments.bootstrap.binance import _inspect_frozen_binance_source
from tests.evaluation.experiments.bootstrap.test_binance_repair import _config
root = Path(sys.argv[1])
path = root / "vision-resolution.json"
raw = path.read_bytes()
sys.setrecursionlimit(500)
observed = strict_json_loads(raw.decode("utf-8"))
assert type(observed) is dict
try:
    canonical_json_bytes(observed)
except RecursionError:
    pass
else:
    raise AssertionError("fixture did not trigger actual canonical recursion")
try:
    _inspect_frozen_binance_source(_config(), root)
except ValueError as error:
    assert "Vision resolution exceeds canonical JSON recursion limit" in str(error)
    assert type(error.__cause__) is RecursionError
else:
    raise AssertionError("actual recursive resolution was not rejected")
assert path.read_bytes() == raw
"""
    child = subprocess.run(
        [sys.executable, "-c", script, str(root)],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert path.read_bytes() == malformed
    path.write_bytes(original)
    assert _inspect_frozen_binance_source(_config(), root).vision_resolution_digest == (
        frozen.vision_resolution_digest
    )
