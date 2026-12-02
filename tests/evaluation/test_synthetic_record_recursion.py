"""Malformed synthetic marker exception taxonomy, without executing an attempt."""

import subprocess
import sys
from pathlib import Path

import pytest

from trade_rl.evaluation.runs import synthetic_value_attempt as owner
from trade_rl.evaluation.runs.synthetic_value_costaware_attempt import (
    load_synthetic_cost_aware_attempt,
)


def _load(root: Path, *, cost_aware: bool) -> None:
    pins = dict(
        expected_result_sha256="a" * 64,
        expected_model_sha256="b" * 64,
        expected_dataset_id="c" * 64,
    )
    if cost_aware:
        load_synthetic_cost_aware_attempt(
            root, expected_forecast_sha256="d" * 64, **pins
        )
    else:
        owner.load_synthetic_value_attempt(root, **pins)


@pytest.mark.parametrize("cost_aware", [False, True])
@pytest.mark.parametrize("opening,closing", [(b"[", b"]"), (b'{"x":', b"}")])
def test_marker_decoder_recursion(
    tmp_path: Path, cost_aware: bool, opening: bytes, closing: bytes
) -> None:
    path = tmp_path / "complete" / "record.json"
    path.parent.mkdir()
    raw = opening * 10000 + b"0" + closing * 10000
    path.write_bytes(raw)
    with pytest.raises(
        ValueError, match="invalid attempt JSON: complete/record.json"
    ) as exc:
        _load(tmp_path, cost_aware=cost_aware)
    assert isinstance(exc.value.__cause__, RecursionError)
    assert path.read_bytes() == raw


@pytest.mark.parametrize("cost_aware", [False, True])
def test_marker_canonical_recursion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cost_aware: bool
) -> None:
    path = tmp_path / "complete" / "record.json"
    path.parent.mkdir()
    raw = b'{"test":0}'
    path.write_bytes(raw)
    fault = RecursionError("injected canonical recursion")

    def fail(value: object) -> bytes:
        assert value == {"test": 0}
        raise fault

    with monkeypatch.context() as scoped:
        scoped.setattr(owner, "canonical_json_bytes", fail)
        with pytest.raises(
            ValueError,
            match="attempt JSON exceeds canonical recursion limit: complete/record.json",
        ) as exc:
            _load(tmp_path, cost_aware=cost_aware)
    assert exc.value.__cause__ is fault
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="complete marker differs"):
        _load(tmp_path, cost_aware=cost_aware)


@pytest.mark.parametrize("cost_aware", [False, True])
def test_marker_actual_canonical_recursion(tmp_path: Path, cost_aware: bool) -> None:
    path = tmp_path / "complete" / "record.json"
    path.parent.mkdir()
    raw = b'{"x":' * 300 + b"0" + b"}" * 300
    path.write_bytes(raw)

    # Limit only the child interpreter, with a successful decode control.
    script = """
import json
import sys
from pathlib import Path

from trade_rl.evaluation.runs.synthetic_value_attempt import load_synthetic_value_attempt
from trade_rl.evaluation.runs.synthetic_value_costaware_attempt import load_synthetic_cost_aware_attempt

root = Path(sys.argv[1])
cost_aware = sys.argv[2] == "1"
sys.setrecursionlimit(500)
raw = (root / "complete" / "record.json").read_bytes()
assert type(json.loads(raw.decode("utf-8"))) is dict
try:
    pins = dict(
        expected_result_sha256="a" * 64,
        expected_model_sha256="b" * 64,
        expected_dataset_id="c" * 64,
    )
    if cost_aware:
        load_synthetic_cost_aware_attempt(
            root, expected_forecast_sha256="d" * 64, **pins
        )
    else:
        load_synthetic_value_attempt(root, **pins)
except ValueError as error:
    assert str(error) == (
        "attempt JSON exceeds canonical recursion limit: complete/record.json"
    )
    assert isinstance(error.__cause__, RecursionError)
else:
    raise AssertionError("malformed marker was accepted")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(int(cost_aware))],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert path.read_bytes() == raw
