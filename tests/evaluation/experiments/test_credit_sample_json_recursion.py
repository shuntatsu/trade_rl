"""Malformed synthetic credit replay bytes must fail at the sample boundary."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards


@pytest.mark.parametrize("boundary", ["terminal", "step"])
@pytest.mark.parametrize("container", ["array", "object"])
def test_credit_sample_rejects_decoder_recursion(boundary, container):
    first, _, context = _replays()
    if container == "array":
        raw = b"[" * 10000 + b"0" + b"]" * 10000
    else:
        raw = b'{"x":' * 10000 + b"0" + b"}" * 10000
    if boundary == "terminal":
        malformed = replace(first, terminal_state_bytes=raw)
    else:
        malformed = replace(first, step_receipts=(raw, *first.step_receipts[1:]))
    with pytest.raises(ValueError, match="JSON recursion limit") as error:
        credit_event_rewards(malformed, **context)
    assert isinstance(error.value.__cause__, RecursionError)
    assert sum(credit_event_rewards(first, **context)) == first.total_reward


@pytest.mark.parametrize("position", ["first", "last"])
def test_credit_sample_rejects_step_canonical_recursion(position):
    script = """
import sys
from dataclasses import replace
from hashlib import sha256
from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards

first, _, context = _replays()
raw = b'{"x":' * 300 + b'0' + b'}' * 300
index = 0 if sys.argv[1] == "first" else len(first.step_receipts) - 1
receipts = list(first.step_receipts)
digests = list(first.step_digests)
receipts[index] = raw
digests[index] = sha256(raw).hexdigest()
malformed = replace(first, step_receipts=tuple(receipts), step_digests=tuple(digests))
sys.setrecursionlimit(500)
decoded = strict_json_loads(raw.decode("utf-8"))
try:
    canonical_json_bytes(decoded)
except RecursionError:
    pass
else:
    raise AssertionError("canonical recursion oracle did not reproduce")
try:
    credit_event_rewards(malformed, **context)
except ValueError as error:
    assert "JSON recursion limit" in str(error)
    assert isinstance(error.__cause__, RecursionError)
else:
    raise AssertionError("malformed receipt was accepted")
assert sum(credit_event_rewards(first, **context)) == first.total_reward
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, position],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_credit_sample_rejects_boundary_depth_without_raw_recursion():
    script = """
import sys
from dataclasses import replace
from hashlib import sha256
from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards

first, _, context = _replays()
sys.setrecursionlimit(500)
# Sweep across the canonical serializer's actual recursion boundary. The raw
# receipt is already canonical and its digest matches, but its schema is invalid.
# First and later actor receipts must both reject it via ValueError.
for index in (0, len(first.step_receipts) - 1):
    for depth in range(230, 261):
        raw = b'{"x":' * depth + b'0' + b'}' * depth
        receipts = list(first.step_receipts)
        digests = list(first.step_digests)
        receipts[index] = raw
        digests[index] = sha256(raw).hexdigest()
        malformed = replace(first, step_receipts=tuple(receipts), step_digests=tuple(digests))
        try:
            credit_event_rewards(malformed, **context)
        except ValueError as error:
            if isinstance(error.__cause__, RecursionError):
                assert "JSON recursion limit" in str(error), str(error)
            else:
                assert 'differs from sample context' in str(error), str(error)
        else:
            raise AssertionError('accepted invalid receipt schema')
assert sum(credit_event_rewards(first, **context)) == first.total_reward
for index in (0, len(first.step_receipts) - 1):
    digests = list(first.step_digests)
    digests[index] = 'f' * 64
    try:
        credit_event_rewards(replace(first, step_digests=tuple(digests)), **context)
    except ValueError as error:
        assert 'differs from sample context' in str(error)
    else:
        raise AssertionError('accepted incorrect receipt digest')
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
