"""Malformed synthetic credit replay bytes must fail at the sample boundary."""

import subprocess
import sys
from dataclasses import replace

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


def test_credit_sample_rejects_step_canonical_recursion():
    script = """
import sys
from dataclasses import replace
from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards

first, _, context = _replays()
raw = b'{"x":' * 300 + b'0' + b'}' * 300
malformed = replace(first, step_receipts=(raw, *first.step_receipts[1:]))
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
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
