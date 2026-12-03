"""Malformed synthetic credit replay bytes must fail at the sample boundary."""

import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards


@pytest.mark.parametrize("boundary", ["terminal", "first", "middle", "last"])
@pytest.mark.parametrize("container", ["array", "object"])
def test_credit_sample_rejects_decoder_recursion(boundary, container):
    first, _, context = _replays()
    assert len(first.step_receipts) >= 3
    if container == "array":
        raw = b"[" * 10000 + b"0" + b"]" * 10000
    else:
        raw = b'{"x":' * 10000 + b"0" + b"}" * 10000
    digest = sha256(raw).hexdigest()
    if boundary == "terminal":
        malformed = replace(
            first, terminal_state_bytes=raw, terminal_state_digest=digest
        )
    else:
        index = {"first": 0, "middle": 1, "last": len(first.step_receipts) - 1}[
            boundary
        ]
        receipts, digests = list(first.step_receipts), list(first.step_digests)
        receipts[index], digests[index] = raw, digest
        malformed = replace(
            first, step_receipts=tuple(receipts), step_digests=tuple(digests)
        )
    with pytest.raises(ValueError, match="JSON recursion limit") as error:
        credit_event_rewards(malformed, **context)
    assert isinstance(error.value.__cause__, RecursionError)
    assert sum(credit_event_rewards(first, **context)) == first.total_reward


@pytest.mark.parametrize("position", ["first", "middle", "last"])
@pytest.mark.parametrize("shape", ["object", "mixed"])
def test_credit_sample_rejects_step_canonical_recursion(position, shape):
    script = """
import sys
from dataclasses import replace
from hashlib import sha256
from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards

first, _, context = _replays()
assert len(first.step_receipts) >= 3
raw = (b'{"x":' * 300 + b'0' + b'}' * 300 if sys.argv[2] == "object"
       else b'{"x":' + b'[{"x":' * 200 + b'0' + b'}]' * 200 + b'}')
index = {"first": 0, "middle": 1, "last": len(first.step_receipts) - 1}[sys.argv[1]]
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
        [sys.executable, "-c", script, position, shape],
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
assert len(first.step_receipts) >= 3
for index in (0, 1, len(first.step_receipts) - 1):
    seen = set()
    for depth in range(180, 321):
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
                seen.add("recursion")
            else:
                assert 'differs from sample context' in str(error), str(error)
                seen.add("schema")
        else:
            raise AssertionError('accepted invalid receipt schema')
    assert seen == {"recursion", "schema"}, (index, seen)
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


@pytest.mark.parametrize("shape", ["object", "mixed"])
def test_terminal_canonical_recursion_is_classified_after_decode(shape):
    script = """
import sys
from dataclasses import replace
from hashlib import sha256
from tests.evaluation.experiments.test_credit_study import _replays
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.experiments.credit_study_samples import credit_event_rewards

first, _, context = _replays()
original = first.terminal_state_bytes
needle = b'"schema":"local_credit_event_state_v1"'
assert original.count(needle) == 1
nested = (b'{"x":' * 300 + b'0' + b'}' * 300 if sys.argv[1] == "object"
          else b'[{"x":' * 200 + b'0' + b'}]' * 200)
raw = original.replace(needle, b'"schema":' + nested)
sys.setrecursionlimit(500)
decoded = strict_json_loads(raw.decode("utf-8"))
assert type(decoded) is dict
assert set(decoded) == set(strict_json_loads(original.decode("utf-8")))
try:
    canonical_json_bytes(decoded)
except RecursionError:
    pass
else:
    raise AssertionError("terminal canonical recursion witness missing")
malformed = replace(first, terminal_state_bytes=raw)
try:
    credit_event_rewards(malformed, **context)
except ValueError as error:
    assert "terminal state exceeds JSON recursion limit" in str(error)
    assert isinstance(error.__cause__, RecursionError)
else:
    raise AssertionError("accepted malformed terminal state")
# A re-pinned malformed byte string must also be rejected, but at the
# reconstructed native state digest check rather than canonical encoding.
try:
    credit_event_rewards(
        replace(malformed, terminal_state_digest=sha256(raw).hexdigest()), **context
    )
except ValueError as error:
    assert "account snapshot digest mismatch" in str(error)
else:
    raise AssertionError("accepted re-pinned malformed terminal state")
assert first.terminal_state_bytes == original
assert sum(credit_event_rewards(first, **context)) == first.total_reward
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, shape],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
