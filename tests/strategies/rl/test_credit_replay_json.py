"""Synthetic malformed receipt boundary checks; no actor or training execution."""

import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.strategies.rl.credit_replay import CreditPolicyReplay


def _replay(raw: bytes) -> CreditPolicyReplay:
    return CreditPolicyReplay(
        environment_digest="a" * 64,
        actions=(),
        step_digests=(),
        step_receipts=(),
        total_reward=Fraction(0),
        final_equity_quote=Fraction(1),
        terminal_state_digest=sha256(raw).hexdigest(),
        terminal_state_bytes=raw,
        start_index=0,
        expected_end_index=0,
        end_index=0,
        settlement_complete=True,
    )


@pytest.mark.parametrize("raw", [b"[]", b"null", b"true", b"1", b'"x"'])
def test_terminal_state_requires_object(raw: bytes) -> None:
    replay = _replay(raw)
    with pytest.raises(ValueError, match="terminal state.*JSON object"):
        replay.terminal_state_payload
    with pytest.raises(ValueError, match="terminal state.*JSON object"):
        replay.payload()
    with pytest.raises(ValueError, match="terminal state.*JSON object"):
        replay.digest
    assert replay.terminal_state_bytes == raw


@pytest.mark.parametrize(
    "raw",
    [b"[" * 10000 + b"0" + b"]" * 10000, b'{"x":' * 10000 + b"0" + b"}" * 10000],
    ids=["array", "object"],
)
def test_terminal_state_decoder_recursion(raw: bytes) -> None:
    replay = _replay(raw)
    with pytest.raises(ValueError, match="terminal state.*recursion") as caught:
        replay.terminal_state_payload
    assert isinstance(caught.value.__cause__, RecursionError)
    with pytest.raises(ValueError, match="terminal state.*recursion"):
        replay.payload()
    with pytest.raises(ValueError, match="terminal state.*recursion") as digest_error:
        replay.digest
    assert isinstance(digest_error.value.__cause__, RecursionError)
    assert replay.terminal_state_bytes == raw


def test_terminal_state_valid_payload_preserves_bytes_and_identity() -> None:
    raw = canonical_json_bytes({"account": {"value": "1"}})
    replay = _replay(raw)
    original_payload = replay.payload()
    original_digest = replay.digest
    decoded = replay.terminal_state_payload
    decoded["account"]["value"] = "changed"
    cast(dict[str, dict[str, str]], replay.payload()["terminal_state"])["account"][
        "value"
    ] = "changed"
    assert replay.payload() == original_payload
    assert replay.digest == original_digest
    assert replay.terminal_state_bytes == raw
    assert replay.terminal_state_digest == sha256(raw).hexdigest()
    assert replace(replay, terminal_state_bytes=raw) == replay


@pytest.mark.parametrize("raw", [b"[]", b"null", b"true", b"1", b'"x"'])
def test_step_receipt_requires_object(raw: bytes) -> None:
    replay = replace(_replay(b"{}"), step_receipts=(b"{}", raw))
    with pytest.raises(ValueError, match="step receipt.*JSON object"):
        replay.payload()
    with pytest.raises(ValueError, match="step receipt.*JSON object"):
        replay.digest
    assert replay.step_receipts == (b"{}", raw)


@pytest.mark.parametrize(
    "raw",
    [b"[" * 10000 + b"0" + b"]" * 10000, b'{"x":' * 10000 + b"0" + b"}" * 10000],
    ids=["array", "object"],
)
def test_step_receipt_decoder_recursion(raw: bytes) -> None:
    replay = replace(_replay(b"{}"), step_receipts=(raw,))
    with pytest.raises(ValueError, match="step receipt.*recursion") as caught:
        replay.payload()
    assert isinstance(caught.value.__cause__, RecursionError)
    with pytest.raises(ValueError, match="step receipt.*recursion"):
        replay.digest
    assert replay.step_receipts == (raw,)


def test_valid_step_receipts_preserve_order_and_identity() -> None:
    receipts = ({"value": [1]}, {"value": [2]})
    raw = tuple(canonical_json_bytes(receipt) for receipt in receipts)
    replay = replace(_replay(b"{}"), step_receipts=raw)
    payload = replay.payload()
    digest = replay.digest
    assert payload["step_receipts"] == list(receipts)
    cast(list[dict[str, list[int]]], payload["step_receipts"])[0]["value"].append(3)
    assert replay.payload()["step_receipts"] == list(receipts)
    assert replay.digest == digest
    assert replay.step_receipts == raw


@pytest.mark.parametrize("shape", ["object", "mixed"])
@pytest.mark.parametrize("member", ["terminal", "receipt"])
def test_replay_digest_classifies_post_decode_recursion(shape, member):
    script = """
import runpy
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.strategies.rl.credit_replay import CreditPolicyReplay

assert Path(CreditPolicyReplay.payload.__code__.co_filename).resolve() == (
    Path.cwd() / "trade_rl/strategies/rl/credit_replay.py"
).resolve()
make = runpy.run_path("tests/strategies/rl/test_credit_replay_json.py")["_replay"]
shape, member = sys.argv[1:]
raw = (b'{"x":' * 300 + b'0' + b'}' * 300 if shape == "object"
       else b'{"x":' + b'[{"x":' * 200 + b'0' + b'}]' * 200 + b'}')
normal = make(b"{}")
expected = sha256(canonical_json_bytes(normal.payload())).hexdigest()
if member == "terminal":
    replay = make(raw)
else:
    replay = replace(normal, actions=((0,),), step_receipts=(raw,),
                     step_digests=(sha256(raw).hexdigest(),))
sys.setrecursionlimit(500)
decoded = strict_json_loads(raw.decode("utf-8"))
assert type(decoded) is dict
payload = replay.payload()
assert type(payload) is dict
if member == "terminal":
    assert type(replay.terminal_state_payload) is dict
    assert type(payload["terminal_state"]) is dict
    assert replay.terminal_state_bytes == raw
    assert replay.terminal_state_digest == sha256(raw).hexdigest()
else:
    assert type(payload["step_receipts"][0]) is dict
    assert replay.step_receipts == (raw,)
    assert replay.step_digests == (sha256(raw).hexdigest(),)
try:
    canonical_json_bytes(payload)
except RecursionError:
    pass
else:
    raise AssertionError("post-decode canonical recursion witness missing")
try:
    replay.digest
except ValueError as exc:
    assert "canonical JSON recursion limit" in str(exc), repr(exc)
    assert isinstance(exc.__cause__, RecursionError), repr(exc)
else:
    raise AssertionError("recursive digest accepted")
assert normal.digest == expected
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, shape, member],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
