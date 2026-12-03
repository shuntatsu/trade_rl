"""Synthetic malformed receipt boundary checks; no actor or training execution."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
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
