"""Synthetic comparison result serialization; no fit, replay or market access."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from typing import cast

import pytest

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.runs.credit_published import CreditComparisonResult
from trade_rl.strategies.rl.credit_replay import CreditPolicyReplay


def _result(raw: bytes) -> CreditComparisonResult:
    account = b"{}"
    arm = CreditPolicyReplay(
        environment_digest="a" * 64,
        actions=(),
        step_digests=(),
        step_receipts=(),
        total_reward=Fraction(0),
        final_equity_quote=Fraction(1),
        terminal_state_digest=sha256(account).hexdigest(),
        terminal_state_bytes=account,
        start_index=0,
        expected_end_index=0,
        end_index=0,
        settlement_complete=True,
    )
    return CreditComparisonResult(sha256(raw).hexdigest(), raw, arm, arm)


@pytest.mark.parametrize("raw", [b"[]", b"null", b"true", b"1", b'"x"'])
def test_comparison_plan_requires_object(raw: bytes) -> None:
    result = _result(raw)
    with pytest.raises(ValueError, match="comparison plan.*JSON object"):
        result.payload()
    with pytest.raises(ValueError, match="comparison plan.*JSON object"):
        result.digest
    assert result.plan_bytes == raw


@pytest.mark.parametrize(
    "raw",
    [b"[" * 10000 + b"0" + b"]" * 10000, b'{"x":' * 10000 + b"0" + b"}" * 10000],
    ids=["array", "object"],
)
def test_comparison_plan_decoder_recursion(raw: bytes) -> None:
    result = _result(raw)
    with pytest.raises(ValueError, match="comparison plan.*recursion") as caught:
        result.payload()
    assert isinstance(caught.value.__cause__, RecursionError)
    with pytest.raises(ValueError, match="comparison plan.*recursion"):
        result.digest
    assert result.plan_bytes == raw
    assert result.plan_digest == sha256(raw).hexdigest()


def test_valid_plan_payload_and_digest_are_stable() -> None:
    plan = {
        "schema": "published_credit_comparison_plan_v1",
        "arms": ["cash", "credit_ppo"],
    }
    raw = canonical_json_bytes(plan)
    result = _result(raw)
    payload = result.payload()
    digest = result.digest
    assert payload["plan"] == plan
    cast(dict[str, list[str]], payload["plan"])["arms"].append("extra")
    assert result.payload()["plan"] == plan
    assert result.digest == digest
    assert result.plan_bytes == raw
    assert result.plan_digest == sha256(raw).hexdigest()


@pytest.mark.parametrize("raw", [b"[]", b"[" * 10000 + b"0" + b"]" * 10000])
def test_comparison_rejects_malformed_replay_receipt(raw: bytes) -> None:
    result = _result(b"{}")
    for arm in ("baseline", "candidate"):
        invalid = replace(
            result, **{arm: replace(result.baseline, step_receipts=(raw,))}
        )
        with pytest.raises(ValueError, match="step receipt"):
            invalid.payload()
        with pytest.raises(ValueError, match="step receipt"):
            invalid.digest
