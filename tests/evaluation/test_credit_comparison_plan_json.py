"""Synthetic comparison result serialization; no fit, replay or market access."""

import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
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


@pytest.mark.parametrize("arm_name", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"null",
        b"true",
        b"1",
        b'"x"',
        b"[" * 10000 + b"0" + b"]" * 10000,
        b'{"x":' * 10000 + b"0" + b"}" * 10000,
    ],
    ids=["array", "null", "bool", "int", "string", "deep-array", "deep-object"],
)
def test_comparison_rejects_malformed_replay_receipt(raw: bytes, arm_name: str) -> None:
    result = _result(b"{}")
    original = getattr(result, arm_name)
    arm = replace(
        original,
        actions=((0,),),
        step_digests=(sha256(raw).hexdigest(),),
        step_receipts=(raw,),
    )
    invalid = replace(result, **{arm_name: arm})
    for read in (invalid.payload, lambda: invalid.digest):
        with pytest.raises(ValueError, match="step receipt") as caught:
            read()
        if len(raw) > 10000:
            assert "recursion" in str(caught.value)
            assert isinstance(caught.value.__cause__, RecursionError)
        else:
            assert "JSON object" in str(caught.value)
            assert caught.value.__cause__ is None
    assert arm.actions == ((0,),)
    assert arm.step_receipts == (raw,)
    assert arm.step_digests == (sha256(raw).hexdigest(),)
    assert getattr(result, arm_name) is original
    valid_raw = b"{}"
    valid_arm = replace(
        arm,
        step_receipts=(valid_raw,),
        step_digests=(sha256(valid_raw).hexdigest(),),
    )
    valid = replace(result, **{arm_name: valid_arm})
    assert valid.digest == sha256(canonical_json_bytes(valid.payload())).hexdigest()


@pytest.mark.parametrize("arm_name", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"null",
        b"true",
        b"1",
        b'"x"',
        b"[" * 10000 + b"0" + b"]" * 10000,
        b'{"x":' * 10000 + b"0" + b"}" * 10000,
    ],
)
def test_comparison_rejects_malformed_terminal_state(raw: bytes, arm_name: str) -> None:
    result = _result(b"{}")
    arm = replace(
        getattr(result, arm_name),
        terminal_state_bytes=raw,
        terminal_state_digest=sha256(raw).hexdigest(),
    )
    invalid = replace(result, **{arm_name: arm})
    for read in (invalid.payload, lambda: invalid.digest):
        with pytest.raises(ValueError, match="terminal state") as caught:
            read()
        if len(raw) > 10000:
            assert "recursion" in str(caught.value)
            assert isinstance(caught.value.__cause__, RecursionError)
        else:
            assert "JSON object" in str(caught.value)
    assert arm.terminal_state_bytes == raw
    assert arm.terminal_state_digest == sha256(raw).hexdigest()


@pytest.mark.parametrize(
    "member,arm_name",
    [
        ("plan", "baseline"),
        ("terminal", "baseline"),
        ("terminal", "candidate"),
        ("receipt", "baseline"),
        ("receipt", "candidate"),
    ],
)
@pytest.mark.parametrize("shape", ["object", "array"])
def test_digest_classifies_real_canonical_recursion(
    member: str, arm_name: str, shape: str
) -> None:
    # Isolate the interpreter limit from pytest and prove decoding succeeds
    # before the real canonical serializer fails on the composed payload.
    script = """
import runpy
import sys
from dataclasses import replace
from hashlib import sha256

from trade_rl.artifacts.canonical import canonical_json_bytes

result = runpy.run_path("tests/evaluation/test_credit_comparison_plan_json.py")["_result"]
member, arm_name, shape = sys.argv[1:]
raw = (b'{"x":' * 300 + b"0" + b"}" * 300 if shape == "object"
       else b'{"x":' + b'[{"x":' * 200 + b"0" + b"}]" * 200 + b"}")
comparison = result(raw if member == "plan" else b"{}")
arm = getattr(comparison, arm_name)
if member == "terminal":
    arm = replace(arm, terminal_state_bytes=raw, terminal_state_digest=sha256(raw).hexdigest())
elif member == "receipt":
    arm = replace(arm, actions=((0,),), step_receipts=(raw,),
                  step_digests=(sha256(raw).hexdigest(),))
comparison = replace(comparison, **{arm_name: arm})
plan_bytes, plan_digest = comparison.plan_bytes, comparison.plan_digest
normal = result(b"{}")
expected = sha256(canonical_json_bytes(normal.payload())).hexdigest()
sys.setrecursionlimit(500)
assert normal.digest == expected
targets = (comparison,) if member == "plan" else (arm, comparison)
for target in targets:
    payload = target.payload()
    try:
        canonical_json_bytes(payload)
    except RecursionError:
        pass
    else:
        raise AssertionError("canonical recursion oracle did not reproduce")
    try:
        target.digest
    except ValueError as exc:
        assert "canonical JSON recursion limit" in str(exc), repr(exc)
        assert isinstance(exc.__cause__, RecursionError), repr(exc)
    else:
        raise AssertionError("recursive digest accepted")
assert comparison.plan_bytes == plan_bytes
assert comparison.plan_digest == plan_digest == sha256(plan_bytes).hexdigest()
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, member, arm_name, shape],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
