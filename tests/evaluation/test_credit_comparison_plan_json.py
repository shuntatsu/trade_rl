"""Synthetic comparison result serialization; no fit or real market access."""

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


def _synthetic_multistep_result(root: Path) -> CreditComparisonResult:
    # Actual published synthetic Dataset and native replay receipts. The
    # deterministic candidate is a test actor, not a trained PPO bundle.
    from tests.evaluation.test_credit_published_comparison import _plan, _publish
    from tests.simulation.test_credit_event import DAY
    from trade_rl.evaluation.runs.credit_published import build_published_credit_env
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    train, limits = _publish(root / "train")
    evaluation, _ = _publish(root / "eval", shift=10 * DAY)
    plan = _plan(train, evaluation, limits, "a" * 64, features=False)
    env = build_published_credit_env(
        plan.evaluation,
        limits=plan.limits,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
    )
    baseline = replay_credit_actor(env, lambda _: env.flat_action, require_settled=True)
    candidate = replace(
        replay_credit_actor(env, lambda _: [3, 0], require_settled=True),
        manifest_digest=plan.bundle_digest,
    )
    for arm in (baseline, candidate):
        assert arm.comparable
        assert len(arm.actions) == len(arm.step_digests) == len(arm.step_receipts) >= 2
        assert arm.step_digests == tuple(
            sha256(raw).hexdigest() for raw in arm.step_receipts
        )
    assert baseline.environment_digest == candidate.environment_digest
    assert baseline.actions != candidate.actions
    assert baseline.step_digests != candidate.step_digests
    assert len(baseline.actions) == len(candidate.actions)
    assert baseline.start_index == candidate.start_index
    assert baseline.expected_end_index == candidate.expected_end_index
    result = CreditComparisonResult(
        plan.digest, canonical_json_bytes(plan.payload()), baseline, candidate
    )
    assert result.plan_digest == sha256(result.plan_bytes).hexdigest()
    assert result.digest == sha256(canonical_json_bytes(result.payload())).hexdigest()
    return result


@pytest.fixture(scope="module")
def multistep_result(tmp_path_factory):
    return _synthetic_multistep_result(tmp_path_factory.mktemp("credit-json-oracle"))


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


def test_multistep_payload_returns_independent_arm_receipts(multistep_result):
    first = multistep_result.payload()
    original_digest = multistep_result.digest
    changed = multistep_result.payload()
    for arm in ("baseline", "candidate"):
        changed[arm]["actions"][0].append(999)
        changed[arm]["step_receipts"][0]["reward"] = "999"
        changed[arm]["terminal_state"]["schema"] = "mutated"
    assert multistep_result.payload() == first
    assert multistep_result.digest == original_digest


@pytest.mark.parametrize("position", ["first", "last"])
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
def test_comparison_rejects_malformed_replay_receipt(
    raw: bytes, arm_name: str, position: str, multistep_result: CreditComparisonResult
) -> None:
    result = multistep_result
    original = getattr(result, arm_name)
    index = 0 if position == "first" else len(original.actions) - 1
    receipts = list(original.step_receipts)
    digests = list(original.step_digests)
    receipts[index] = raw
    digests[index] = sha256(raw).hexdigest()
    arm = replace(original, step_digests=tuple(digests), step_receipts=tuple(receipts))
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
    assert arm.actions == original.actions
    assert arm.step_receipts[index] == raw
    assert arm.step_digests[index] == sha256(raw).hexdigest()
    assert getattr(result, arm_name) is original
    assert result.digest == sha256(canonical_json_bytes(result.payload())).hexdigest()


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
def test_comparison_rejects_malformed_terminal_state(
    raw: bytes, arm_name: str, multistep_result: CreditComparisonResult
) -> None:
    result = multistep_result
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
    "member,arm_name,position",
    [
        ("plan", "baseline", "first"),
        ("terminal", "baseline", "first"),
        ("terminal", "candidate", "first"),
        ("receipt", "baseline", "first"),
        ("receipt", "baseline", "last"),
        ("receipt", "candidate", "first"),
        ("receipt", "candidate", "last"),
    ],
)
@pytest.mark.parametrize("shape", ["object", "array"])
def test_digest_classifies_real_canonical_recursion(
    member: str, arm_name: str, position: str, shape: str
) -> None:
    # Isolate the interpreter limit from pytest and prove decoding succeeds
    # before the real canonical serializer fails on the composed payload.
    script = """
import runpy
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path.cwd()))
from trade_rl.artifacts.canonical import canonical_json_bytes

make = runpy.run_path("tests/evaluation/test_credit_comparison_plan_json.py")["_synthetic_multistep_result"]
member, arm_name, position, shape = sys.argv[1:]
raw = (b'{"x":' * 300 + b"0" + b"}" * 300 if shape == "object"
       else b'{"x":' + b'[{"x":' * 200 + b"0" + b"}]" * 200 + b"}")
with TemporaryDirectory() as directory:
    normal = make(Path(directory))
comparison = replace(normal, plan_bytes=raw, plan_digest=sha256(raw).hexdigest()) if member == "plan" else normal
arm = getattr(comparison, arm_name)
if member == "terminal":
    arm = replace(arm, terminal_state_bytes=raw, terminal_state_digest=sha256(raw).hexdigest())
elif member == "receipt":
    index = 0 if position == "first" else len(arm.actions) - 1
    receipts, digests = list(arm.step_receipts), list(arm.step_digests)
    receipts[index], digests[index] = raw, sha256(raw).hexdigest()
    arm = replace(arm, step_receipts=tuple(receipts), step_digests=tuple(digests))
comparison = replace(comparison, **{arm_name: arm})
plan_bytes, plan_digest = comparison.plan_bytes, comparison.plan_digest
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
        [sys.executable, "-c", script, member, arm_name, position, shape],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
