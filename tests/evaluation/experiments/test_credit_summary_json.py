"""Software-only checks of the public Credit Study outcome summary reader."""

from hashlib import sha256

import pytest

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.experiments.credit_study import CreditStudyOutcome


@pytest.mark.parametrize("raw", [b"[]", b"null", b"true", b"123", b'"text"'])
def test_summary_rejects_non_object_json(raw: bytes) -> None:
    with pytest.raises(ValueError, match="summary must be a JSON object"):
        CreditStudyOutcome(raw).summary


@pytest.mark.parametrize("opener, closer", [(b"[", b"]"), (b'{"x":', b"}")])
def test_summary_classifies_decoder_recursion(opener: bytes, closer: bytes) -> None:
    raw = opener * 10_000 + b"0" + closer * 10_000
    result = CreditStudyOutcome(raw)
    with pytest.raises(ValueError, match="summary exceeds JSON recursion limit") as err:
        result.summary
    assert isinstance(err.value.__cause__, RecursionError)
    assert result.summary_bytes == raw
    assert result.summary_digest == sha256(raw).hexdigest()


def test_summary_returns_fresh_object_and_preserves_bytes_and_digest() -> None:
    payload = {
        "schema": "local_credit_seed_study_summary_v1",
        "results": [],
        "final_evaluation_authorized": False,
    }
    raw = canonical_json_bytes(payload)
    result = CreditStudyOutcome(raw)
    assert result.summary == payload
    result.summary["results"].append("mutated")
    assert result.summary == payload
    assert result.summary_bytes == raw
    assert result.summary_digest == sha256(raw).hexdigest()


def test_summary_digest_is_raw_identity_not_admission() -> None:
    canonical = canonical_json_bytes({"schema": "synthetic", "results": []})
    raw = b" " + canonical + b"\n"
    outcome = CreditStudyOutcome(raw)
    assert outcome.summary == CreditStudyOutcome(canonical).summary
    assert outcome.summary_bytes == raw
    assert outcome.summary_digest == sha256(raw).hexdigest()
    assert outcome.summary_digest != CreditStudyOutcome(canonical).summary_digest


@pytest.mark.parametrize(
    "raw", [b'{"x":', b'{"x":"\xff"}', b'{"x":NaN}', b'{"x":Infinity}']
)
def test_summary_rejects_invalid_wire_json_but_retains_raw_identity(raw):
    outcome = CreditStudyOutcome(raw)
    with pytest.raises(ValueError):
        outcome.summary
    assert outcome.summary_bytes == raw
    assert outcome.summary_digest == sha256(raw).hexdigest()
