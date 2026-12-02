"""Bootstrap text admission must precede caller-defined normalization."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from tests.evaluation.experiments.bootstrap.test_config import _valid_payload
from trade_rl.evaluation.experiments.bootstrap.config import _parse_config


class _SubstitutedText(str):
    def strip(self, chars=None):
        return self.replacement


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("type hook ran before text admission")


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("research_question", "Substituted question"),
        ("base_timeframe", "1h"),
        ("symbols", "BTCUSDT"),
        ("feature_timeframes", "4h"),
    ],
)
@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("trap", [False, True])
def test_non_native_text_rejected_before_normalization(
    field, replacement, reader, trap
):
    payload = _valid_payload()
    config = _parse_config(payload)
    if trap:
        value = _ClassTrap()
    else:
        value = _SubstitutedText("different declared text")
        value.replacement = replacement
    if field == "symbols":
        value = [value, "ETHUSDT"] if reader else (value, "ETHUSDT")
    elif field == "feature_timeframes":
        value = [value, "1d"] if reader else (value, "1d")
    with pytest.raises(ValueError, match=rf"{field} must be a non-empty string"):
        if reader:
            payload[field] = value
            _parse_config(payload)
        else:
            replace(config, **{field: value})


def test_native_text_normalization_and_identity():
    payload = _valid_payload()
    config = _parse_config(payload)
    padded = replace(
        config,
        research_question=f"  {config.research_question} ",
        base_timeframe=" 1h ",
        symbols=(" BTCUSDT ", " ETHUSDT "),
        feature_timeframes=(" 4h ", " 1d "),
    )
    encoded = json.dumps(
        config.to_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert padded.to_payload() == config.to_payload()
    assert padded.digest == _parse_config(json.loads(encoded)).digest
    assert padded.digest == sha256(encoded).hexdigest()
