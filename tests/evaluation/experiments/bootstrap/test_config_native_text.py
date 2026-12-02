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


class _DictAlias(dict):
    pass


class _KeyAlias(str):
    pass


class _ListAlias(list):
    pass


class _TupleAlias(tuple):
    pass


@pytest.mark.parametrize("field", ["bootstrap config", "baseline"])
@pytest.mark.parametrize("kind", ["mapping", "key", "trap"])
def test_non_native_mapping_rejected(field, kind):
    payload = _valid_payload()
    raw = payload if field == "bootstrap config" else payload["baseline"]
    if kind == "mapping":
        raw = _DictAlias(raw)
    elif kind == "key":
        raw = {_KeyAlias(k): v for k, v in raw.items()}
    else:
        raw = _ClassTrap()
    if field == "baseline":
        payload["baseline"] = raw
        raw = payload
    with pytest.raises(ValueError, match=rf"{field} must be a JSON object"):
        _parse_config(raw)


@pytest.mark.parametrize(
    "field", ["symbols", "feature_timeframes", "allowed_factors", "ppo_seeds"]
)
@pytest.mark.parametrize("trap", [False, True])
def test_non_native_reader_array_rejected(field, trap):
    payload = _valid_payload()
    payload[field] = _ClassTrap() if trap else _ListAlias(payload[field])
    with pytest.raises(
        ValueError, match=rf"{field} must be an? (string|integer) array"
    ):
        _parse_config(payload)


@pytest.mark.parametrize("field", ["symbols", "feature_timeframes", "ppo_seeds"])
@pytest.mark.parametrize("trap", [False, True])
def test_non_native_constructor_tuple_rejected(field, trap):
    config = _parse_config(_valid_payload())
    value = _ClassTrap() if trap else _TupleAlias(getattr(config, field))
    with pytest.raises(
        ValueError, match=rf"{field} must be an? (string|integer) tuple"
    ):
        replace(config, **{field: value})


@pytest.mark.parametrize("field", ["symbols", "feature_timeframes"])
@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("kind", ["alias", "trap", "blank"])
def test_second_text_roster_member_validated(field, reader, kind):
    payload = _valid_payload()
    config = _parse_config(payload)
    values = list(payload[field])
    if kind == "alias":
        value = _SubstitutedText("different declared text")
        value.replacement = values[1]
    elif kind == "trap":
        value = _ClassTrap()
    else:
        value = " "
    values[1] = value
    with pytest.raises(ValueError, match=rf"{field} must be a non-empty string"):
        if reader:
            payload[field] = values
            _parse_config(payload)
        else:
            replace(config, **{field: tuple(values)})


def test_reader_whitespace_normalization_and_identity():
    payload = _valid_payload()
    config = _parse_config(payload)
    for field in ("research_question", "base_timeframe"):
        payload[field] = f"  {payload[field]}  "
    for field in ("symbols", "feature_timeframes", "allowed_factors"):
        payload[field] = [f"  {value}  " for value in payload[field]]
    parsed = _parse_config(payload)
    assert parsed.to_payload() == config.to_payload()
    assert parsed.digest == config.digest
