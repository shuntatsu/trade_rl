"""Reject numeric conversion hooks at immutable Run contract boundaries."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from tests.evaluation.experiments.test_resolved_run_schema_identity import _config
from trade_rl.evaluation.experiments.codec import _as_int, _resolved_from_payload
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)
from trade_rl.risk import PreTradeRiskConfig


class _FloatAlias(float):
    def __float__(self):
        return 0.001 if self == -2.0 else 0.5


class _IntTrap(int):
    def __float__(self):
        raise AssertionError("conversion before numeric admission")


@pytest.mark.parametrize(
    "field",
    [
        "rule_entry_threshold",
        "rule_exit_threshold",
        "forecast_entry_threshold",
        "forecast_exit_threshold",
        "gross_budget",
        "initial_capital",
        "forecast_switch_cost",
    ],
)
@pytest.mark.parametrize("value", [_FloatAlias(-1.0), _IntTrap(-1)])
@pytest.mark.parametrize("reader", [False, True])
def test_reject_non_native_run_number(field, value, reader):
    config = _config(7)
    if type(value) is _FloatAlias and field.endswith("exit_threshold"):
        value = _FloatAlias(-2.0)
    if reader:
        payload = config.to_payload()
        payload[field] = value
        with pytest.raises(ArtifactIntegrityError, match=field):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(ContractViolationError, match=field):
            replace(config, **{field: value})


@pytest.mark.parametrize(
    "version, expected",
    (
        (1, "6dca80936d9a1f625c5bd497d3c48fbc6ccb5daea5b7b243f0d0f478d6bb51b7"),
        (2, "2fdf37c0336ac4f6a6a43da49b31c131f9dea4f18d7a4bbb1e792b2e5e999cad"),
        (3, "37a9781eb293937e59afaee36bdc95d02f62506e66f28cf4ee8a69e5a8b906a2"),
        (4, "fd95d044bc8021be50c763654738a07be89e8a7e872c3b9588683f64abfe9c6e"),
        (5, "e9245d2da4ad9a0874750833f7bee7473cc7698a4c2750f43a702d6b44c08a30"),
        (6, "a8c9f3734a94c8205d05414aea8c677395b63720eabb4dd69b0c9fb8127d05ac"),
        (7, "e925a8dcef5387a918ef98a05c4f7c4fc423079b3ae11ad27693cd50a980e958"),
    ),
)
def test_native_run_numeric_wire_identity(version, expected):
    config = replace(_config(version), initial_capital=1000, gross_budget=1)
    payload = config.to_payload()
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode()
    restored = _resolved_from_payload(json.loads(encoded), field="config")
    assert type(restored.gross_budget) is float
    assert type(restored.initial_capital) is float
    assert restored.to_payload() == payload
    assert (
        restored.digest
        == config.digest
        == hashlib.sha256(encoded).hexdigest()
        == expected
    )


@pytest.mark.parametrize(
    "value", [True, None, "0.5", float("nan"), float("inf"), -float("inf"), 10**400]
)
@pytest.mark.parametrize("reader", [False, True])
def test_native_number_rejection_preserved(value, reader):
    config = _config(7)
    if reader:
        payload = config.to_payload()
        payload["gross_budget"] = value
        with pytest.raises(ArtifactIntegrityError, match="gross_budget"):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(ContractViolationError, match="gross_budget"):
            replace(config, gross_budget=value)


class _PositiveFloatTrap(float):
    def __float__(self):
        raise AssertionError("conversion before numeric admission")


_RISK_NUMBERS = (
    ("max_gross", 1),
    ("max_abs_weight", 1),
    ("max_turnover", 1),
    ("drawdown_start", 0),
    ("drawdown_stop", 1),
    ("fail_closed_tolerance", 0),
)


@pytest.mark.parametrize("field, native", _RISK_NUMBERS)
@pytest.mark.parametrize(
    "convert", [bool, _IntTrap, _PositiveFloatTrap, np.float64, np.int64]
)
def test_pretrade_numeric_owner_rejects_non_native_before_hooks(field, native, convert):
    with pytest.raises(ValueError, match=field):
        PreTradeRiskConfig(**{field: convert(native)})


@pytest.mark.parametrize("version", [5, 6, 7])
@pytest.mark.parametrize("field, native", _RISK_NUMBERS)
@pytest.mark.parametrize("convert", [int, float])
def test_nested_risk_wire_identity(version, field, native, convert):
    risk = PreTradeRiskConfig(**{field: convert(native)})
    config = replace(_config(version), pretrade_risk_config=risk)
    payload = config.to_payload()
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode()
    restored = _resolved_from_payload(json.loads(encoded), field="config")
    assert restored.pretrade_risk_config is not None
    assert type(getattr(restored.pretrade_risk_config, field)) is convert
    assert restored.digest == config.digest == hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize("version", [5, 6, 7])
@pytest.mark.parametrize("field, native", _RISK_NUMBERS)
@pytest.mark.parametrize(
    "convert", [bool, _IntTrap, _PositiveFloatTrap, np.float64, np.int64]
)
def test_nested_risk_reader_rejects_non_native(version, field, native, convert):
    config = replace(_config(version), pretrade_risk_config=PreTradeRiskConfig())
    payload = config.to_payload()
    payload["pretrade_risk_config"][field] = convert(native)
    with pytest.raises(ArtifactIntegrityError, match="pretrade_risk_config"):
        _resolved_from_payload(payload, field="config")


@pytest.mark.parametrize("version", range(1, 8))
@pytest.mark.parametrize(
    "value", [_PositiveFloatTrap(0.5), _IntTrap(1), np.float64(0.5), np.int64(1)]
)
@pytest.mark.parametrize("reader", [False, True])
def test_all_run_versions_reject_in_range_non_native_number(version, value, reader):
    config = _config(version)
    if reader:
        payload = config.to_payload()
        payload["gross_budget"] = value
        with pytest.raises(ArtifactIntegrityError, match="gross_budget"):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(ContractViolationError, match="gross_budget"):
            replace(config, gross_budget=value)


@pytest.mark.parametrize("value", [_IntTrap(1), True, np.int64(1), 1.0])
def test_integer_codec_rejects_non_native_at_admission(value):
    with pytest.raises(ArtifactIntegrityError, match="integer_field"):
        _as_int(value, field="integer_field")


@pytest.mark.parametrize("version", range(1, 8))
@pytest.mark.parametrize(
    "field",
    [
        "signal_index",
        "feature_indices",
        "fit_symbol_indices",
        "ppo_seed",
        "ppo_total_timesteps",
    ],
)
def test_run_integer_reader_rejects_subclasses_at_named_boundary(version, field):
    payload = _config(version).to_payload()
    if isinstance(payload[field], list):
        payload[field] = [_IntTrap(payload[field][0])]
    else:
        payload[field] = _IntTrap(payload[field])
    with pytest.raises(ArtifactIntegrityError, match=field):
        _resolved_from_payload(payload, field="config")


@pytest.mark.parametrize(
    "field",
    [
        "max_gross",
        "max_abs_weight",
        "max_turnover",
        "drawdown_start",
        "drawdown_stop",
        "fail_closed_tolerance",
    ],
)
@pytest.mark.parametrize("value", [_FloatAlias(-1.0), _IntTrap(-1)])
def test_nested_pretrade_risk_reader_rejects_numeric_hooks(field, value):
    # Exercise the full Run codec, not just its primitive float helper.
    config = replace(_config(7), pretrade_risk_config=PreTradeRiskConfig())
    payload = config.to_payload()
    payload["pretrade_risk_config"][field] = value
    with pytest.raises(
        ArtifactIntegrityError, match="config.pretrade_risk_config is invalid"
    ) as caught:
        _resolved_from_payload(payload, field="config")
    assert isinstance(caught.value.__cause__, ArtifactIntegrityError)
    assert str(caught.value.__cause__) == (
        f"config.pretrade_risk_config.{field} must be numeric"
    )


@pytest.mark.parametrize("version", [5, 6, 7])
@pytest.mark.parametrize("max_turnover", [None, 1.0])
def test_native_pretrade_risk_reader_preserves_payload(version, max_turnover):
    config = replace(
        _config(version),
        pretrade_risk_config=PreTradeRiskConfig(max_turnover=max_turnover),
    )
    payload = config.to_payload()
    restored = _resolved_from_payload(
        json.loads(json.dumps(payload, allow_nan=False)), field="config"
    )
    assert restored.to_payload() == payload
    assert restored.digest == config.digest


class _BoolClassAlias:
    @property
    def __class__(self):
        return bool

    def __bool__(self):
        raise AssertionError("truth hook before native boolean admission")


class _BoolClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before native boolean admission")


@pytest.mark.parametrize("kind", ["alias", "trap", "int", "none"])
@pytest.mark.parametrize("reader", [False, True])
def test_emergency_turnover_override_requires_native_boolean(kind, reader):
    value = {
        "alias": _BoolClassAlias,
        "trap": _BoolClassTrap,
        "int": lambda: 1,
        "none": lambda: None,
    }[kind]()
    if reader:
        config = replace(_config(7), pretrade_risk_config=PreTradeRiskConfig())
        payload = config.to_payload()
        payload["pretrade_risk_config"]["emergency_turnover_override"] = value
        with pytest.raises(ArtifactIntegrityError, match="emergency_turnover_override"):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(ValueError, match="emergency_turnover_override"):
            replace(PreTradeRiskConfig(), emergency_turnover_override=value)


@pytest.mark.parametrize("value", [True, False])
def test_native_emergency_turnover_override_roundtrip(value):
    config = replace(
        _config(7),
        pretrade_risk_config=PreTradeRiskConfig(emergency_turnover_override=value),
    )
    restored = _resolved_from_payload(config.to_payload(), field="config")
    assert restored.pretrade_risk_config.emergency_turnover_override is value
    assert restored.digest == config.digest


class _NumericComparisonTrap(float):
    def _trap(self, other):
        raise AssertionError("comparison before native numeric admission")

    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = _trap

    def __float__(self):
        raise AssertionError("conversion before native numeric admission")


class _NumericClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before native numeric admission")


@pytest.mark.parametrize(
    "field, native",
    [
        ("rule_entry_threshold", 0.1),
        ("rule_exit_threshold", 0.02),
        ("forecast_entry_threshold", 0.01),
        ("forecast_exit_threshold", 0.002),
        ("gross_budget", 0.5),
        ("initial_capital", 1000.0),
        ("forecast_switch_cost", 0.01),
    ],
)
@pytest.mark.parametrize("kind", ["float", "comparison", "class", "numpy"])
@pytest.mark.parametrize("reader", [False, True])
def test_run_rejects_valid_range_non_native_before_hooks(field, native, kind, reader):
    config = _config(7)
    value = {
        "float": lambda: _PositiveFloatTrap(native),
        "comparison": lambda: _NumericComparisonTrap(native),
        "class": _NumericClassTrap,
        "numpy": lambda: np.float64(native),
    }[kind]()
    if reader:
        payload = config.to_payload()
        payload[field] = value
        with pytest.raises(ArtifactIntegrityError, match=field):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(ContractViolationError, match=field):
            replace(config, **{field: value})


@pytest.mark.parametrize("field, native", _RISK_NUMBERS)
@pytest.mark.parametrize("kind", ["comparison", "class"])
@pytest.mark.parametrize("reader", [False, True])
def test_risk_rejects_comparison_or_class_hook_before_admission(
    field, native, kind, reader
):
    value = (
        _NumericComparisonTrap(native) if kind == "comparison" else _NumericClassTrap()
    )
    if reader:
        config = replace(_config(7), pretrade_risk_config=PreTradeRiskConfig())
        payload = config.to_payload()
        payload["pretrade_risk_config"][field] = value
        with pytest.raises(ArtifactIntegrityError, match="pretrade_risk_config"):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(ValueError, match=field):
            replace(PreTradeRiskConfig(), **{field: value})


@pytest.mark.parametrize("version", [5, 6, 7])
@pytest.mark.parametrize("field, native", _RISK_NUMBERS)
@pytest.mark.parametrize(
    "value",
    [10**400, -(10**400), float("inf"), float("-inf"), float("nan")],
    ids=["overflow-positive", "overflow-negative", "inf", "negative-inf", "nan"],
)
def test_nested_risk_reader_rejects_unrepresentable_number(
    version, field, native, value
):
    # Preserve raw JSON number kind in the codec, but validate finiteness at
    # the shared PreTradeRiskConfig owner before publishing any config.
    config = replace(_config(version), pretrade_risk_config=PreTradeRiskConfig())
    payload = config.to_payload()
    payload["pretrade_risk_config"][field] = value
    with pytest.raises(
        ArtifactIntegrityError, match="config.pretrade_risk_config is invalid"
    ) as caught:
        _resolved_from_payload(payload, field="config")
    assert isinstance(caught.value.__cause__, ValueError)
    assert str(caught.value.__cause__) == f"{field} must be finite"
