"""Requested Run admission must precede foreign scalar conversion/comparison hooks."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from tests.evaluation.test_candidate_run_config import raw_config
from trade_rl.evaluation.runs.config import parse_candidate_run_config
from trade_rl.risk import PreTradeRiskConfig


class _FloatTrap(float):
    def __float__(self):
        raise AssertionError("conversion before native number admission")


class _ExitAlias(float):
    def __float__(self):
        return 0.001


class _IntTrap(int):
    def trap(self, other):
        raise AssertionError("comparison before native integer admission")

    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = trap


class _SeedAlias(int):
    def __lt__(self, other):
        return False


class _TextTrap(str):
    def __bool__(self):
        raise AssertionError("truthiness before native text admission")

    def __hash__(self):
        raise AssertionError("hash before native text admission")


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before native scalar admission")


class _RosterTrap(tuple):
    def __bool__(self):
        raise AssertionError("truthiness before native tuple admission")


class _ListTrap(list):
    def __bool__(self):
        raise AssertionError("truthiness before native list admission")


@pytest.mark.parametrize(
    "field,native",
    [
        ("rule_entry_threshold", 0.1),
        ("rule_exit_threshold", 0.02),
        ("forecast_entry_threshold", 0.01),
        ("forecast_exit_threshold", 0.002),
        ("forecast_switch_cost", 0.01),
        ("gross_budget", 0.5),
        ("initial_capital", 1000.0),
    ],
)
@pytest.mark.parametrize("kind", ["float", "int", "class", "numpy"])
@pytest.mark.parametrize("reader", [False, True])
def test_candidate_number_rejected_before_hooks(field, native, kind, reader):
    value = {
        "float": lambda: _FloatTrap(native),
        "int": lambda: _IntTrap(1),
        "class": _ClassTrap,
        "numpy": lambda: np.float64(native),
    }[kind]()
    raw = raw_config()
    with pytest.raises(ValueError, match=field):
        if reader:
            raw[field] = value
            parse_candidate_run_config(raw)
        else:
            replace(parse_candidate_run_config(raw), **{field: value})


@pytest.mark.parametrize(
    "field,native",
    [
        ("ppo_total_timesteps", 256),
        ("ppo_seed", 7),
        ("ppo_minimum_hold_bars", 0),
        ("ppo_rollout_steps_per_env", 8),
    ],
)
@pytest.mark.parametrize("kind", ["int", "class"])
@pytest.mark.parametrize("reader", [False, True])
def test_candidate_integer_rejected_before_hooks(field, native, kind, reader):
    value = _IntTrap(native) if kind == "int" else _ClassTrap()
    raw = raw_config()
    if field == "ppo_rollout_steps_per_env":
        raw.update(ppo_training_layout="interleaved", ppo_rollout_steps_per_env=8)
    with pytest.raises(ValueError, match=field):
        if reader:
            raw[field] = value
            parse_candidate_run_config(raw)
        else:
            replace(parse_candidate_run_config(raw), **{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "signal_name",
        "feature_names",
        "fit_symbol_names",
        "ppo_training_layout",
        "ppo_observation_schema",
    ],
)
@pytest.mark.parametrize("kind", ["str", "class"])
@pytest.mark.parametrize("reader", [False, True])
def test_candidate_text_rejected_before_hooks(field, kind, reader):
    raw = raw_config()
    config = parse_candidate_run_config(raw)
    native = getattr(config, field)
    value = (
        _ClassTrap()
        if kind == "class"
        else _TextTrap(native[0] if type(native) is tuple else native)
    )
    with pytest.raises(
        ValueError,
        match=field if field != "ppo_observation_schema" else "observation schema",
    ):
        if type(native) is tuple:
            value = [value] if reader else (value,)
        if reader:
            raw[field] = value
            parse_candidate_run_config(raw)
        else:
            replace(config, **{field: value})


@pytest.mark.parametrize("field", ["feature_names", "fit_symbol_names"])
@pytest.mark.parametrize("reader", [False, True])
def test_candidate_roster_rejected_before_hooks(field, reader):
    raw = raw_config()
    config = parse_candidate_run_config(raw)
    with pytest.raises(ValueError, match=field):
        if reader:
            raw[field] = _ListTrap(raw[field])
            parse_candidate_run_config(raw)
        else:
            replace(config, **{field: _RosterTrap(getattr(config, field))})


@pytest.mark.parametrize(
    "field,value",
    [("rule_exit_threshold", _ExitAlias(-1.0)), ("ppo_seed", _SeedAlias(-1))],
)
def test_candidate_cannot_freeze_nonreloadable_negative_values(field, value):
    config = parse_candidate_run_config(raw_config())
    with pytest.raises(ValueError, match=field):
        replace(config, **{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "max_gross",
        "max_turnover",
        "drawdown_start",
        "drawdown_stop",
        "max_abs_weight",
        "fail_closed_tolerance",
    ],
)
def test_candidate_nested_risk_parser_rejects_class_hook(field):
    raw = raw_config()
    risk = asdict(PreTradeRiskConfig())
    risk[field] = _ClassTrap()
    raw["pretrade_risk_config"] = risk
    with pytest.raises(ValueError, match=f"pretrade_risk_config.{field}"):
        parse_candidate_run_config(raw)


def test_candidate_native_values_keep_requested_json_contract():
    config = parse_candidate_run_config(raw_config())
    native = replace(
        config,
        rule_entry_threshold=1,
        ppo_seed=0,
        feature_names=list(config.feature_names),
    )
    assert type(native.rule_entry_threshold) is int
    assert type(native.feature_names) is tuple
    raw = native.to_json_payload()
    assert raw["rule_entry_threshold"] == 1
    assert raw["ppo_seed"] == 0
    assert (
        parse_candidate_run_config(
            json.loads(json.dumps(config.to_json_payload()))
        ).to_json_payload()
        == config.to_json_payload()
    )
