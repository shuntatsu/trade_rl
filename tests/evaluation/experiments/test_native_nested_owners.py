"""Native nested owners must be admitted before foreign class/serialization hooks."""

from dataclasses import asdict, fields, replace

import pytest

from tests.evaluation.experiments.bootstrap.test_config import _valid_payload, _write
from tests.evaluation.experiments.bootstrap.test_execution_economics_config import (
    _v2_payload,
)
from tests.evaluation.experiments.bootstrap.test_research_context_config import (
    _v4_payload,
)
from tests.evaluation.experiments.test_research_context import _context, _study_v3
from tests.evaluation.experiments.test_resolved_run_schema_identity import _config
from trade_rl.evaluation.experiments.bootstrap.config import (
    load_canonical_m2_bootstrap_config,
)
from trade_rl.evaluation.experiments.errors import ContractViolationError
from trade_rl.evaluation.runs.config import parse_candidate_run_config
from trade_rl.risk import PreTradeRiskConfig


class _ForwardingProxy:
    def __init__(self, native):
        self.native = native

    @property
    def __class__(self):
        return type(self.native)

    def __getattr__(self, name):
        return getattr(self.native, name)


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before native owner admission")


def _subclass(native):
    kind = type("Foreign" + type(native).__name__, (type(native),), {})
    return kind(**{item.name: getattr(native, item.name) for item in fields(native)})


def _owner(tmp_path, kind):
    if kind == "bootstrap-baseline":
        config = load_canonical_m2_bootstrap_config(_write(tmp_path, _valid_payload()))
        return (
            config,
            "baseline",
            config.baseline,
            ValueError,
            "baseline must be a CandidateRunConfig",
        )
    if kind == "bootstrap-economics":
        config = load_canonical_m2_bootstrap_config(_write(tmp_path, _v2_payload()))
        return (
            config,
            "execution_economics",
            config.execution_economics,
            ValueError,
            "execution_economics must be an ExecutionEconomicsProfile",
        )
    if kind == "bootstrap-context":
        config = load_canonical_m2_bootstrap_config(_write(tmp_path, _v4_payload()))
        return (
            config,
            "research_context",
            config.research_context,
            ValueError,
            "v4 bootstrap config requires research_context",
        )
    if kind == "study-context":
        context = _context()
        return (
            _study_v3(context),
            "research_context",
            context,
            ContractViolationError,
            "controlled_study_plan_v3 requires research_context",
        )
    risk = PreTradeRiskConfig()
    if kind == "requested-risk":
        config = load_canonical_m2_bootstrap_config(
            _write(tmp_path, _valid_payload())
        ).baseline
        return (
            replace(config, pretrade_risk_config=risk),
            "pretrade_risk_config",
            risk,
            ValueError,
            "pretrade_risk_config must be a PreTradeRiskConfig or null",
        )
    return (
        replace(_config(7), pretrade_risk_config=risk),
        "pretrade_risk_config",
        risk,
        ContractViolationError,
        "pretrade_risk_config must be a PreTradeRiskConfig or null",
    )


_OWNERS = (
    "bootstrap-baseline",
    "bootstrap-economics",
    "bootstrap-context",
    "study-context",
    "requested-risk",
    "resolved-risk",
)


@pytest.mark.parametrize("owner", _OWNERS)
@pytest.mark.parametrize("kind", ["proxy", "trap", "subclass"])
def test_nested_owner_requires_exact_type(tmp_path, owner, kind):
    config, field, native, error, message = _owner(tmp_path, owner)
    value = {
        "proxy": lambda: _ForwardingProxy(native),
        "trap": _ClassTrap,
        "subclass": lambda: _subclass(native),
    }[kind]()
    with pytest.raises(error, match=f"^{message}$"):
        replace(config, **{field: value})


@pytest.mark.parametrize("owner", _OWNERS)
def test_native_nested_owner_retains_payload(tmp_path, owner):
    config, field, native, _, _ = _owner(tmp_path, owner)
    restored = replace(config, **{field: native})
    assert getattr(restored, field) is native
    if owner == "requested-risk":
        assert restored.to_json_payload() == config.to_json_payload()
    else:
        assert restored.to_payload() == config.to_payload()
        assert restored.digest == config.digest


@pytest.mark.parametrize("kind", ["proxy", "trap"])
@pytest.mark.parametrize("boundary", ["constructor", "parser", "risk-override"])
def test_requested_run_boolean_boundaries(tmp_path, kind, boundary):
    native = load_canonical_m2_bootstrap_config(
        _write(tmp_path, _valid_payload())
    ).baseline
    value = _ForwardingProxy(False) if kind == "proxy" else _ClassTrap()
    if boundary == "constructor":
        with pytest.raises(
            ValueError, match="^ppo_settle_terminal_position must be boolean$"
        ):
            replace(native, ppo_settle_terminal_position=value)
    elif boundary == "parser":
        payload = native.to_json_payload()
        payload["ppo_settle_terminal_position"] = value
        with pytest.raises(
            ValueError, match="^ppo_settle_terminal_position must be boolean$"
        ):
            parse_candidate_run_config(payload)
    else:
        payload = native.to_json_payload()
        risk = asdict(PreTradeRiskConfig())
        risk["emergency_turnover_override"] = value
        payload["pretrade_risk_config"] = risk
        with pytest.raises(
            ValueError,
            match="^pretrade_risk_config.emergency_turnover_override must be boolean$",
        ):
            parse_candidate_run_config(payload)


@pytest.mark.parametrize("value", [False, True])
def test_requested_run_keeps_native_boolean(tmp_path, value):
    native = load_canonical_m2_bootstrap_config(
        _write(tmp_path, _valid_payload())
    ).baseline
    risk = PreTradeRiskConfig(emergency_turnover_override=value)
    config = replace(
        native, ppo_settle_terminal_position=value, pretrade_risk_config=risk
    )
    decoded = parse_candidate_run_config(config.to_json_payload())
    assert decoded.ppo_settle_terminal_position is value
    assert decoded.pretrade_risk_config.emergency_turnover_override is value
    assert decoded.to_json_payload() == config.to_json_payload()
