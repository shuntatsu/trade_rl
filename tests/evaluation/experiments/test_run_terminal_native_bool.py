"""Synthetic native boolean admission and identity for duration-enabled Runs."""

import hashlib
import json
from dataclasses import replace

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config
from trade_rl.evaluation.experiments.codec import _resolved_from_payload
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)
from trade_rl.strategies.rl.intent import (
    PPO_GLOBAL_FEATURE_NAMES,
    PPO_OBSERVATION_SCHEMA,
)


class _BoolProxy:
    @property
    def __class__(self):
        return bool


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook executed before native boolean admission")


def _config(version):
    return replace(
        resolved_config(),
        schema_version=f"resolved_run_config_v{version}",
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
    )


@pytest.mark.parametrize("version", range(4, 8))
@pytest.mark.parametrize("factory", [_BoolProxy, _ClassTrap])
@pytest.mark.parametrize("reader", [False, True])
def test_terminal_settlement_rejects_foreign_object(version, factory, reader):
    config = _config(version)
    value = factory()
    if reader:
        payload = config.to_payload()
        payload["ppo_settle_terminal_position"] = value
        with pytest.raises(
            ArtifactIntegrityError, match="ppo_settle_terminal_position"
        ):
            _resolved_from_payload(payload, field="config")
    else:
        with pytest.raises(
            ContractViolationError, match="ppo_settle_terminal_position"
        ):
            replace(config, ppo_settle_terminal_position=value)


@pytest.mark.parametrize("version", range(4, 8))
@pytest.mark.parametrize("value", [False, True])
def test_native_terminal_settlement_identity(version, value):
    config = replace(_config(version), ppo_settle_terminal_position=value)
    payload = config.to_payload()
    assert payload["ppo_settle_terminal_position"] is value
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert config.digest == hashlib.sha256(encoded).hexdigest()
    assert _resolved_from_payload(json.loads(encoded), field="config") == config
