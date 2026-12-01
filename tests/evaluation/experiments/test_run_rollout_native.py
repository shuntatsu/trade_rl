"""Synthetic admission oracle for the persisted interleaved rollout count."""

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


class _FalseNonpositive(int):
    def __le__(self, other):
        return False


class _ComparisonTrap(int):
    def __le__(self, other):
        raise AssertionError("comparison before native integer admission")


def _run(version: int, steps: int):
    return replace(
        resolved_config(),
        schema_version=f"resolved_run_config_v{version}",
        ppo_observation_schema=PPO_OBSERVATION_SCHEMA,
        ppo_global_feature_names=PPO_GLOBAL_FEATURE_NAMES,
        ppo_training_layout="interleaved",
        ppo_rollout_steps_per_env=steps,
    )


@pytest.mark.parametrize("version", range(3, 8))
@pytest.mark.parametrize("steps", [_FalseNonpositive(-1), _ComparisonTrap(8)])
def test_interleaved_rollout_rejects_integer_subclass(version, steps):
    with pytest.raises(ContractViolationError, match="interleaved PPO layout"):
        _run(version, steps)


@pytest.mark.parametrize("version", range(3, 8))
def test_native_interleaved_rollout_identity(version):
    config = _run(version, 8)
    payload = config.to_payload()
    assert type(payload["ppo_rollout_steps_per_env"]) is int
    assert payload["ppo_rollout_steps_per_env"] == 8
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert config.digest == hashlib.sha256(encoded).hexdigest()
    assert (
        config.digest
        == {
            3: "4eda5a3b2ecc1b539f7dad1f218510460c38ca972c8c9171b7e6455f4e6e9d98",
            4: "02995f8299b80ff4ee5d7daab3d5daf0ef6a5226331b4044ec016199c811fe88",
            5: "7c85ff488553dc14bbf688e6b16db22b90d8fa16b13c89b4a5233c23bee159e8",
            6: "c0ccb1f5230275192f4617be904b7d9798efda90fd32316302c8d974cc3c8145",
            7: "eb989d1356c62f6025d016fa38d154657b5ecd6a2204c3e80c55fcbfb7bd73dc",
        }[version]
    )


@pytest.mark.parametrize("version", range(3, 8))
@pytest.mark.parametrize("steps", [True, False, 0, -1, None, 8.0])
def test_ordinary_invalid_rollout_counts(version, steps):
    with pytest.raises(ContractViolationError, match="interleaved PPO layout"):
        _run(version, steps)


@pytest.mark.parametrize("version", range(3, 8))
def test_interleaved_minimum_and_sequential_wire_roundtrip(version):
    config = _run(version, 1)
    assert (
        _resolved_from_payload(config.to_payload(), field="config").digest
        == config.digest
    )
    sequential = replace(
        config, ppo_training_layout="sequential", ppo_rollout_steps_per_env=None
    )
    assert (
        _resolved_from_payload(sequential.to_payload(), field="config").digest
        == sequential.digest
    )
    with pytest.raises(ContractViolationError, match="sequential PPO layout"):
        replace(sequential, ppo_rollout_steps_per_env=1)
    payload = config.to_payload()
    payload["ppo_rollout_steps_per_env"] = _ComparisonTrap(1)
    with pytest.raises(ArtifactIntegrityError, match="ppo_rollout_steps_per_env"):
        _resolved_from_payload(payload, field="config")
