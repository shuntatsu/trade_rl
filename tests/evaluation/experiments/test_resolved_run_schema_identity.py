"""Native schema dispatch and preserved v1-v7 wire identity."""

import hashlib
import json
from dataclasses import replace

import pytest

from trade_rl.evaluation.experiments.codec import _resolved_from_payload
from trade_rl.evaluation.experiments.contracts.run import ResolvedRunConfig
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)
from trade_rl.strategies.rl.intent import PPO_OBSERVATION_SCHEMA


class _SchemaAlias(str):
    def __new__(cls, value: str, target: str) -> "_SchemaAlias":
        self = super().__new__(cls, value)
        self.target = target
        return self

    def __hash__(self) -> int:
        return hash(self.target)

    def __eq__(self, other: object) -> bool:
        return self.target == other

    def __ne__(self, other: object) -> bool:
        return not self == other


def _config(version: int) -> ResolvedRunConfig:
    return ResolvedRunConfig(
        signal_name="signal",
        signal_index=0,
        feature_names=("signal",),
        feature_indices=(0,),
        fit_symbol_names=("SYNTH",),
        fit_symbol_indices=(0,),
        fit_cutoff="2026-01-01T00:00:00.000000000",
        rule_entry_threshold=0.1,
        rule_exit_threshold=0.02,
        forecast_entry_threshold=0.01,
        forecast_exit_threshold=0.002,
        ppo_total_timesteps=256,
        ppo_seed=2,
        evaluation_start="2026-02-01T00:00:00.000000000",
        evaluation_stop_exclusive="2026-03-01T00:00:00.000000000",
        gross_budget=0.5,
        initial_capital=1000.0,
        execution_overlay="zero_overlay_dataset_fields_authoritative",
        schema_version=f"resolved_run_config_v{version}",
        ppo_observation_schema=None if version == 1 else PPO_OBSERVATION_SCHEMA,
    )


@pytest.mark.parametrize("version", range(1, 8))
@pytest.mark.parametrize("nominal", [False, True])
def test_constructor_rejects_non_native_schema(version: int, nominal: bool) -> None:
    config = _config(version)
    target = config.schema_version
    alias = _SchemaAlias(target if nominal else "unsupported_schema", target)
    with pytest.raises(ContractViolationError, match="schema_version"):
        replace(config, schema_version=alias)


@pytest.mark.parametrize("version", range(1, 8))
@pytest.mark.parametrize("nominal", [False, True])
def test_reader_rejects_non_native_schema(version: int, nominal: bool) -> None:
    config = _config(version)
    target = config.schema_version
    payload = config.to_payload()
    payload["schema_version"] = _SchemaAlias(
        target if nominal else "unsupported_schema", target
    )
    with pytest.raises(ArtifactIntegrityError, match="schema_version"):
        _resolved_from_payload(payload, field="config")


@pytest.mark.parametrize("version", range(1, 8))
def test_native_schema_roundtrip_and_digest(version: int) -> None:
    config = _config(version)
    payload = config.to_payload()
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    restored = _resolved_from_payload(json.loads(canonical), field="config")
    assert restored.to_payload() == payload
    assert restored.digest == config.digest == hashlib.sha256(canonical).hexdigest()
    assert type(restored.schema_version) is str
