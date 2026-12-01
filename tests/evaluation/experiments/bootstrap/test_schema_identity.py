"""Synthetic schema identity checks for all bootstrap configuration versions."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from tests.evaluation.experiments.bootstrap.test_config import _valid_payload
from tests.evaluation.experiments.bootstrap.test_execution_economics_config import (
    _v2_payload,
)
from tests.evaluation.experiments.bootstrap.test_final_window_config import _v3_payload
from tests.evaluation.experiments.bootstrap.test_ppo_holding_protocol import (
    _ppo_holding_v5_payload,
    _ppo_shared_cash_v6_payload,
)
from tests.evaluation.experiments.bootstrap.test_research_context_config import (
    _v4_payload,
)
from trade_rl.evaluation.experiments.bootstrap.config import _parse_config

_FACTORIES = (
    _valid_payload,
    _v2_payload,
    _v3_payload,
    _v4_payload,
    _ppo_holding_v5_payload,
    _ppo_shared_cash_v6_payload,
)


class _SchemaAlias(str):
    def __new__(cls, actual: str, alias: str) -> _SchemaAlias:
        instance = super().__new__(cls, actual)
        instance.alias = alias
        return instance

    def __hash__(self) -> int:
        return hash(self.alias)

    def __eq__(self, other: object) -> bool:
        return self.alias == other

    def __ne__(self, other: object) -> bool:
        return not self == other

    def strip(self, chars: str | None = None) -> str:
        return self.alias


@pytest.mark.parametrize("version", range(1, 7))
@pytest.mark.parametrize("nominal", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_bootstrap_rejects_nonnative_schema(
    version: int, nominal: bool, reader: bool
) -> None:
    payload = _FACTORIES[version - 1]()
    config = _parse_config(payload)
    expected = config.schema_version
    alias = _SchemaAlias(expected if nominal else "unsupported_bootstrap", expected)
    if reader:
        payload["schema_version"] = alias
        with pytest.raises(ValueError, match="schema_version"):
            _parse_config(payload)
    else:
        with pytest.raises(ValueError, match="schema_version"):
            replace(config, schema_version=alias)


@pytest.mark.parametrize("version", range(1, 7))
def test_bootstrap_native_schema_roundtrip_and_digest(version: int) -> None:
    payload = _FACTORIES[version - 1]()
    config = _parse_config(payload)
    normalized = config.to_payload()
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    restored = _parse_config(json.loads(encoded))
    assert type(config.schema_version) is str
    assert type(restored.schema_version) is str
    assert restored.to_payload() == normalized
    assert restored.digest == config.digest == sha256(encoded).hexdigest()
    # Preserve historical native reader whitespace normalization.
    padded = dict(normalized, schema_version=f"  {config.schema_version}  ")
    assert _parse_config(padded).digest == config.digest


class _MustNotInspect(str):
    def __hash__(self) -> int:
        raise AssertionError("schema hashed before native type validation")

    def __eq__(self, other: object) -> bool:
        raise AssertionError("schema compared before native type validation")

    def strip(self, chars: str | None = None) -> str:
        raise AssertionError("schema stripped before native type validation")


@pytest.mark.parametrize("version", range(1, 7))
@pytest.mark.parametrize("reader", [False, True])
def test_bootstrap_rejects_before_schema_dispatch(version: int, reader: bool) -> None:
    payload = _FACTORIES[version - 1]()
    config = _parse_config(payload)
    schema = _MustNotInspect(config.schema_version)
    with pytest.raises(ValueError, match="schema_version"):
        if reader:
            payload["schema_version"] = schema
            _parse_config(payload)
        else:
            replace(config, schema_version=schema)
