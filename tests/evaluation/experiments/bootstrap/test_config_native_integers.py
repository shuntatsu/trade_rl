"""Native integer identity at the bootstrap pre-registration boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from tests.evaluation.experiments.bootstrap.test_config import _valid_payload
from trade_rl.evaluation.experiments.bootstrap.config import _parse_config


class _ComparisonAlias(int):
    def __lt__(self, other: object) -> bool:
        return False

    def __le__(self, other: object) -> bool:
        return False

    def __gt__(self, other: object) -> bool:
        return False


class _ComparisonTrap(int):
    def __lt__(self, other: object) -> bool:
        raise AssertionError("integer compared before type validation")

    def __le__(self, other: object) -> bool:
        raise AssertionError("integer compared before type validation")

    def __gt__(self, other: object) -> bool:
        raise AssertionError("integer compared before type validation")

    def __ge__(self, other: object) -> bool:
        raise AssertionError("integer compared before type validation")

    def __eq__(self, other: object) -> bool:
        raise AssertionError("integer compared before type validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("integer compared before type validation")

    def __bool__(self) -> bool:
        raise AssertionError("integer truthiness before type validation")

    def __hash__(self) -> int:
        raise AssertionError("integer hashed before type validation")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_experiments", _ComparisonAlias(10000)),
        ("max_experiments", _ComparisonAlias(-1)),
        ("n_bootstrap", _ComparisonAlias(0)),
        ("bootstrap_seed", _ComparisonAlias(-1)),
        ("ppo_seeds", _ComparisonAlias(-1)),
        ("max_experiments", _ComparisonTrap(8)),
        ("n_bootstrap", _ComparisonTrap(500)),
        ("bootstrap_seed", _ComparisonTrap(17)),
        ("ppo_seeds", _ComparisonTrap(1)),
    ],
)
@pytest.mark.parametrize("reader", [False, True])
def test_reject_nonnative_integer(field: str, value: int, reader: bool) -> None:
    payload = _valid_payload()
    config = _parse_config(payload)
    if reader:
        payload[field] = [0, value] if field == "ppo_seeds" else value
        with pytest.raises(ValueError, match=rf"{field} must be an integer"):
            _parse_config(payload)
    else:
        with pytest.raises(ValueError, match=rf"{field} must be an integer"):
            replace(config, **{field: (0, value) if field == "ppo_seeds" else value})


def test_native_integer_identity_roundtrip() -> None:
    config = _parse_config(_valid_payload())
    encoded = json.dumps(
        config.to_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    restored = _parse_config(json.loads(encoded))
    assert restored.digest == config.digest == sha256(encoded).hexdigest()
    assert all(
        type(value) is int
        for value in (
            restored.max_experiments,
            restored.n_bootstrap,
            restored.bootstrap_seed,
            *restored.ppo_seeds,
        )
    )


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_seed_roster_rejects_trap_before_identity_operations(
    reader: bool, index: int
) -> None:
    payload = _valid_payload()
    config = _parse_config(payload)
    seeds = [0, 1, 2]
    seeds[index] = _ComparisonTrap(index)
    with pytest.raises(ValueError, match="ppo_seeds must be an integer"):
        if reader:
            payload["ppo_seeds"] = seeds
            _parse_config(payload)
        else:
            replace(config, ppo_seeds=tuple(seeds))
