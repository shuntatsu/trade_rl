"""Synthetic metadata-only checks; no Dataset or model artifact access."""

from dataclasses import replace
from typing import Any

import pytest

from trade_rl.evaluation.experiments.errors import ContractViolationError
from trade_rl.evaluation.experiments.four_family_input_manifest import DatasetInputPin


class _Alias(str):
    pass


class _Tripwire(str):
    def strip(self, chars: str | None = None) -> str:
        raise AssertionError("non-native text inspected before validation")

    def __hash__(self) -> int:
        raise AssertionError("non-native text hashed before validation")


def _pin() -> DatasetInputPin:
    return DatasetInputPin(
        "a" * 64, "b" * 64, "dataset_v1", ("AAA",), ("signal",), ("regime",), 3
    )


@pytest.mark.parametrize(
    "field",
    [
        "artifact_sha256",
        "dataset_id",
        "schema_version",
        "symbols",
        "feature_names",
        "global_feature_names",
    ],
)
@pytest.mark.parametrize("alias", [_Alias, _Tripwire])
def test_dataset_pin_rejects_non_native_text(field: str, alias: type[str]) -> None:
    pin = _pin()
    old: Any = getattr(pin, field)
    value = (alias(old[0]),) if type(old) is tuple else alias(old)
    with pytest.raises(ContractViolationError, match=rf"dataset\.{field}"):
        replace(pin, **{field: value})


def test_native_dataset_pin_preserves_metadata() -> None:
    pin = _pin()
    assert pin.artifact_sha256 == "a" * 64
    assert pin.dataset_id == "b" * 64
    assert pin.schema_version == "dataset_v1"
    assert pin.symbols == ("AAA",)
    assert pin.feature_names == ("signal",)
    assert pin.global_feature_names == ("regime",)
    assert pin.n_bars == 3
