"""Synthetic identity-only tests for canonical bootstrap result metadata."""

from dataclasses import replace
from pathlib import Path

import pytest

from trade_rl.evaluation.experiments.bootstrap.workflow import (
    CanonicalM2BootstrapResult,
)


class _DigestAlias(str):
    """A valid-looking digest with non-native comparison semantics."""

    def __eq__(self, other: object) -> bool:
        raise AssertionError("identity comparison executed on non-native digest")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("identity comparison executed on non-native digest")

    def __hash__(self) -> int:
        raise AssertionError("identity hash executed on non-native digest")


@pytest.fixture
def result(tmp_path: Path) -> CanonicalM2BootstrapResult:
    return CanonicalM2BootstrapResult(
        root=tmp_path,
        config_digest="1" * 64,
        bootstrap_digest="2" * 64,
        dataset_id="3" * 64,
        dataset_artifact_digest="4" * 64,
        study_digest="5" * 64,
    )


_FIELDS = (
    "config_digest",
    "bootstrap_digest",
    "dataset_id",
    "dataset_artifact_digest",
    "study_digest",
)


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize(
    "alias_type", [type("DigestSubclass", (str,), {}), _DigestAlias]
)
def test_result_rejects_non_native_digest(
    result: CanonicalM2BootstrapResult, field: str, alias_type: type[str]
) -> None:
    alias = alias_type(getattr(result, field))
    with pytest.raises(ValueError, match=rf"{field} must be a .*SHA-256 digest"):
        replace(result, **{field: alias})


def test_native_digest_identity_preserved(result: CanonicalM2BootstrapResult) -> None:
    for field, digit in zip(_FIELDS, "12345", strict=True):
        value = getattr(result, field)
        assert type(value) is str
        assert value == digit * 64
