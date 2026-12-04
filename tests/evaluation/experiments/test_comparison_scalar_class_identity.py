"""Comparison admission must use actual scalar class identity."""

from dataclasses import replace
from hashlib import sha256

import pytest

from tests.evaluation.experiments.test_comparison_schema_identity import _comparison
from trade_rl.evaluation.experiments.codec import _comparison_from_payload
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)


class _NativeNumberClassAlias(type):
    def __eq__(self, other: object) -> bool:
        return other is self or other is bool or other is int or other is float

    __hash__ = type.__hash__


class _IntClassAlias(int, metaclass=_NativeNumberClassAlias):
    pass


class _FloatClassAlias(float, metaclass=_NativeNumberClassAlias):
    pass


@pytest.mark.parametrize(
    "factory,wire,encoded",
    [(_IntClassAlias, 7, b"7"), (_FloatClassAlias, 0.25, b"0.25")],
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reader", [False, True])
def test_comparison_rejects_metaclass_numeric_alias(
    factory, wire, encoded, nested, reader
):
    alias = factory(wire)
    assert type(alias) is not type(wire)
    assert isinstance(alias, type(wire))
    value = {"sequence": [alias]} if nested else alias
    wire_value = b'{"sequence":[' + encoded + b"]}" if nested else encoded
    digest = sha256(b'{"value":' + wire_value + b"}").hexdigest()
    comparison = _comparison()
    effect = {"value": value, "analysis_digest": digest}
    if reader:
        payload = comparison.to_payload()
        payload.update(factor_effect_digest=digest, factor_effect=effect)
        with pytest.raises(
            ArtifactIntegrityError, match="comparison.json violates"
        ) as error:
            _comparison_from_payload(payload)
        cause = error.value.__cause__
        assert type(cause) is ContractViolationError
        assert str(cause) == "factor_effect must contain native JSON numbers"
    else:
        with pytest.raises(
            ContractViolationError,
            match="factor_effect must contain native JSON numbers",
        ):
            replace(comparison, factor_effect_digest=digest, factor_effect=effect)
