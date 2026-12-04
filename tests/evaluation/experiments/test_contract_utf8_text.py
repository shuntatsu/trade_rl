"""Synthetic immutable contracts must admit only serializable native text."""

import hashlib
import json
from dataclasses import replace

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.contracts._common import contract_text
from trade_rl.evaluation.experiments.errors import ContractViolationError


@pytest.mark.parametrize("text", ["bad\ud800", "bad\udfff", "\ud83d\ude00"])
@pytest.mark.parametrize("owner", ["helper", "study", "run"])
def test_contract_rejects_surrogate_before_identity(text, owner):
    with pytest.raises(ContractViolationError, match="UTF-8"):
        if owner == "helper":
            contract_text(text, field="text")
        elif owner == "study":
            study_plan(research_question=text)
        else:
            replace(
                resolved_config(), signal_name=text, feature_names=(text, "volatility")
            )


@pytest.mark.parametrize("text", ["日本語", "e\u0301", "\U0001f600", "line\nnext"])
def test_valid_unicode_keeps_exact_canonical_identity(text):
    plan = study_plan(research_question=text)
    assert plan.research_question == text
    encoded = json.dumps(
        plan.to_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert plan.digest == hashlib.sha256(encoded).hexdigest()
