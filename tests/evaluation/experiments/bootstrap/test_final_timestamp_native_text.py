"""Internal timestamp formatting must satisfy strict StudyPlan text admission."""

from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from tests.evaluation.experiments.test_contracts import study_plan
from trade_rl.evaluation.experiments.bootstrap.workflow import _study_final_timestamp
from trade_rl.evaluation.experiments.errors import ContractViolationError


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime(2024, 3, 1, 4, tzinfo=UTC), "2024-03-01T04:00:00.000000000"),
        (
            datetime(2024, 3, 1, 0, 0, 0, 123456, tzinfo=timezone(timedelta(hours=9))),
            "2024-02-29T15:00:00.123456000",
        ),
        (None, None),
    ],
)
def test_internal_final_timestamp_is_native_and_canonical(value, expected):
    result = _study_final_timestamp(value)
    assert type(result) is type(expected)
    assert result == expected


@pytest.mark.parametrize(
    "field", ["final_evaluation_start", "final_evaluation_stop_exclusive"]
)
def test_public_study_plan_still_rejects_numpy_string(field):
    fields = {
        "schema_version": "controlled_study_plan_v2",
        "final_evaluation_start": "2026-03-01T00:00:00.000000000",
        "final_evaluation_stop_exclusive": "2026-04-01T00:00:00.000000000",
    }
    fields[field] = np.str_(fields[field])
    with pytest.raises(ContractViolationError, match=field):
        study_plan(**fields)
