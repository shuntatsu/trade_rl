"""Session boundaries are UTC nanoseconds, not raw datetime64 ticks (#1357)."""

import json
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from tests.evaluation.test_native_fixed_linear_carry import _cost, _HoldAfterEntry
from tests.evaluation.test_session_elapsed_replay import _dataset as _spot_dataset
from tests.evaluation.test_session_elapsed_replay import _Policy
from tests.evaluation.test_session_elapsed_replay import _run as _run_spot
from tests.evaluation.test_session_linear_carry import _dataset as _signed_dataset
from tests.evaluation.test_session_linear_carry import _run as _run_signed
from trade_rl.evaluation.replay import run_shared_portfolio_replay
from trade_rl.evaluation.series import SessionElapsedReturnSeries
from trade_rl.evaluation.session_returns import (
    load_session_elapsed_return_payload,
    session_elapsed_return_payload,
)


def _with_unit(dataset, unit):
    result = replace(
        dataset,
        timestamps=dataset.timestamps.astype(f"datetime64[{unit}]"),
        identity_payload_json=None,
    ).with_content_identity()
    assert result.identity_verified
    assert result.timestamps.dtype == np.dtype(f"datetime64[{unit}]")
    return result


@pytest.mark.parametrize("unit", ["ns", "ms", "s", "h"])
def test_session_return_codec_uses_actual_utc_boundaries(unit):
    reference = _spot_dataset()
    dataset = _with_unit(reference, unit)
    boundaries = tuple(int(x) for x in reference.timestamps.view(np.int64))
    returns = SessionElapsedReturnSeries.from_boundaries(
        (0.0,) * 5, boundaries_ns=boundaries
    )
    payload = session_elapsed_return_payload(dataset, returns, start_index=0)
    assert load_session_elapsed_return_payload(dataset, payload) == returns
    if unit != "ns":
        raw_ticks = tuple(int(x) for x in dataset.timestamps.view(np.int64))
        forged = SessionElapsedReturnSeries.from_boundaries(
            (0.0,) * 5, boundaries_ns=raw_ticks
        )
        with pytest.raises(ValueError, match="Dataset interval"):
            session_elapsed_return_payload(dataset, forged, start_index=0)


@pytest.mark.parametrize("unit", ["ns", "ms", "s", "h"])
def test_spot_session_replay_is_independent_of_timestamp_storage_unit(unit):
    reference = _spot_dataset()
    expected = _run_spot(reference, _Policy())
    dataset = _with_unit(reference, unit)
    actual = _run_spot(
        dataset, _Policy(), expected_boundaries_ns=expected.returns.boundaries_ns
    )
    assert actual.returns == expected.returns
    assert actual.book.cash == pytest.approx(expected.book.cash)
    assert actual.book.exact_quantities == expected.book.exact_quantities


@pytest.mark.parametrize("unit", ["ns", "ms", "s", "h"])
def test_signed_session_direct_and_paired_use_actual_elapsed_time(unit):
    reference = _signed_dataset()
    expected = _run_signed(reference, _HoldAfterEntry(-1))
    dataset = _with_unit(reference, unit)
    direct = run_shared_portfolio_replay(
        dataset,
        _HoldAfterEntry(-1),
        start_index=0,
        stop_index=5,
        initial_capital=1000,
        execution_cost=_cost(),
        settle_terminal_position=True,
        capture_ledger_evidence=True,
        native_session_linear_carry=True,
    )
    paired = _run_signed(
        dataset,
        _HoldAfterEntry(-1),
        expected_boundaries_ns=expected.returns.boundaries_ns,
    )
    assert direct.returns == paired.returns == expected.returns
    assert direct.ledger_evidence == paired.ledger_evidence
    assert direct.book.cash == pytest.approx(expected.book.cash)
    assert direct.book.exact_quantities == expected.book.exact_quantities


class _TextAlias(str):
    pass


class _IntAlias(int):
    pass


class _FloatAlias(float):
    pass


class _DictAlias(dict):
    pass


@pytest.mark.parametrize(
    "change",
    [
        "root_key_alias",
        "schema_alias",
        "dataset_id_alias",
        "stop_alias",
        "boundaries_tuple",
        "boundary_alias",
        "frequency_proxy",
        "elapsed_key_alias",
        "frequency_value_alias",
        "root_proxy",
        "root_dict_alias",
        "start_alias",
        "kind_alias",
        "values_tuple",
        "value_alias",
        "value_int",
        "value_bool",
        "frequency_key_alias",
        "frequency_denominator_alias",
        "elapsed_proxy",
        "elapsed_value_alias",
    ],
)
def test_session_return_codec_rejects_non_native_payload_members(change):
    dataset = _spot_dataset()
    boundaries = tuple(int(x) for x in dataset.timestamps.view(np.int64))
    returns = SessionElapsedReturnSeries.from_boundaries(
        (0.0,) * 5, boundaries_ns=boundaries
    )
    payload = session_elapsed_return_payload(dataset, returns, start_index=0)
    assert (
        load_session_elapsed_return_payload(dataset, json.loads(json.dumps(payload)))
        == returns
    )
    if change == "root_key_alias":
        payload = {_TextAlias(k) if k == "kind" else k: v for k, v in payload.items()}
    elif change == "schema_alias":
        payload["schema_version"] = _TextAlias(payload["schema_version"])
    elif change == "dataset_id_alias":
        payload["dataset_id"] = _TextAlias(payload["dataset_id"])
    elif change == "stop_alias":
        payload["stop_index"] = _IntAlias(payload["stop_index"])
    elif change == "boundaries_tuple":
        payload["boundaries_ns"] = boundaries
    elif change == "boundary_alias":
        payload["boundaries_ns"] = [_IntAlias(boundaries[0]), *boundaries[1:]]
    elif change == "frequency_proxy":
        payload["periods_per_year"] = MappingProxyType(payload["periods_per_year"])
    elif change == "elapsed_key_alias":
        payload["elapsed_years"] = {
            _TextAlias(k): v for k, v in payload["elapsed_years"].items()
        }
    elif change == "frequency_value_alias":
        payload["periods_per_year"]["numerator"] = _IntAlias(
            payload["periods_per_year"]["numerator"]
        )
    elif change == "root_proxy":
        payload = MappingProxyType(payload)
    elif change == "root_dict_alias":
        payload = _DictAlias(payload)
    elif change == "start_alias":
        payload["start_index"] = _IntAlias(payload["start_index"])
    elif change == "kind_alias":
        payload["kind"] = _TextAlias(payload["kind"])
    elif change == "values_tuple":
        payload["values"] = tuple(payload["values"])
    elif change == "value_alias":
        payload["values"][0] = _FloatAlias(0.0)
    elif change == "value_int":
        payload["values"][0] = 0
    elif change == "value_bool":
        payload["values"][0] = False
    elif change == "frequency_key_alias":
        payload["periods_per_year"] = {
            _TextAlias(k): v for k, v in payload["periods_per_year"].items()
        }
    elif change == "frequency_denominator_alias":
        payload["periods_per_year"]["denominator"] = _IntAlias(
            payload["periods_per_year"]["denominator"]
        )
    elif change == "elapsed_proxy":
        payload["elapsed_years"] = MappingProxyType(payload["elapsed_years"])
    elif change == "elapsed_value_alias":
        payload["elapsed_years"]["numerator"] = _IntAlias(
            payload["elapsed_years"]["numerator"]
        )
    else:
        pytest.fail(f"unknown mutation: {change}")
    with pytest.raises(ValueError):
        load_session_elapsed_return_payload(dataset, payload)


@pytest.mark.parametrize("field", ["dataset_id", "stop_index", "boundaries_ns", "kind"])
def test_session_return_codec_rejects_native_semantic_mismatch(field):
    dataset = _spot_dataset()
    boundaries = tuple(int(x) for x in dataset.timestamps[1:4].view(np.int64))
    returns = SessionElapsedReturnSeries.from_boundaries(
        (-0.0, 0.125), boundaries_ns=boundaries
    )
    payload = session_elapsed_return_payload(dataset, returns, start_index=1)
    decoded = load_session_elapsed_return_payload(
        dataset, json.loads(json.dumps(payload))
    )
    assert decoded == returns
    assert np.signbit(decoded.values[0]) == np.signbit(returns.values[0])
    if field == "dataset_id":
        payload[field] = "wrong-dataset"
    elif field == "stop_index":
        payload[field] = 4
    elif field == "boundaries_ns":
        payload[field][1] += 1
    elif field == "kind":
        payload[field] = "wrong-kind"
    else:
        pytest.fail(f"unknown mutation: {field}")
    with pytest.raises(ValueError, match="differs from the Dataset interval"):
        load_session_elapsed_return_payload(dataset, payload)
