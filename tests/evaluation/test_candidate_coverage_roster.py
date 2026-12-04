from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tests.evaluation.test_candidate_run_observation_contract import (
    _provenance,
    _result,
)
from trade_rl.evaluation.runs.artifact import (
    LoadedCandidateRun,
    inspect_candidate_run_artifact,
    load_candidate_run_artifact,
    publish_candidate_run,
    supports_shared_cash_result_schema,
)


@pytest.mark.parametrize(
    "mutation",
    [
        "empty_symbols",
        "missing_row",
        "empty_strategies",
        "wrong_symbol",
        "wrong_index",
        "duplicate_strategy",
        "duplicate_symbol",
        "duplicate_return_key",
        "different_strategy_rosters",
    ],
)
@pytest.mark.parametrize("version", [6, 8, 10])
def test_candidate_rejects_incomplete_coverage_roster(
    tmp_path: Path, mutation: str, version: int, monkeypatch
) -> None:
    artifact = publish_candidate_run(
        tmp_path / "run",
        _result(),
        _provenance(),
    )
    summary = json.loads(artifact.summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = f"lean_candidate_result_v{version}"
    if version < 10:
        summary["candidate_config"].pop("forecast_switch_cost")
    if version < 8:
        summary["candidate_config"].pop("supervised_forecast_horizon_hours")

    with np.load(artifact.returns_path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    artifact.summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert load_candidate_run_artifact(
        artifact.root
    ).has_verified_full_evaluation_coverage

    row = summary["by_symbol"][0]
    strategy = row["strategies"][0]
    if mutation == "empty_symbols":
        summary["symbols"] = []
        summary["by_symbol"] = []
        arrays = {}
    elif mutation == "missing_row":
        summary["by_symbol"] = []
        arrays = {}
    elif mutation == "empty_strategies":
        row["strategies"] = []
        arrays = {}
    elif mutation == "wrong_symbol":
        row["symbol"] = "ETHUSDT"
    elif mutation == "wrong_index":
        row["symbol_index"] = False  # numerically equal to index zero
    elif mutation == "duplicate_strategy":
        duplicate = deepcopy(strategy)
        duplicate["return_key"] = "duplicate"
        row["strategies"].append(duplicate)
        arrays["duplicate"] = arrays[strategy["return_key"]].copy()
    elif mutation == "duplicate_symbol":
        summary["symbols"].append(row["symbol"])
        other = deepcopy(row)
        other["symbol_index"] = 1
        other["strategies"][0]["return_key"] = "other"
        strategy["final_quantities"].append(0.0)
        other["strategies"][0]["final_quantities"].append(0.0)
        summary["by_symbol"].append(other)
        arrays["other"] = arrays[strategy["return_key"]].copy()
    elif mutation == "duplicate_return_key":
        duplicate = deepcopy(strategy)
        duplicate["name"] = "other"
        row["strategies"].append(duplicate)
    elif mutation == "different_strategy_rosters":
        summary["symbols"].append("ETHUSDT")
        other = deepcopy(row)
        other["symbol"] = "ETHUSDT"
        other["symbol_index"] = 1
        other["strategies"][0]["name"] = "different"
        other["strategies"][0]["return_key"] = "other"
        strategy["final_quantities"].append(0.0)
        other["strategies"][0]["final_quantities"].append(0.0)
        summary["by_symbol"].append(other)
        arrays["other"] = arrays[strategy["return_key"]].copy()

    artifact.summary_path.write_text(json.dumps(summary), encoding="utf-8")
    np.savez_compressed(artifact.returns_path, **arrays)
    run = LoadedCandidateRun(
        root=artifact.root,
        summary=summary,
        returns=arrays,
        provenance={},
    )
    assert not run.has_verified_full_evaluation_coverage

    def forbidden_decode(*args, **kwargs):
        raise AssertionError("malformed roster reached return array decoding")

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", forbidden_decode)
    for reader in (load_candidate_run_artifact, inspect_candidate_run_artifact):
        with pytest.raises(ValueError, match="candidate coverage"):
            reader(artifact.root)


def test_candidate_coverage_requires_exact_return_keys(tmp_path: Path) -> None:
    artifact = publish_candidate_run(tmp_path / "run", _result(), _provenance())
    loaded = load_candidate_run_artifact(artifact.root)
    assert loaded.has_verified_full_evaluation_coverage
    for arrays in ({}, {**loaded.returns, "extra": np.zeros(1)}):
        run = LoadedCandidateRun(
            root=loaded.root,
            summary=loaded.summary,
            returns=arrays,
            provenance=loaded.provenance,
        )
        assert not run.has_verified_full_evaluation_coverage
        np.savez_compressed(artifact.returns_path, **arrays)
        for reader in (load_candidate_run_artifact, inspect_candidate_run_artifact):
            with pytest.raises(ValueError, match="return keys"):
                reader(artifact.root)


def test_candidate_writer_rejects_missing_symbol_before_publication(
    tmp_path: Path,
) -> None:
    result = _result()
    result.comparison.by_symbol = ()
    destination = tmp_path / "run"
    with pytest.raises(ValueError, match="candidate coverage symbol roster"):
        publish_candidate_run(destination, result, _provenance())
    assert not destination.exists()


@pytest.mark.parametrize("schema", [[], {}])
def test_candidate_rejects_unhashable_schema(tmp_path: Path, schema) -> None:
    artifact = publish_candidate_run(tmp_path / "run", _result(), _provenance())
    summary = json.loads(artifact.summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = schema
    artifact.summary_path.write_text(json.dumps(summary), encoding="utf-8")
    for reader in (load_candidate_run_artifact, inspect_candidate_run_artifact):
        with pytest.raises(ValueError, match="unsupported candidate result schema"):
            reader(artifact.root)
    run = LoadedCandidateRun(
        root=artifact.root, summary=summary, returns={}, provenance={}
    )
    assert not run.has_verified_full_evaluation_coverage


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.array(0.0), id="scalar"),
        pytest.param(np.array([[0.0]]), id="two-dimensional"),
        pytest.param(np.array([np.nan]), id="nan"),
        pytest.param(np.array([np.inf]), id="inf"),
        pytest.param(np.array([1j]), id="complex"),
        pytest.param(np.array([True]), id="bool"),
        pytest.param(np.array(["0"]), id="text"),
    ],
)
def test_direct_candidate_coverage_matches_reader_array_contract(
    tmp_path: Path, values: np.ndarray
) -> None:
    artifact = publish_candidate_run(tmp_path / "run", _result(), _provenance())
    loaded = load_candidate_run_artifact(artifact.root)
    key = next(iter(loaded.returns))
    assert loaded.has_verified_full_evaluation_coverage
    direct = LoadedCandidateRun(
        root=loaded.root,
        summary=loaded.summary,
        returns={key: values},
        provenance=loaded.provenance,
    )
    np.savez_compressed(artifact.returns_path, **{key: values})
    for reader in (load_candidate_run_artifact, inspect_candidate_run_artifact):
        with pytest.raises(ValueError, match="return|array"):
            reader(artifact.root)
    assert not direct.has_verified_full_evaluation_coverage


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.float32, np.float64])
def test_direct_candidate_coverage_keeps_valid_numeric_vectors(
    tmp_path: Path, dtype
) -> None:
    artifact = publish_candidate_run(tmp_path / "run", _result(), _provenance())
    loaded = load_candidate_run_artifact(artifact.root)
    key = next(iter(loaded.returns))
    values = np.zeros(1, dtype=dtype)
    direct = LoadedCandidateRun(
        root=loaded.root,
        summary=loaded.summary,
        returns={key: values},
        provenance=loaded.provenance,
    )
    assert direct.has_verified_full_evaluation_coverage
    np.savez_compressed(artifact.returns_path, **{key: values})
    assert load_candidate_run_artifact(
        artifact.root
    ).has_verified_full_evaluation_coverage


class _ForgedResultSchema(str):
    """Its actual value is unsupported but Python's equality claims v10."""

    def __hash__(self) -> int:
        return hash("lean_candidate_result_v10")

    def __eq__(self, other: object) -> bool:
        return other == "lean_candidate_result_v10"


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("lean_candidate_result_v7", True),
        ("lean_candidate_result_v9", True),
        ("lean_candidate_result_v10", True),
        ("lean_candidate_result_v6", False),
        ("lean_candidate_result_v8", False),
        ("lean_candidate_result_v11", False),
    ],
)
def test_shared_cash_schema_capability_accepts_only_declared_native_versions(
    version: str, expected: bool
) -> None:
    assert supports_shared_cash_result_schema(version) is expected


def test_forged_result_schema_cannot_claim_shared_cash_support() -> None:
    schema = _ForgedResultSchema("lean_candidate_result_v11")
    assert str(schema) == "lean_candidate_result_v11"
    assert schema in {"lean_candidate_result_v10"}
    assert not supports_shared_cash_result_schema(schema)


class _PlainResultSchemaAlias(str):
    pass


@pytest.mark.parametrize(
    "schema",
    [
        _ForgedResultSchema("lean_candidate_result_v11"),
        _PlainResultSchemaAlias("lean_candidate_result_v10"),
    ],
)
def test_direct_run_coverage_rejects_forged_result_schema(
    tmp_path: Path, schema: str
) -> None:
    artifact = publish_candidate_run(tmp_path / "run", _result(), _provenance())
    loaded = load_candidate_run_artifact(artifact.root)
    assert loaded.has_verified_full_evaluation_coverage
    summary = dict(loaded.summary)
    summary["schema_version"] = schema
    # A forged schema must never become a valid frozen owner. Earlier
    # rejection is stronger than constructing a run with coverage False.
    with pytest.raises(ValueError, match="native strings"):
        LoadedCandidateRun(
            root=loaded.root,
            summary=summary,
            returns=loaded.returns,
            provenance=loaded.provenance,
        )


class _MutableRowText(str):
    def __new__(cls, wire):
        item = super().__new__(cls, wire)
        item.claim = wire
        return item

    def __eq__(self, other):
        return self.claim == other

    def __ne__(self, other):
        return self.claim != other

    __hash__ = str.__hash__


class _NativeWireTextAlias(str):
    def __str__(self):
        raise AssertionError("alias conversion must not run")


def _direct_native_candidate_parts():
    return {
        "schema_version": "lean_candidate_result_v10",
        "symbols": ["SYNTH"],
        "by_symbol": [
            {
                "symbol": "SYNTH",
                "symbol_index": 0,
                "strategies": [
                    {"name": "control", "return_key": "k", "metrics": {"n_periods": 1}}
                ],
            }
        ],
        "evaluation": {"expected_periods": 1},
    }


@pytest.mark.parametrize(
    "location",
    [
        "schema",
        "row-symbol",
        "symbol-roster",
        "strategy-name",
        "return-key",
        "provenance",
        "summary-key",
        "provenance-key",
        "returns-key",
    ],
)
def test_direct_candidate_rejects_text_aliases_before_ownership(tmp_path, location):
    summary = _direct_native_candidate_parts()
    returns = {"k": np.array([0.0])}
    provenance = {"source": {"name": "wire"}}
    native = LoadedCandidateRun(
        root=tmp_path, summary=summary, returns=returns, provenance=provenance
    )
    assert native.has_verified_full_evaluation_coverage
    native_digest = native.artifact_digest
    alias = _MutableRowText("WRONG")
    if location == "schema":
        summary["schema_version"] = _NativeWireTextAlias("lean_candidate_result_v10")
    elif location == "row-symbol":
        summary["by_symbol"][0]["symbol"] = alias
    elif location == "symbol-roster":
        summary["symbols"][0] = _NativeWireTextAlias("SYNTH")
    elif location == "strategy-name":
        summary["by_symbol"][0]["strategies"][0]["name"] = _NativeWireTextAlias(
            "control"
        )
    elif location == "return-key":
        summary["by_symbol"][0]["strategies"][0]["return_key"] = _NativeWireTextAlias(
            "k"
        )
    elif location == "provenance":
        provenance["source"]["name"] = _NativeWireTextAlias("wire")
    elif location == "summary-key":
        summary[_NativeWireTextAlias("extra")] = "native"
    elif location == "provenance-key":
        provenance["source"] = {_NativeWireTextAlias("name"): "wire"}
    else:
        returns = {_NativeWireTextAlias("k"): np.array([0.0])}
    with pytest.raises(ValueError, match="native strings"):
        LoadedCandidateRun(
            root=tmp_path, summary=summary, returns=returns, provenance=provenance
        )
    # The independent valid owner is still detached from source edits.
    assert type(native.summary["schema_version"]) is str
    assert type(native.summary["by_symbol"][0]["symbol"]) is str
    assert native.summary["by_symbol"][0]["symbol"] == "SYNTH"
    assert type(native.provenance["source"]["name"]) is str
    assert all(type(key) is str for key in native.returns)
    assert native.has_verified_full_evaluation_coverage
    assert native.artifact_digest == native_digest


def test_direct_candidate_coverage_rejects_native_unknown_schema(tmp_path):
    summary = _direct_native_candidate_parts()
    summary["schema_version"] = "lean_candidate_result_v11"
    run = LoadedCandidateRun(
        root=tmp_path,
        summary=summary,
        returns={"k": np.array([0.0])},
        provenance={},
    )
    assert type(run.summary["schema_version"]) is str
    assert not run.has_verified_full_evaluation_coverage


@pytest.mark.parametrize("kind", ["int", "float"])
@pytest.mark.parametrize(
    "location", ["row-symbol", "n-periods", "expected-periods", "provenance"]
)
def test_direct_candidate_rejects_numeric_alias_before_ownership(
    tmp_path, kind, location
):
    base = int if kind == "int" else float

    class MutableNumber(base):
        def __new__(cls):
            obj = super().__new__(cls, 7 if kind == "int" else 0.25)
            obj.claim = "WRONG"
            return obj

        def __eq__(self, other):
            return self.claim == other

        def __ne__(self, other):
            return self.claim != other

        __hash__ = base.__hash__

    alias = MutableNumber()
    summary = _direct_native_candidate_parts()
    provenance = {"source": {"number": 1}}
    native = LoadedCandidateRun(
        root=tmp_path,
        summary=summary,
        returns={"k": np.array([0.0])},
        provenance=provenance,
    )
    assert native.has_verified_full_evaluation_coverage
    if location == "row-symbol":
        summary["by_symbol"][0]["symbol"] = alias
    elif location == "n-periods":
        summary["by_symbol"][0]["strategies"][0]["metrics"]["n_periods"] = alias
    elif location == "expected-periods":
        summary["evaluation"]["expected_periods"] = alias
    else:
        provenance["source"]["number"] = alias
    with pytest.raises(ValueError, match="native numbers"):
        LoadedCandidateRun(
            root=tmp_path,
            summary=summary,
            returns={"k": np.array([0.0])},
            provenance=provenance,
        )
