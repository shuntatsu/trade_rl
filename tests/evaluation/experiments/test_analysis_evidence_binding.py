"""Study inspection must verify derived statistics, not just their hashes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_evidence import _config
from tests.evaluation.experiments.test_workflow import _with_baseline
from trade_rl.evaluation.experiments import (
    ArtifactIntegrityError,
    ControlledFactor,
    define_experiment,
    inspect_study,
    run_experiment,
)
from trade_rl.evaluation.experiments.analysis import analyze_evidence_set
from trade_rl.evaluation.experiments.evidence import load_evidence_set


def _digest(payload: dict) -> str:
    # Independent JSON hash oracle for these native JSON-only test payloads.
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _rebind(path: Path, binding: dict) -> None:
    analysis = binding["analysis"]
    analysis.pop("analysis_digest")
    analysis["analysis_digest"] = _digest(analysis)
    binding.pop("analysis_digest")
    binding["analysis_digest"] = _digest(binding)
    path.write_text(json.dumps(binding, indent=2), encoding="utf-8")


def _node(root, dataset_root, snapshot, kind):
    assert snapshot.baseline is not None
    if kind == "baseline":
        return root / "baseline"
    define_experiment(
        root,
        dataset_root=dataset_root,
        hypothesis="Synthetic candidate analysis verification.",
        factor=ControlledFactor.PPO_TRAINING_BUDGET,
        candidate_config=replace(_config(), ppo_total_timesteps=64),
        baseline_evidence_digest=snapshot.baseline.fingerprint,
    )
    run_experiment(root, 1, dataset_root=dataset_root)
    return root / "experiments" / "0001" / "candidate"


@pytest.mark.parametrize("kind", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "mutation",
    [
        "empty",
        "seed_order",
        "float_seed",
        "extra_field",
        "wrong_metric",
        "wrong_seed_metric",
        "wrong_bootstrap_count",
        "wrong_bootstrap_seed",
    ],
)
def test_rehashed_analysis_is_checked_against_evidence_and_plan(
    tmp_path, monkeypatch, kind, mutation
):
    root, dataset_root, snapshot = _with_baseline(tmp_path, monkeypatch)
    node = _node(root, dataset_root, snapshot, kind)
    path = node / "analysis.json"
    original_bytes = path.read_bytes()
    binding = json.loads(original_bytes)
    evidence_manifest = node / "evidence" / "manifest.json"
    manifest_bytes = evidence_manifest.read_bytes()
    raw_fingerprint = binding["evidence_fingerprint"]
    original_analysis = json.loads(original_bytes)["analysis"]
    analysis = binding["analysis"]
    symbol = snapshot.plan.symbols[0]
    if mutation == "empty":
        analysis["seeds"] = []
        analysis["by_symbol"] = {}
    elif mutation == "seed_order":
        analysis["seeds"].reverse()
    elif mutation == "float_seed":
        # Same Python equality as 2. No change in numerical value.
        analysis["seeds"][0] = float(analysis["seeds"][0])
    elif mutation == "extra_field":
        analysis["by_symbol"][symbol]["unbound_result"] = True
    elif mutation == "wrong_metric":
        analysis["by_symbol"][symbol]["paired_vs_cash"]["constant_long"][
            "excess_total_return"
        ] += 0.25
    elif mutation == "wrong_seed_metric":
        analysis["by_symbol"][symbol]["ppo_seed_robustness_vs_ridge24"]["seed_results"][
            0
        ]["total_return"] += 0.25
    elif mutation in ("wrong_bootstrap_count", "wrong_bootstrap_seed"):
        loaded = load_evidence_set(node / "evidence", expected_plan=snapshot.plan)
        binding["analysis"] = analyze_evidence_set(
            loaded.runs,
            n_bootstrap=3
            if mutation == "wrong_bootstrap_count"
            else snapshot.plan.n_bootstrap,
            bootstrap_seed=123
            if mutation == "wrong_bootstrap_seed"
            else snapshot.plan.bootstrap_seed,
        )
    else:
        raise AssertionError(mutation)
    _rebind(path, binding)
    assert (
        binding["analysis"]["analysis_digest"] != original_analysis["analysis_digest"]
    )
    assert binding["evidence_fingerprint"] == raw_fingerprint
    assert evidence_manifest.read_bytes() == manifest_bytes
    with pytest.raises(
        ArtifactIntegrityError, match="analysis does not match evidence"
    ):
        inspect_study(root)


@pytest.mark.parametrize("kind", ["baseline", "candidate"])
def test_valid_analysis_reloads_without_rewriting_any_artifact(
    tmp_path, monkeypatch, kind
):
    root, dataset_root, snapshot = _with_baseline(tmp_path, monkeypatch)
    node = _node(root, dataset_root, snapshot, kind)
    path = node / "analysis.json"
    binding = json.loads(path.read_bytes())
    # Semantically equivalent formatting is not an identity change.
    path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
    before = {p: p.read_bytes() for p in root.rglob("*.json")}
    assert inspect_study(root).baseline == snapshot.baseline
    assert path.is_file()
    assert {p: p.read_bytes() for p in before} == before
