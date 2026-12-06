"""Published-only scoped comparison and independent cash/debt oracles."""

import hashlib
from dataclasses import replace

import pytest

from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.strategies.rl.test_hyperliquid_partition_bundle import _config
from tests.strategies.rl.test_hyperliquid_partition_features import (
    _env,
    _episode_config,
    _grid,
    _publish,
)
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance


def _plan(train, later, digest, *, features=False):
    from trade_rl.evaluation.runs.hyperliquid_partition_published import (
        HyperliquidPartitionComparisonPlan,
    )

    p = build_candidate_run_provenance(research_context_digest="9" * 64)
    return HyperliquidPartitionComparisonPlan(
        train,
        later,
        _episode_config(),
        _grid(),
        digest,
        "9" * 64,
        p["implementation_digest"],
        p["runtime_environment_digest"],
        _config(),
        features,
    )


def test_pins_and_destination_before_fit(tmp_path, monkeypatch):
    from trade_rl.evaluation.runs import hyperliquid_partition_published as api

    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "later", shift=2 * HOUR)
    monkeypatch.setattr(
        api,
        "fit_hyperliquid_partition_ppo_bundle",
        lambda *a, **kw: pytest.fail("training before verified inputs"),
    )
    kw = dict(
        config=_episode_config(),
        exposure_grid=_grid(),
        training_config=_config(),
        use_fitted_features=True,
    )
    with pytest.raises(ValueError, match="digest"):
        api.fit_published_hyperliquid_partition_ppo(
            tmp_path / "bundle",
            replace(train, expected_dataset_artifact_digest="f" * 64),
            **kw,
        )
    with pytest.raises(ValueError, match="overlap"):
        api.fit_published_hyperliquid_partition_ppo(
            train.dataset_artifact_root / "bundle", train, **kw
        )
    with pytest.raises(ValueError, match="later"):
        _plan(train, train, "a" * 64)
    plan = _plan(train, later, "a" * 64)
    with pytest.raises(ValueError, match="plan digest"):
        api.run_published_hyperliquid_partition_comparison(
            plan, bundle_root=tmp_path / "bundle", expected_plan_digest="f" * 64
        )
    bad = replace(plan, expected_implementation_digest="f" * 64)
    with pytest.raises(ValueError, match="implementation/runtime"):
        api.run_published_hyperliquid_partition_comparison(
            bad, bundle_root=tmp_path / "bundle", expected_plan_digest=bad.digest
        )


@pytest.mark.parametrize("features", [False, True])
def test_real_published_partition_comparison(tmp_path, monkeypatch, features):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs import hyperliquid_partition_published as api
    from trade_rl.strategies.rl import hyperliquid_partition_features as transforms

    train = _publish(tmp_path / "train")
    later = _publish(
        tmp_path / "later",
        shift=2 * HOUR,
        local=(5, 7, 99, 100),
        global_=(18, 20, 99, 100),
    )
    bundle = tmp_path / "bundle"
    fit = api.fit_published_hyperliquid_partition_ppo(
        bundle,
        train,
        config=_episode_config(),
        exposure_grid=_grid(),
        training_config=_config(),
        use_fitted_features=features,
    )
    plan = _plan(train, later, fit.manifest_digest, features=features)
    original = transforms.fit_hyperliquid_partition_feature_transform
    observed = []

    def guard(dataset, tape, **kw):
        assert dataset.dataset_id == train.policy.dataset_id
        observed.append(dataset.dataset_id)
        return original(dataset, tape, **kw)

    monkeypatch.setattr(
        transforms, "fit_hyperliquid_partition_feature_transform", guard
    )
    result_root = tmp_path / "result"
    published = api.publish_hyperliquid_partition_comparison(
        result_root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
    )
    r = published.result
    assert bool(observed) is features
    assert (
        r.baseline.comparable
        and r.baseline.total_reward == 0
        and r.baseline.final_equity_quote == 1000
    )
    assert r.candidate.comparable and r.comparison_delta == r.candidate.total_reward
    assert r.candidate.total_reward == (r.candidate.final_equity_quote - 1000) / 1000
    assert r.baseline.environment_digest == r.candidate.environment_digest
    assert r.candidate.manifest_digest == fit.manifest_digest
    kw = dict(
        bundle_root=bundle,
        expected_plan_digest=plan.digest,
        expected_result_digest=published.result_digest,
    )
    assert (
        api.verify_hyperliquid_partition_comparison(result_root, plan, **kw).digest
        == r.digest
    )
    with pytest.raises(FileExistsError):
        api.publish_hyperliquid_partition_comparison(
            result_root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
        )
    data = strict_json_loads((result_root / "result.json").read_text())
    data["comparison_delta"] = "123"
    raw = canonical_json_bytes(data)
    (result_root / "result.json").write_bytes(raw)
    with pytest.raises(ValueError, match="deterministic replay"):
        api.verify_hyperliquid_partition_comparison(
            result_root,
            plan,
            **(kw | {"expected_result_digest": hashlib.sha256(raw).hexdigest()}),
        )


def test_incomplete_candidate_evidence_is_not_comparable(tmp_path, monkeypatch):
    from trade_rl.evaluation.runs import hyperliquid_partition_published as api
    from trade_rl.strategies.rl.hyperliquid_partition_replay import (
        replay_hyperliquid_partition_actor,
    )

    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "later", shift=2 * HOUR, failure=True)
    # Use a controlled actor to force an open position with exhausted close capacity.
    # Real PPO loading/optimizer integration is checked separately by the two cases above.
    env = _env(later)
    bad = replay_hyperliquid_partition_actor(env, lambda _: [3])
    assert bad.full_window and not bad.settlement_complete and not bad.comparable
    assert bad.final_equity_quote > 0
    plan = _plan(train, later, "a" * 64)

    class Frozen:
        def replay_outcome(self):
            return replace(bad, manifest_digest=plan.bundle_digest)

    monkeypatch.setattr(
        api, "load_hyperliquid_partition_ppo_bundle", lambda *a, **k: Frozen()
    )
    r = api.run_published_hyperliquid_partition_comparison(
        plan, bundle_root=tmp_path / "unused", expected_plan_digest=plan.digest
    )
    assert r.baseline.comparable and r.baseline.final_equity_quote == 1000
    assert r.candidate == replace(bad, manifest_digest=plan.bundle_digest)
    assert r.comparison_delta is None and r.payload()["comparison_delta"] is None
