"""Published inputs and same-wallet cash/PPO comparison, synthetic software only."""

import hashlib
import shutil
import zipfile
from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.evaluation.test_hyperliquid_dataset_binding import _inputs, _rebind
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.strategies.rl.test_hyperliquid_bundle import _fit, _train_config
from tests.strategies.rl.test_hyperliquid_gym import _config, _env, _tape
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import publish_market_dataset_artifact
from trade_rl.evaluation.hyperliquid_dataset import hyperliquid_tape_provenance
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _publish(root, *, shift=0):
    from trade_rl.evaluation.runs.hyperliquid_published import (
        PublishedHyperliquidInputs,
    )

    ds, tape, rules = _inputs()
    if shift:
        tape = HyperliquidEventTape(
            tuple(
                replace(
                    e,
                    timestamp_ns=e.timestamp_ns + shift,
                    available_at_ns=e.available_at_ns + shift,
                    funding=tuple(
                        replace(f, timestamp_ns=f.timestamp_ns + shift)
                        for f in e.funding
                    ),
                )
                for e in tape.events
            )
        )
        ds = replace(
            ds,
            identity_payload_json=None,
            timestamps=ds.timestamps + np.timedelta64(shift, "ns"),
            available_at=ds.resolved_array("available_at")
            + np.timedelta64(shift, "ns"),
        )
        ds = ds.with_content_identity(hyperliquid_tape_provenance(tape))
        tape = _rebind(tape, ds.dataset_id)
    artifact = publish_market_dataset_artifact(root, ds)
    return PublishedHyperliquidInputs(
        root, artifact.artifact_digest, tape, tape.digest
    ), rules


def _grid():
    return ExposureActionGrid(("BTC",), ((-1.0, 0.0, 1.0),))


def _published_env(inputs, rules):
    from trade_rl.evaluation.runs.hyperliquid_published import (
        build_published_hyperliquid_env,
    )

    return build_published_hyperliquid_env(
        inputs, rules=rules, config=_config(), exposure_grid=_grid()
    )


def _fit_published(root, inputs, rules):
    from trade_rl.evaluation.runs.hyperliquid_published import (
        fit_published_hyperliquid_ppo,
    )

    return fit_published_hyperliquid_ppo(
        root,
        inputs,
        rules=rules,
        config=_config(),
        exposure_grid=_grid(),
        training_config=_train_config(),
    )


def _plan(training, evaluation, rules, bundle_digest):
    from trade_rl.evaluation.runs.hyperliquid_published import HyperliquidComparisonPlan
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance

    provenance = build_candidate_run_provenance(research_context_digest="9" * 64)
    return HyperliquidComparisonPlan(
        training=training,
        evaluation=evaluation,
        rules=rules,
        config=_config(),
        exposure_grid=_grid(),
        bundle_digest=bundle_digest,
        research_context_digest="9" * 64,
        expected_implementation_digest=provenance["implementation_digest"],
        expected_runtime_environment_digest=provenance["runtime_environment_digest"],
    )


def test_published_context_distinct_from_raw_and_fresh_keeps_artifact_pin(tmp_path):
    inputs, rules = _publish(tmp_path / "train")
    env = _published_env(inputs, rules)
    assert (
        env.context_payload()["published_dataset_artifact_digest"]
        == inputs.expected_dataset_artifact_digest
    )
    assert env.fresh().environment_digest == env.environment_digest
    raw = _env(inputs.tape, rules)
    assert raw.semantic_payload() != env.semantic_payload()
    assert raw.environment_digest != env.environment_digest
    env._published_dataset_artifact_digest = "f" * 64
    with pytest.raises(ValueError, match="context"):
        env.reset()


def test_published_fit_rejects_wrong_dataset_pin_before_training(tmp_path, monkeypatch):
    from trade_rl.strategies.rl import hyperliquid_bundle

    inputs, rules = _publish(tmp_path / "train")

    def forbidden(*args, **kwargs):
        pytest.fail("runtime used before published input verification")

    monkeypatch.setattr(hyperliquid_bundle, "_runtime", forbidden)
    root = tmp_path / "model"
    with pytest.raises(ValueError, match="Dataset artifact digest"):
        _fit_published(
            root, replace(inputs, expected_dataset_artifact_digest="f" * 64), rules
        )
    assert not root.exists()


def test_comparison_plan_requires_strictly_later_evaluation_and_pins(tmp_path):
    train, rules = _publish(tmp_path / "train")
    with pytest.raises(ValueError, match="overlap|later"):
        _plan(train, train, rules, "a" * 64)
    evaluation, _ = _publish(tmp_path / "evaluation", shift=2 * HOUR)
    plan = _plan(train, evaluation, rules, "a" * 64)
    from trade_rl.evaluation.runs.hyperliquid_published import (
        publish_hyperliquid_comparison,
    )

    with pytest.raises(ValueError, match="plan digest"):
        publish_hyperliquid_comparison(
            tmp_path / "result",
            plan,
            bundle_root=tmp_path / "missing",
            expected_plan_digest="f" * 64,
        )
    assert not (tmp_path / "result").exists()


@pytest.fixture
def published_trained(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    train, rules = _publish(tmp_path / "train")
    evaluation, _ = _publish(tmp_path / "evaluation", shift=2 * HOUR)
    root = tmp_path / "bundle"
    receipt = _fit_published(root, train, rules)
    return root, _plan(train, evaluation, rules, receipt.manifest_digest)


def test_actual_ppo_published_pair_and_replay_verified_result(
    published_trained, tmp_path
):
    from trade_rl.evaluation.runs.hyperliquid_published import (
        publish_hyperliquid_comparison,
        verify_hyperliquid_comparison,
    )

    bundle, plan = published_trained
    raw = strict_json_loads((bundle / "manifest.json").read_text())
    assert (
        raw["training_environment"]["published_dataset_artifact_digest"]
        == plan.training.expected_dataset_artifact_digest
    )
    root = tmp_path / "result"
    receipt = publish_hyperliquid_comparison(
        root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
    )
    result = receipt.result
    assert result.payload()["plan"] == plan.payload()
    assert result.baseline.final_equity_quote == 1000
    assert result.baseline.total_reward == 0
    assert result.baseline.full_window and result.candidate.full_window
    assert result.comparison_delta == result.candidate.total_reward
    assert result.candidate.environment_digest == result.baseline.environment_digest
    assert len(result.candidate.step_receipts) == result.candidate.actor_steps == 2
    assert (
        verify_hyperliquid_comparison(
            root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=receipt.result_digest,
        )
        == result
    )
    with pytest.raises(FileExistsError):
        publish_hyperliquid_comparison(
            root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
        )


def test_resealed_result_not_trusted_without_replay(published_trained, tmp_path):
    from trade_rl.evaluation.runs.hyperliquid_published import (
        publish_hyperliquid_comparison,
        verify_hyperliquid_comparison,
    )

    bundle, plan = published_trained
    root = tmp_path / "result"
    receipt = publish_hyperliquid_comparison(
        root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
    )
    path = root / "result.json"
    data = strict_json_loads(path.read_text())
    data["candidate"]["total_reward"] = "123"
    path.write_bytes(canonical_json_bytes(data))
    changed = content_digest(data)
    assert changed != receipt.result_digest
    with pytest.raises(ValueError, match="replay"):
        verify_hyperliquid_comparison(
            root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=changed,
        )


def test_raw_bundle_cannot_be_substituted_for_verified_publication(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs.hyperliquid_published import (
        publish_hyperliquid_comparison,
    )
    from trade_rl.strategies.rl import hyperliquid_bundle

    train, rules = _publish(tmp_path / "train")
    evaluation, _ = _publish(tmp_path / "evaluation", shift=2 * HOUR)
    root = tmp_path / "raw"
    receipt = _fit(root, _env(train.tape, rules))
    plan = _plan(train, evaluation, rules, receipt.manifest_digest)

    def forbidden(*args, **kwargs):
        pytest.fail("raw product model deserialized in published route")

    monkeypatch.setattr(hyperliquid_bundle, "_load_policy", forbidden)
    with pytest.raises(ValueError, match="digest|context"):
        publish_hyperliquid_comparison(
            tmp_path / "result",
            plan,
            bundle_root=root,
            expected_plan_digest=plan.digest,
        )


def test_replay_preserves_incomplete_and_early_negative_outcomes():
    from trade_rl.strategies.rl.hyperliquid_replay import replay_hyperliquid_actor

    env = _env(*_tape(capacities=(F(10), F(10), F(10), F(0))))
    actions = iter(((3,), (0,)))
    result = replay_hyperliquid_actor(
        env, lambda _: next(actions), manifest_digest="a" * 64
    )
    assert not result.settlement_complete and result.full_window
    assert not result.comparable
    assert result.terminal_account_payload["account"]["positions"][0]["quantity"] == "1"
    assert len(result.step_receipts) == 2

    env = _env(
        *_tape(prices=(1000, 1000, 400, 400, 400), fee=F(0)),
        grid=ExposureActionGrid(("BTC",), ((-2.0, 0.0, 2.0),)),
    )
    actions = iter(((3,), (0,)))
    result = replay_hyperliquid_actor(
        env, lambda _: next(actions), manifest_digest="a" * 64
    )
    assert result.settlement_complete and not result.full_window
    assert not result.comparable and result.final_equity_quote < 0
    assert result.total_reward < -1


@pytest.mark.parametrize(
    "field", ["expected_implementation_digest", "expected_runtime_environment_digest"]
)
def test_comparison_provenance_must_match_before_model_load(
    tmp_path, monkeypatch, field
):
    from trade_rl.evaluation.runs import hyperliquid_published

    train, rules = _publish(tmp_path / "train")
    evaluation, _ = _publish(tmp_path / "evaluation", shift=2 * HOUR)
    plan = replace(_plan(train, evaluation, rules, "a" * 64), **{field: "f" * 64})

    def forbidden(*args, **kwargs):
        pytest.fail("model loaded despite provenance mismatch")

    monkeypatch.setattr(hyperliquid_published, "load_hyperliquid_ppo_bundle", forbidden)
    with pytest.raises(ValueError, match="provenance"):
        hyperliquid_published.publish_hyperliquid_comparison(
            tmp_path / "result",
            plan,
            bundle_root=tmp_path / "bundle",
            expected_plan_digest=plan.digest,
        )
    assert not (tmp_path / "result").exists()


def test_published_evaluation_pin_and_result_pin_fail_before_model_load(
    published_trained, tmp_path, monkeypatch
):
    from trade_rl.evaluation.runs import hyperliquid_published

    bundle, plan = published_trained
    receipt = hyperliquid_published.publish_hyperliquid_comparison(
        tmp_path / "result",
        plan,
        bundle_root=bundle,
        expected_plan_digest=plan.digest,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("model loaded despite input pin mismatch")

    monkeypatch.setattr(hyperliquid_published, "load_hyperliquid_ppo_bundle", forbidden)
    altered = replace(
        plan,
        evaluation=replace(plan.evaluation, expected_dataset_artifact_digest="f" * 64),
    )
    with pytest.raises(ValueError, match="Dataset artifact digest"):
        hyperliquid_published.publish_hyperliquid_comparison(
            tmp_path / "other-result",
            altered,
            bundle_root=bundle,
            expected_plan_digest=altered.digest,
        )
    with pytest.raises(ValueError, match="result digest"):
        hyperliquid_published.verify_hyperliquid_comparison(
            receipt.root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest="f" * 64,
        )
    (receipt.root / "extra").write_text("uncommitted")
    with pytest.raises(ValueError, match="roster"):
        hyperliquid_published.verify_hyperliquid_comparison(
            receipt.root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=receipt.result_digest,
        )


def test_artifact_pin_type_drift_is_refused(tmp_path):
    inputs, rules = _publish(tmp_path / "train")
    env = _published_env(inputs, rules)

    class DigestProxy(str):
        pass

    env._published_dataset_artifact_digest = DigestProxy(
        inputs.expected_dataset_artifact_digest
    )
    with pytest.raises(ValueError, match="context"):
        env.reset()


def test_same_dataset_and_tape_cannot_substitute_training_artifact_bytes(
    published_trained, tmp_path, monkeypatch
):
    """Even a valid alternative publication is not the original training input."""
    from trade_rl.evaluation.runs import hyperliquid_published
    from trade_rl.strategies.rl import hyperliquid_bundle

    bundle, plan = published_trained
    alternate_root = tmp_path / "alternate-train"
    shutil.copytree(plan.training.dataset_artifact_root, alternate_root)
    arrays = alternate_root / "arrays.npz"
    with zipfile.ZipFile(arrays, mode="a") as archive:
        archive.comment = b"same arrays, distinct artifact bytes"
    manifest_path = alternate_root / "manifest.json"
    manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["artifact_digest"]
    manifest["arrays_digest"] = hashlib.sha256(arrays.read_bytes()).hexdigest()
    alternate_digest = content_digest(manifest)
    manifest["artifact_digest"] = alternate_digest
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    assert alternate_digest != plan.training.expected_dataset_artifact_digest
    alternate = replace(
        plan.training,
        dataset_artifact_root=alternate_root,
        expected_dataset_artifact_digest=alternate_digest,
    )
    # Verify validity first: only the original artifact identity has changed.
    original_env = _published_env(plan.training, plan.rules)
    alternate_env = _published_env(alternate, plan.rules)
    assert alternate.tape is plan.training.tape
    assert alternate_env.semantic_payload() == original_env.semantic_payload()
    assert (
        alternate_env.context_payload()["tape_digest"]
        == original_env.context_payload()["tape_digest"]
    )
    assert alternate_env.environment_digest != original_env.environment_digest
    altered = replace(plan, training=alternate)

    def forbidden(*args, **kwargs):
        pytest.fail("model deserialized for a different training publication")

    monkeypatch.setattr(hyperliquid_bundle, "_load_policy", forbidden)
    with pytest.raises(ValueError, match="environment digest mismatch"):
        hyperliquid_published.publish_hyperliquid_comparison(
            tmp_path / "result",
            altered,
            bundle_root=bundle,
            expected_plan_digest=altered.digest,
        )
    assert not (tmp_path / "result").exists()


def test_rehashed_evaluation_tape_and_corrupted_publication_refused_before_load(
    published_trained, tmp_path, monkeypatch
):
    from trade_rl.evaluation.runs import hyperliquid_published

    bundle, plan = published_trained
    tape = plan.evaluation.tape
    changed = HyperliquidEventTape(
        (replace(tape.events[0], source_sha256="c" * 64), *tape.events[1:])
    )
    altered = replace(
        plan,
        evaluation=replace(
            plan.evaluation,
            tape=changed,
            expected_tape_digest=changed.digest,
        ),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("bundle loader called before both published pairs are verified")

    monkeypatch.setattr(hyperliquid_published, "load_hyperliquid_ppo_bundle", forbidden)
    result = tmp_path / "result"
    with pytest.raises(ValueError, match="provenance"):
        hyperliquid_published.publish_hyperliquid_comparison(
            result,
            altered,
            bundle_root=bundle,
            expected_plan_digest=altered.digest,
        )
    assert not result.exists()
    (plan.evaluation.dataset_artifact_root / "arrays.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="arrays digest"):
        hyperliquid_published.publish_hyperliquid_comparison(
            result,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
        )
    assert not result.exists()
