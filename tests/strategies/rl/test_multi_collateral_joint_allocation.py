"""Joint allocation and futures actor: exact clock, replay, and actual PPO evidence."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tests.simulation.test_multi_collateral_tape import (
    DAY,
    _case,
    _session,
    _weight_config,
)
from tests.simulation.test_owned_collateral_exposure import _allocation, _bind, _limits
from tests.strategies.rl.test_multi_collateral_bundle import _config, _load
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.stateful.multi_collateral_episode import (
    MultiCollateralEpisode,
    MultiCollateralEpisodeConfig,
    verify_multi_collateral_episode_step,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _grid():
    return ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),))


def _collateral_grid():
    from trade_rl.strategies.rl.multi_collateral_actions import (
        CollateralAllocationActionGrid,
    )

    return CollateralAllocationActionGrid(
        ("BTC", "EUR"), ((F(0), F(1, 5), F(2, 5)), (F(0), F(1, 5), F(2, 5)))
    )


def _episode_config(*, reserve=1, max_lots=1024):
    return MultiCollateralEpisodeConfig(
        _weight_config(), reserve, allocation=_allocation(max_lots=max_lots)
    )


def _env(*, reserve=1, max_lots=1024, **kw):
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    p, t = _bind(*_case(**kw), _limits(owned=F(1), asset=F(4, 5), combined=F(2)))
    return MultiCollateralGymEnv(
        _session(p, t),
        config=_episode_config(reserve=reserve, max_lots=max_lots),
        exposure_grid=_grid(),
        allocation_grid=_collateral_grid(),
    )


def test_joint_exact_conversion_before_derivative_and_terminal_reward():
    env = _env()
    before = MultiCollateralEpisode.open(env._opening, config=env._config)
    first = before.step((0.6,), collateral_targets=(F(1, 5), None))
    assert first.allocation.conversions[0].quantity_units == -1
    assert first.allocation.reward == -F(1, 500)
    assert first.actor.target_quantities == (F(2),)
    assert first.actor.event.fills[0].quantity == 2
    assert first.after.session.state.account.equity_quote == F(2494, 5)
    assert first.actor.reward == -F(1, 2500) and first.reward == -F(3, 1250)
    assert first.after.max_drawdown == F(3, 1250)
    last = first.after.step((0.0,), collateral_targets=(None, F(1, 5)))
    assert last.terminated and last.settlement_complete
    assert last.allocation.conversions[0].quantity_units == -101
    assert last.after.session.state.account.wallet_quote == F(2179, 5)
    assert first.reward + last.reward == -F(321, 2500)
    assert (
        last.reward == last.allocation.reward + last.actor.reward + last.terminal.reward
    )
    assert (
        verify_multi_collateral_episode_step(
            before, first.payload(), expected_digest=first.digest
        )
        == first
    )
    bad = first.payload()
    bad["allocation"]["reward"] = "0"
    with pytest.raises(ValueError):
        verify_multi_collateral_episode_step(
            before, bad, expected_digest=content_digest(bad)
        )
    with pytest.raises(ValueError, match="allocation"):
        before.step((0.6,))
    assert before.session.state.account.equity_quote == 500


def test_joint_grid_hold_flat_and_native_gym_receipt_parity():
    env = _env()
    raw = MultiCollateralEpisodeConfig(_weight_config(), 1)
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    legacy = MultiCollateralGymEnv(env._opening, config=raw, exposure_grid=_grid())
    assert legacy.action_space.nvec.tolist() == [4]
    assert env.action_space.nvec.tolist() == [4, 4, 4] and env.flat_action == (2, 0, 0)
    assert env.semantic_payload()["allocation_grid"] == _collateral_grid().payload()
    obs, _ = env.reset()
    base, _ = legacy.reset()
    np.testing.assert_array_equal(obs[: len(base)], base)
    assert env.environment_digest != legacy.environment_digest
    before = env.episode
    step = before.step((0.6,), collateral_targets=(F(1, 5), None))
    obs, r, done, truncated, info = env.step([3, 2, 0])
    assert (
        env.episode == step.after
        and info["step_receipt"] == step.payload()
        and r == float(step.reward)
        and not done
        and not truncated
    )
    assert env.observation_space.contains(obs)
    for invalid in (
        [0, 0],
        [0, True, 0],
        [0, 4, 0],
        [0, 0.0, 0],
        np.ma.array([0, 0, 0], mask=[False, True, False]),
    ):
        with pytest.raises((ValueError, TypeError)):
            env.step(invalid)
        assert env.episode == step.after
    assert env.fresh().environment_digest == env.environment_digest
    check_env(env.fresh(), skip_render_check=True)


def test_joint_budget_clips_and_drawdown_blocks_buy_but_not_sell():
    env = _env(max_lots=1)
    env.reset()
    _, _, _, _, info = env.step([2, 1, 1])
    a = info["step_receipt"]["allocation"]
    assert (
        len(a["conversions"]) == 1 and a["conversions"][0]["quantity_units"] == "-1/10"
    )
    assert a["remaining_units"][0] == "-19/10" and a["remaining_units"][1] == "-200"
    # Current row conversion loss may cross the stop. A joint buy must not
    # restart exposure even if no derivative order is submitted.
    # Independent scenario with a previously observed drawdown.
    p, t = _bind(*_case(), _limits(owned=F(1), asset=F(4, 5), combined=F(2)))
    events = list(t.events)
    o = events[1].collateral
    events[1] = replace(
        events[1],
        collateral=replace(
            o,
            prices=(
                replace(
                    o.prices[0], mark_quote=F(10), buy_quote=F(10), sell_quote=F(10)
                ),
                o.prices[1],
            ),
        ),
    )
    t = type(t)(tuple(events))
    ep = MultiCollateralEpisode.open(_session(p, t), config=_episode_config())
    a = ep.step((0.0,), collateral_targets=(None, None))
    assert a.after.max_drawdown == F(9, 25)
    b = a.after.step((0.6,), collateral_targets=(F(2, 5), F(0)))
    assert b.allocation.refusals == (("BTC", "drawdown_stop"),)
    assert tuple(c.asset for c in b.allocation.conversions) == ("EUR",)
    assert b.actor.target_quantities == (F(0),)
    assert b.after.max_drawdown >= a.after.max_drawdown


def test_joint_event_samples_include_actor_conversion_once():
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_event_rewards,
        multi_collateral_seed_sample,
    )
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    env = _env()
    codes = iter(([3, 2, 0], [2, 0, 2]))
    c = replay_multi_collateral_actor(env, lambda _: next(codes))
    b = replay_multi_collateral_actor(env, lambda _: env.flat_action)
    context = dict(
        tape=env._opening._tape,
        policy=env._opening.policy,
        config=env._config,
        exposure_grid=_grid(),
        allocation_grid=_collateral_grid(),
        expected_environment_digest=env.environment_digest,
    )
    assert multi_collateral_event_rewards(c, **context) == (
        -F(3, 1250),
        -F(63, 500),
        F(0),
    )
    assert sum(multi_collateral_event_rewards(b, **context), F(0)) == -F(4, 500)
    s = multi_collateral_seed_sample(2, c, b, **context)
    assert s.comparison_delta == c.total_reward - b.total_reward
    with pytest.raises(ValueError, match="flat"):
        multi_collateral_seed_sample(2, b, c, **context)


def _published(root, *, shift=0, terminal_capacity=F(10), locked=False):
    from tests.evaluation.test_multi_collateral_dataset import _inputs, _rebind
    from tests.strategies.rl.test_multi_collateral_features import _columns
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.multi_collateral_dataset import (
        multi_collateral_tape_provenance,
    )
    from trade_rl.evaluation.runs.multi_collateral_published import (
        PublishedMultiCollateralInputs,
    )

    d, p, t = _inputs(affordable_ioc=True, time_shift_ns=shift, **_columns())
    p, t = _bind(p, t, _limits(owned=F(1), asset=F(4, 5), combined=F(2)))
    # A distinct positive settlement fixture has explicit sufficient terminal capacity.
    e = t.events[-1]
    t = type(t)(
        (
            *t.events[:-1],
            replace(
                e,
                collateral=replace(
                    e.collateral,
                    prices=tuple(
                        replace(
                            price,
                            executable_units=max(
                                price.executable_units,
                                terminal_capacity
                                * (100 if price.asset == "EUR" else 1),
                            ),
                        )
                        for price in e.collateral.prices
                    ),
                ),
            ),
        )
    )
    if locked:
        t = type(t)(
            tuple(
                replace(
                    e,
                    collateral=replace(
                        e.collateral,
                        prices=tuple(
                            replace(price, executable_units=F(0))
                            for price in e.collateral.prices
                        ),
                    ),
                )
                for e in t.events
            )
        )
    d = d.with_content_identity(multi_collateral_tape_provenance(t, p))
    p, t = _rebind(p, t, d.dataset_id)
    a = publish_market_dataset_artifact(root, d)
    return PublishedMultiCollateralInputs(
        a.root, a.artifact_digest, t, t.digest, p, p.digest
    )


@pytest.mark.parametrize("features", [False, True])
def test_real_joint_allocation_ppo_published_comparison(
    tmp_path, features, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs import multi_collateral_published as api
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance
    from trade_rl.strategies.rl import multi_collateral_bundle

    train = _published(tmp_path / "train")
    later = _published(tmp_path / "later", shift=10 * DAY)
    kw = dict(
        config=_episode_config(),
        exposure_grid=_grid(),
        allocation_grid=_collateral_grid(),
    )
    root = tmp_path / "bundle"
    r = api.fit_published_multi_collateral_ppo(
        root, train, **kw, training_config=_config(), use_fitted_features=features
    )
    prov = build_candidate_run_provenance(research_context_digest="9" * 64)
    p = api.MultiCollateralComparisonPlan(
        train,
        later,
        kw["config"],
        kw["exposure_grid"],
        r.manifest_digest,
        "9" * 64,
        prov["implementation_digest"],
        prov["runtime_environment_digest"],
        _config(),
        features,
        allocation_grid=kw["allocation_grid"],
    )
    from trade_rl.artifacts.canonical import strict_json_loads

    rows = [
        strict_json_loads(line)
        for line in (root / "journal.jsonl").read_text().splitlines()
    ]
    assert len(rows) == _config().total_timesteps and r.optimizer_steps > 0
    assert all(
        len(row["action"]) == 3 and "allocation" in row["step_receipt"] for row in rows
    )
    assert any(row["step_receipt"]["allocation"]["conversions"] for row in rows)
    published = api.publish_multi_collateral_comparison(
        tmp_path / "result", p, bundle_root=root, expected_plan_digest=p.digest
    )
    out = published.result
    assert out.baseline.total_reward == -F(4, 500) and all(
        a == (2, 0, 0) for a in out.baseline.actions
    )
    assert (
        out.candidate.comparable
        and out.candidate.total_reward == (out.candidate.final_equity_quote - 500) / 500
    )
    assert (
        api.verify_multi_collateral_comparison(
            published.root,
            p,
            bundle_root=root,
            expected_plan_digest=p.digest,
            expected_result_digest=published.result_digest,
        ).digest
        == out.digest
    )
    training = api.build_published_multi_collateral_env(
        train, **kw, fit_features=features
    )
    other = replace(
        kw["allocation_grid"],
        targets=((F(0), F(1, 10), F(2, 5)), kw["allocation_grid"].targets[1]),
    )
    eval_ = api.build_published_multi_collateral_env(
        later,
        **(kw | {"allocation_grid": other}),
        feature_transform=training.fitted_feature_transform,
    )
    monkeypatch.setattr(
        multi_collateral_bundle,
        "_load_policy",
        lambda *a: pytest.fail("changed allocation grid deserialized"),
    )
    with pytest.raises(ValueError, match="semantics"):
        _load(root, training, eval_, r.manifest_digest)


def test_joint_incomplete_settlement_retains_exact_new_collateral():
    from tests.simulation.test_multi_collateral_tape import _affordable_case
    from trade_rl.strategies.rl.multi_collateral_env import (
        IncompleteMultiCollateralSettlement,
        MultiCollateralGymEnv,
    )
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    p, t = _bind(
        *_affordable_case(limit=16), _limits(owned=F(1), asset=F(4, 5), combined=F(2))
    )
    env = MultiCollateralGymEnv(
        _session(p, t),
        config=_episode_config(),
        exposure_grid=_grid(),
        allocation_grid=_collateral_grid(),
    )
    actions = iter(([3, 2, 0], [1, 3, 2]))
    outcome = replay_multi_collateral_actor(env, lambda _: next(actions))
    assert outcome.full_window and not outcome.comparable
    assert outcome.final_equity_quote == F(489663, 1000)
    env.reset()
    env.step([3, 2, 0])
    with pytest.raises(IncompleteMultiCollateralSettlement) as error:
        env.step([1, 3, 2])
    step = error.value.result
    account = step.after.session.state.account
    assert step.terminated and not step.settlement_complete
    assert account.collateral.quantities == (F(9, 10), F(0))
    assert not any(p.quantity for p in account.positions)
    assert account.wallet_quote == F(399663, 1000)
    assert account.equity_quote == F(489663, 1000)
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0, 0])


def test_real_joint_fit_refuses_unsettled_new_collateral_and_preserves_receipt(
    tmp_path,
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs.multi_collateral_published import (
        fit_published_multi_collateral_ppo,
    )
    from trade_rl.strategies.rl.multi_collateral_env import (
        IncompleteMultiCollateralSettlement,
    )

    # Every possible action retains the original inventory; the actual PPO
    # failure oracle does not depend on a particular stochastic action trace.
    train = _published(tmp_path / "training", locked=True)
    root = tmp_path / "bundle"
    with pytest.raises(IncompleteMultiCollateralSettlement) as error:
        fit_published_multi_collateral_ppo(
            root,
            train,
            config=_episode_config(),
            exposure_grid=_grid(),
            allocation_grid=_collateral_grid(),
            training_config=_config(),
            use_fitted_features=True,
        )
    step = error.value.result
    assert step.terminated and not step.settlement_complete
    assert step.after.session.state.account.collateral.quantities == (F(2), F(200))
    assert not root.exists() and not list(tmp_path.glob(".bundle.staging-*"))


def test_joint_checkpoint_and_grid_contract():
    from trade_rl.strategies.rl.multi_collateral_actions import (
        CollateralAllocationActionGrid,
    )
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    env = _env()
    opening = env._opening
    config = env._config
    before = MultiCollateralEpisode.open(opening, config=config)
    step = before.step((0.6,), collateral_targets=(F(1, 5), None))
    kwargs = dict(
        tape=opening._tape,
        policy=opening.policy,
        expected_tape_digest=opening.tape_digest,
        expected_policy_digest=opening.policy.digest,
        expected_config_digest=config.digest,
        expected_digest=step.after.digest,
    )
    assert (
        MultiCollateralEpisode.from_payload(
            step.after.payload(), config=config, **kwargs
        )
        == step.after
    )
    with pytest.raises(ValueError):
        MultiCollateralEpisode.from_payload(
            step.after.payload(), config=replace(config, allocation=None), **kwargs
        )
    for grid in (
        None,
        replace(_collateral_grid(), assets=("EUR", "BTC")),
        replace(_collateral_grid(), targets=((F(0), F(1)), (F(0),))),
    ):
        with pytest.raises(ValueError, match="grid"):
            MultiCollateralGymEnv(
                opening, config=config, exposure_grid=_grid(), allocation_grid=grid
            )
    for row in ((F(-1), F(0)), (F(1, 2),), (F(0), F(0)), (0.0, F(1, 2))):
        with pytest.raises(ValueError):
            CollateralAllocationActionGrid(("BTC",), (row,))


def test_joint_source_drift_and_resealed_allocation_journal(tmp_path, monkeypatch):
    import hashlib
    import shutil

    from tests.strategies.rl.test_multi_collateral_bundle import _fit
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.evaluation.runs import multi_collateral_published as api
    from trade_rl.strategies.rl import multi_collateral_bundle as bundle

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    inputs = _published(tmp_path / "train")
    later_inputs = _published(tmp_path / "later", shift=10 * DAY)
    kw = dict(
        config=_episode_config(),
        exposure_grid=_grid(),
        allocation_grid=_collateral_grid(),
    )
    train = api.build_published_multi_collateral_env(inputs, **kw)
    later = api.build_published_multi_collateral_env(later_inputs, **kw)
    root = tmp_path / "bundle"
    receipt = _fit(root, train)
    copied = tmp_path / "copy"
    shutil.copytree(root, copied)
    rows = [
        strict_json_loads(line)
        for line in (copied / "journal.jsonl").read_text().splitlines()
    ]
    rows[0]["step_receipt"]["allocation"]["reward"] = "123"
    rows[0]["step_digest"] = content_digest(rows[0]["step_receipt"])
    raw = b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
    (copied / "journal.jsonl").write_bytes(raw)
    manifest = strict_json_loads((copied / "manifest.json").read_text())
    manifest["journal"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    (copied / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    with monkeypatch.context() as patch:
        patch.setattr(
            bundle,
            "_load_policy",
            lambda *a: pytest.fail("tampered journal deserialized"),
        )
        with pytest.raises(ValueError, match="journal replay"):
            _load(copied, train, later, content_digest(manifest))
    policy = _load(root, train, later, receipt.manifest_digest)
    drift = bundle.source_runtime() | {"runtime": {"drift": True}}
    with monkeypatch.context() as patch:
        patch.setattr(bundle, "source_runtime", lambda: drift)
        with pytest.raises(ValueError, match="source/runtime"):
            policy.replay()
    original_load = bundle._load_policy

    def load_with_drift(path):
        model = original_load(path)
        monkeypatch.setattr(bundle, "source_runtime", lambda: drift)
        return model

    monkeypatch.setattr(bundle, "_load_policy", load_with_drift)
    with pytest.raises(ValueError, match="source/runtime"):
        _load(root, train, later, receipt.manifest_digest)


def test_real_joint_allocation_seed_study_and_reverification(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.experiments import multi_collateral_study as study
    from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
    from trade_rl.evaluation.runs import multi_collateral_published as api
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance

    train = _published(tmp_path / "train")
    later = _published(tmp_path / "later", shift=10 * DAY)
    kw = dict(
        config=_episode_config(),
        exposure_grid=_grid(),
        allocation_grid=_collateral_grid(),
    )
    roots = tuple(tmp_path / f"bundle-{seed}" for seed in (2, 3))
    bundles = []
    for seed, root in zip((2, 3), roots, strict=True):
        receipt = api.fit_published_multi_collateral_ppo(
            root,
            train,
            **kw,
            training_config=replace(_config(), ppo_seed=seed),
            use_fitted_features=True,
        )
        bundles.append(study.MultiCollateralSeedBundle(seed, receipt.manifest_digest))
    context = StudyResearchContext((), ())
    prov = build_candidate_run_provenance(research_context_digest=context.digest)
    comparison = api.MultiCollateralComparisonPlan(
        train,
        later,
        kw["config"],
        kw["exposure_grid"],
        bundles[0].bundle_digest,
        context.digest,
        prov["implementation_digest"],
        prov["runtime_environment_digest"],
        _config(),
        True,
        allocation_grid=kw["allocation_grid"],
    )
    plan = study.MultiCollateralStudyPlan(comparison, context, tuple(bundles), 16, 7, 1)
    root = tmp_path / "study"
    study.prepare_multi_collateral_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    result = study.run_multi_collateral_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    assert result.summary["status"] == "complete"
    assert result.summary["seed_roster"] == [2, 3]
    assert result.summary["baseline_reward"] == "-1/125"
    assert (
        result.summary["bootstrap_status"]
        == "descriptive_paired_fixed_capital_event_mean"
    )
    assert (
        study.verify_multi_collateral_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=result.summary_digest,
        )
        == result
    )


def test_joint_cpu_tensor_action_bridge_retains_strict_mask_boundary():
    torch = pytest.importorskip("torch")
    env = _env()
    native = torch.tensor([[3, 2, 0]], dtype=torch.int64, device="cpu").numpy()[0]
    assert env.decode_action(native) == (3, 2, 0)
    assert env.decode_action(native.copy()) == (3, 2, 0)
    env.reset()
    before = env.episode.digest
    with pytest.raises(ValueError, match="masked"):
        env.step(np.ma.array(native, mask=[False, True, False]))
    with pytest.raises(ValueError, match="opaque"):
        env.step(
            np.lib.stride_tricks.as_strided(
                np.array([0, 0, 0]), shape=(3,), strides=(0,)
            )
        )
    assert env.episode.digest == before
    obs, reward, done, truncated, info = env.step(native)
    assert env.observation_space.contains(obs)
    assert info["step_receipt"]["allocation"]["requested_weights"] == ["1/5", None]
