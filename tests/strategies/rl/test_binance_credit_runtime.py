"""Real synthetic PPO and exact hourly-order Gym contracts."""

from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_binance_credit_orders import hourly_order_tape
from tests.strategies.rl.test_credit_bundle import _load
from tests.strategies.rl.test_credit_gym import _env, _risk_config
from trade_rl.risk.pretrade import PreTradeRiskConfig
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.credit_env import (
    BINANCE_ACCOUNT_FIELDS,
    BINANCE_ASSET_FIELDS,
    IncompleteCreditSettlement,
)


def hourly_env(*, shift=0, rate=F(1, 10000), base_rate=F(0), fill_rates=None):
    tape, policy, limits = hourly_order_tape(
        rates=(rate, base_rate, F(0)), shift=shift, fill_rates=fill_rates
    )
    config = _risk_config(
        risk_config=PreTradeRiskConfig(
            max_gross=2.0,
            max_abs_weight=2.0,
            max_turnover=None,
            drawdown_start=1.0,
            drawdown_stop=1.0,
        ),
        price_buffer_rate=F(0),
    )
    grid = ExposureActionGrid(("AAA", "BBB"), ((-0.2, 0.0, 1.5), (-0.2, 0.0, 0.2)))
    return _env(tape, policy, limits, config, grid)


def test_hourly_observations_charge_and_hold_are_causal():
    a = hourly_env()
    b = hourly_env(fill_rates=(F(1, 1000), F(0), F(0)))
    x, _ = a.reset()
    y, _ = b.reset()
    np.testing.assert_array_equal(x, y)
    ctx = a.context_payload()
    assert ctx["asset_fields"] == list(BINANCE_ASSET_FIELDS)
    assert ctx["account_fields"] == list(BINANCE_ACCOUNT_FIELDS)
    assert a.observation_schema == "local_credit_binance_gym_observation_v1"
    assert x.shape == (48,)
    assert x[-2] == 3600 and x[-1] == 1
    obs, r, done, trunc, info = a.step([3, 0])
    assert not done and not trunc
    assert a.state.account.credit.account.balance("USDT").principal == 500
    assert r == -0.00005
    fill = info["step_receipt"]["transitions"][0]["event"]["fills"][0]
    assert fill["on_borrow_interest_units"] == ["1/20", "0", "0"]
    assert a.observation_space.contains(obs)
    obs, r, done, trunc, info = a.step([0, 0])
    assert info["step_receipt"]["transitions"][0]["submitted_orders"] == []
    assert r == -0.00005


def test_hourly_terminal_sublot_debt_is_not_written_off():
    env = hourly_env(base_rate=F(1, 10000))
    env.reset()
    env.step([1, 0])
    env.step([0, 0])
    env.step([0, 0])
    with pytest.raises(IncompleteCreditSettlement) as error:
        env.step([0, 0])
    assert error.value.result.terminated and not error.value.result.settlement_complete
    assert env.state.account.credit.account.balance("AAA").debt > 0


def test_real_binance_hourly_credit_bundle_fit_and_verified_later_replay(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    train = hourly_env()
    root = tmp_path / "bundle"
    from trade_rl.strategies.rl.credit_bundle import fit_credit_ppo_bundle
    from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

    # Exercise the stochastic policy over multiple complete episodes.
    # No forced actions or preselected financial receipt.
    config = SharedPortfolioPPOConfig(
        total_timesteps=32,
        n_steps=4,
        batch_size=2,
        n_epochs=1,
        reset_seed=1,
        ppo_seed=2,
    )
    receipt = fit_credit_ppo_bundle(
        root, train, expected_environment_digest=train.environment_digest, config=config
    )
    assert (
        receipt.actor_steps == 32
        and receipt.completed_episodes == 8
        and receipt.optimizer_steps == 16
    )
    import json

    rows = [
        json.loads(line) for line in (root / "journal.jsonl").read_text().splitlines()
    ]
    assert any(
        F(q) > 0
        for row in rows
        for tr in row["step_receipt"]["transitions"]
        for fill in tr["event"]["fills"]
        for q in fill["on_borrow_interest_units"]
    )
    evaluation = hourly_env(shift=20)
    loaded = _load(root, train, evaluation, receipt.manifest_digest)
    replay = loaded.replay()
    assert replay.comparable
    assert replay.total_reward == (replay.final_equity_quote - 1000) / 1000
    assert replay.digest == loaded.replay().digest
    from dataclasses import replace

    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape

    # Same future clock, grid and limits, but genuinely legacy annual policy.
    tape, policy, limits = hourly_order_tape(shift=20)
    legacy = replace(
        policy, binance_hourly_interest=False, binance_order_execution=False
    )
    legacy_tape = CreditEventTape(
        tuple(
            replace(e, policy_digest=legacy.digest, hourly_interest_rates=None)
            for e in tape.events
        )
    )
    annual = _env(legacy_tape, legacy, limits, train._config, train._grid)
    assert annual.time_window_ns == evaluation.time_window_ns
    assert content_digest(annual.semantic_payload()) != content_digest(
        evaluation.semantic_payload()
    )
    with pytest.raises(ValueError, match="semantic|context|space"):
        _load(root, train, annual, receipt.manifest_digest)
    # Recompute the manifest hash after forging an actual on-borrow fee.
    # The native journal oracle must refuse before loading the pickle.
    import shutil
    from hashlib import sha256

    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.strategies.rl import credit_bundle

    copy = tmp_path / "tampered"
    shutil.copytree(root, copy)
    charged = next(
        fill
        for row in rows
        for tr in row["step_receipt"]["transitions"]
        for fill in tr["event"]["fills"]
        if any(F(q) > 0 for q in fill["on_borrow_interest_units"])
    )
    charged["on_borrow_interest_units"] = ["0", "0", "0"]
    raw = b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
    (copy / "journal.jsonl").write_bytes(raw)
    manifest = strict_json_loads((copy / "manifest.json").read_text())
    manifest["journal"] = {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
    (copy / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    monkeypatch.setattr(
        credit_bundle,
        "_load_policy",
        lambda *a: pytest.fail("unsafe load before hourly receipt replay"),
    )
    with pytest.raises(ValueError, match="journal|replay"):
        _load(copy, train, evaluation, content_digest(manifest))


def test_hourly_committed_unrepresentable_observation_retains_native_step():
    from dataclasses import replace

    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape

    template = hourly_env()
    tape, policy, limits = hourly_order_tape()
    row = tape.events[1]
    altered = replace(
        row, rows=(replace(row.rows[0], executable_quantity=F(1, 10**50)), row.rows[1])
    )
    tape = CreditEventTape((tape.events[0], altered, *tape.events[2:]))
    env = _env(tape, policy, limits, template._config, template._grid)
    from tests.simulation.test_credit_target_session import _session

    direct = _session(tape, policy, limits, template._config)
    expected = direct.step_weights((None, None))
    env.reset()
    from trade_rl.strategies.rl.credit_env import UnrepresentableCreditObservation

    with pytest.raises(
        UnrepresentableCreditObservation, match="representable"
    ) as caught:
        env.step([0, 0])
    result = caught.value.result
    assert result == expected
    assert result.after.digest == env.state.digest
    assert result.after.account.mark_index == 1
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0])
