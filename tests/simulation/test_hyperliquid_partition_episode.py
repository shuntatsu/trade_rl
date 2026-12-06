"""Exact parent episode history, early scope distress and settlement oracle."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_event import MS
from tests.simulation.test_hyperliquid_isolated import _market, _policy
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.simulation.test_hyperliquid_partition_risk import _config
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
    HyperliquidCollateralSession,
)


def _opening(*, count=6, offset=0, changes=None, all_isolated=False):
    policy = _policy(all_isolated=all_isolated)
    tape = HyperliquidEventTape(
        tuple(
            _market(
                policy, offset + i, HOUR + (i - 3) * MS, **(changes or {}).get(i, {})
            )
            for i in range(count)
        )
    )
    session = HyperliquidCollateralSession.open(
        tape,
        policy,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )
    return session, tape, policy


def _episode(opening=None, *, reserve=1, weights=None):
    from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
        HyperliquidPartitionEpisode,
        HyperliquidPartitionEpisodeConfig,
    )

    if opening is None:
        opening, _, _ = _opening()
    return HyperliquidPartitionEpisode.open(
        opening, config=HyperliquidPartitionEpisodeConfig(weights or _config(), reserve)
    )


def test_parent_history_drives_sticky_drawdown_after_recovery():
    opening, _, _ = _opening(changes={2: {"btc": F(600)}})
    ep = _episode(opening)
    assert ep.peak_equity == 1000 and ep.max_drawdown == 0
    assert ep.remaining_actor_events == 4
    a = ep.step((0.5, -0.5))
    assert ep.actor_steps == 0 and ep.session == opening
    assert a.reward == 0 and a.after.max_drawdown == 0
    b = a.after.step((None, None))
    assert b.reward == -F(1, 5)
    assert b.after.max_drawdown == F(1, 5)
    c = b.after.step((None, None))
    assert c.actor.drawdown == F(1, 5)
    assert c.actor.target_quantities == (F(0), F(0))
    assert c.reward == F(1, 5)
    assert c.after.peak_equity == 1000 and c.after.max_drawdown == F(1, 5)
    d = c.after.step((0.5, -0.5))
    assert d.terminated and d.settlement_complete and d.objective_endpoint_valid
    assert d.after.terminal_reason == "actor_window"
    assert d.actor.target_quantities == (F(0), F(0))
    assert d.after.remaining_actor_events == 0
    assert d.after.session.portfolio.equity_quote == 1000
    assert sum((a.reward, b.reward, c.reward, d.reward), F(0)) == 0
    with pytest.raises(RuntimeError, match="actor"):
        d.after.step((None, None))


def test_positive_parent_with_local_default_terminates_without_netting_debt():
    opening, _, _ = _opening(changes={2: {"btc": F(500)}})
    a = _episode(opening).step((1.0, 0.0))
    b = a.after.step((None, None))
    assert b.actor.after.portfolio.equity_quote == 500
    assert b.after.terminal_reason == "scope_distress"
    assert b.terminated and not b.settlement_complete and not b.objective_endpoint_valid
    assert b.after.actor_steps == 2
    assert b.after.session.at_end
    assert b.after.session.portfolio.realized_debt_quote == 100
    assert b.after.session.portfolio.scope_for_symbol("ETH").account.wallet_quote == 600
    assert b.reward == -F(1, 2)
    assert b.after.max_drawdown == F(1, 2)


def test_distressed_scope_can_recover_during_terminal_tail_but_no_more_actor():
    opening, _, _ = _opening(changes={2: {"btc": F(500), "btc_capacity": F(0)}})
    a = _episode(opening).step((1.0, 0.0))
    b = a.after.step((None, None))
    assert b.after.terminal_reason == "scope_distress" and b.after.actor_steps == 2
    assert b.terminal.steps[0].submitted_order_ids == ()
    assert b.terminal.steps[1].submitted_order_ids
    assert b.terminated and b.settlement_complete
    assert b.after.peak_equity == 1000 and b.after.max_drawdown == F(1, 2)
    assert b.reward == 0
    assert b.after.session.portfolio.equity_quote == 1000


def test_nonpositive_parent_early_stop_preserves_scope_default():
    opening, _, _ = _opening(changes={2: {"btc": F(500)}})
    a = _episode(
        opening, weights=replace(_config(gross=2.0, cap=2.0), price_buffer_rate=F(0))
    ).step((2.0, 0.0))
    b = a.after.step((None, None))
    assert b.terminated and b.after.terminal_reason == "parent_nonpositive"
    assert b.after.max_drawdown == 1 and b.reward == -1
    assert b.after.session.portfolio.realized_debt_quote == 600
    assert not b.objective_endpoint_valid


def test_reserved_tail_peak_fees_funding_and_exact_reward():
    opening, _, _ = _opening(
        count=4,
        changes={
            2: {"btc": F(1200), "btc_capacity": F(0)},
            3: {"btc": F(1100), "fee": F(1, 1000), "rate": F(1, 1000)},
        },
    )
    ep = _episode(opening, reserve=2, weights=_config(fee=F(1, 1000)))
    r = ep.step((0.5, 0.0))
    # At 1200, +100 marked P&L; capacity zero prevents the first close.
    # Final close at 1100 earns +50 less .55 fee, no funding on flat BTC.
    assert r.terminated and r.settlement_complete
    assert r.after.peak_equity == 1100
    assert r.after.session.portfolio.equity_quote == F(20989, 20)
    assert r.after.max_drawdown == F(1011, 22000)
    assert r.reward == F(989, 20000)
    assert r.actor.reward + r.terminal.reward == r.reward


def test_checkpoint_replay_native_pins_and_opening_scope_allocation():
    from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
        HyperliquidPartitionEpisode,
        verify_partition_episode_step,
    )

    opening, tape, policy = _opening(offset=10, all_isolated=True)
    ep = _episode(opening)
    a = ep.step((0.5, 0.0))
    assert a.after.session.portfolio.mark_index == 11
    assert verify_partition_episode_step(ep, a.payload(), expected_digest=a.digest) == a
    bad = a.payload() | {"reward": "1"}
    with pytest.raises(ValueError):
        verify_partition_episode_step(ep, bad, expected_digest=content_digest(bad))
    pins = dict(
        tape=tape,
        policy=policy,
        config=ep.config,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
        expected_config_digest=ep.config.digest,
        expected_digest=a.after.digest,
    )
    restored = HyperliquidPartitionEpisode.from_payload(a.after.payload(), **pins)
    assert restored == a.after and restored.step((None, None)) == a.after.step(
        (None, None)
    )
    for changes in (
        {"actor_steps": 2},
        {"peak_equity": "999"},
        {"terminal_reason": "scope_distress"},
    ):
        forged = a.after.payload() | changes
        with pytest.raises(ValueError):
            HyperliquidPartitionEpisode.from_payload(
                forged, **(pins | {"expected_digest": content_digest(forged)})
            )
    moved, _ = opening.transfer("BTC", F(10))
    advanced, _ = opening.advance()
    scope = opening.portfolio.scope_for_symbol("BTC")
    pending = opening.reserve(
        "BTC", _intent(scope, 1, seq=10), price_ceiling=F(1000), fee_rate_ceiling=F(0)
    )
    for invalid in (moved, advanced, pending):
        with pytest.raises(ValueError, match="pristine"):
            _episode(invalid)
    with pytest.raises(ValueError, match="actor window"):
        _episode(opening, reserve=5)
