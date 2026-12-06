"""Independent financial endpoint and history checks for the weighted episode."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_futures_multi_collateral import _observation
from tests.simulation.test_multi_collateral_tape import (
    _affordable_case,
    _case,
    _session,
    _weight_config,
)
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)


def _episode(policy, tape, *, reserve=1, config=None):
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        MultiCollateralEpisode,
        MultiCollateralEpisodeConfig,
    )

    return MultiCollateralEpisode.open(
        _session(policy, tape),
        config=MultiCollateralEpisodeConfig(
            _weight_config() if config is None else config, reserve
        ),
    )


def test_episode_internal_drawdown_and_reserved_terminal_reward():
    p, t = _affordable_case(limit=16)
    episode = _episode(p, t)
    assert episode.remaining_actor_events == 2
    assert episode.peak_equity == 500
    assert episode.max_drawdown == 0
    start = episode.digest
    first = episode.step((0.6,))
    assert episode.digest == start
    assert first.after.session.state.account.positions[0].quantity == 3
    assert first.after.peak_equity == 500
    assert first.after.max_drawdown == F(1, 5)
    assert first.reward == -F(1, 5)
    assert not first.terminated
    assert first.terminal is None
    assert first.after.remaining_actor_events == 1
    last = first.after.step((None,))
    # Sticky drawdown of 20% projects HOLD to flat. Close at 70:
    # 100 cash -90 realized +400 owned collateral -4 conversion fee =406.
    assert last.actor.drawdown == F(1, 5)
    assert last.actor.target_quantities == (F(0),)
    assert last.actor.effective_holds == ()
    assert last.actor.event.fills[0].quantity == -3
    assert last.terminal is not None
    assert (
        last.terminated and last.settlement_complete and last.objective_endpoint_valid
    )
    assert last.after.session.state.account.wallet_quote == 406
    assert last.after.peak_equity == 500
    assert last.after.max_drawdown == F(1, 5)
    assert last.reward == F(6, 500)
    assert first.reward + last.reward == F(-94, 500)
    assert last.after.remaining_actor_events == 0
    with pytest.raises(RuntimeError, match="actor"):
        last.after.step((1.0,))


def test_episode_drawdown_stays_at_maximum_after_recovery():
    p, t = _affordable_case(limit=16)
    episode = _episode(p, t)
    a = episode.step((None,))
    assert a.after.max_drawdown == F(1, 5)
    b = a.after.step((0.5,))
    assert b.actor.drawdown == F(1, 5)
    assert b.actor.target_quantities == (F(0),)
    assert b.after.session.state.account.wallet_quote == 496
    assert b.after.max_drawdown == F(1, 5)
    assert b.reward == F(96, 500)


def test_episode_tracks_terminal_intermediate_peak_and_conversion_losses():
    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    # Actor executes first event and reserved two-event tail is automatic.
    # At row 1, positive owned holdings but zero conversion capacity;
    # at row 2 their mark rises to 200/unit and 1/unit; row 3 reverts.
    # Conversion at row 2 costs 6. Peak at row 2 precedes conversion.
    events = list(t.events)
    events[1] = replace(
        events[1],
        collateral=replace(
            events[1].collateral,
            prices=tuple(
                replace(x, executable_units=F(0)) for x in events[1].collateral.prices
            ),
        ),
    )
    events[2] = replace(
        events[2], collateral=_observation(p.collateral, 2, btc=F(200), eur=F(1))
    )
    t = MultiCollateralEventTape(tuple(events))
    result = _episode(p, t, reserve=2).step((None,))
    assert result.terminated and result.settlement_complete
    assert result.after.peak_equity == 700
    assert result.after.max_drawdown == F(6, 700)
    assert result.after.session.state.account.wallet_quote == 694
    assert result.reward == F(194, 500)
    assert result.terminal.reward == result.reward
    assert len(result.terminal.steps) == 3


def test_episode_incomplete_terminal_retains_positions_and_collateral():
    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    events = list(t.events)
    for i in (2, 3):
        events[i] = replace(
            events[i], rows=(replace(events[i].rows[0], executable_contracts=F(0)),)
        )
    t = MultiCollateralEventTape(tuple(events))
    r = _episode(p, t, reserve=2).step((0.6,))
    assert r.terminated and not r.settlement_complete and not r.objective_endpoint_valid
    assert r.after.session.at_end
    assert r.after.session.state.account.positions[0].quantity == 3
    assert r.after.session.state.account.collateral.quantities == (F(2), F(200))
    assert r.reward == F(-60, 500)
    assert r.after.max_drawdown == F(90, 500)
    with pytest.raises(RuntimeError):
        r.after.step((None,))


def test_episode_nonpositive_equity_consumes_full_tail_without_new_actor():
    p, t = _case(third_mark=F(1))
    # Extend to a five-event episode so that there would otherwise be one
    # more actor action after the adverse event.
    rule = replace(p.liquidation_rules[0], valid_until_index=5)
    p = replace(p, liquidation_rules=(rule,))
    events = [replace(e, policy_digest=p.digest) for e in t.events]
    events[2] = replace(
        events[2], rows=(replace(events[2].rows[0], executable_contracts=F(0)),)
    )
    events.append(
        replace(
            events[-1],
            index=4,
            timestamp_ns=5 * 86400 * 10**9,
            available_at_ns=5 * 86400 * 10**9,
            collateral=_observation(p.collateral, 4),
        )
    )
    t = MultiCollateralEventTape(tuple(events))
    a = _episode(p, t, reserve=1, config=_weight_config(cap=3.0)).step((3.0,))
    assert not a.terminated
    b = a.after.step((None,))
    assert b.actor.after.state.account.equity_quote < 0
    assert b.terminated and b.after.session.at_end
    assert b.after.actor_steps == 2
    assert b.after.max_drawdown == 1
    assert b.terminal is not None
    assert b.terminal.steps[0].submitted_order_ids == ()
    assert b.after.remaining_actor_events == 0


def test_episode_checkpoint_and_step_replay_reject_context_drift():
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        MultiCollateralEpisode,
        verify_multi_collateral_episode_step,
    )

    p, t = _affordable_case(limit=16)
    e = _episode(p, t)
    a = e.step((0.6,))
    assert (
        verify_multi_collateral_episode_step(e, a.payload(), expected_digest=a.digest)
        == a
    )
    forged = a.payload() | {"reward": "0"}
    with pytest.raises(ValueError):
        verify_multi_collateral_episode_step(
            e, forged, expected_digest=content_digest(forged)
        )
    pins = dict(
        tape=t,
        policy=p,
        config=e.config,
        expected_tape_digest=t.digest,
        expected_policy_digest=p.digest,
        expected_config_digest=e.config.digest,
        expected_digest=a.after.digest,
    )
    restored = MultiCollateralEpisode.from_payload(a.after.payload(), **pins)
    assert restored == a.after
    assert restored.step((None,)) == a.after.step((None,))
    bad = a.after.payload() | {"max_drawdown": "0"}
    with pytest.raises(ValueError, match="drawdown"):
        MultiCollateralEpisode.from_payload(
            bad, **(pins | {"expected_digest": content_digest(bad)})
        )
    with pytest.raises(ValueError):
        MultiCollateralEpisode.from_payload(
            a.after.payload(), **(pins | {"expected_config_digest": "f" * 64})
        )


def test_episode_rejects_nonpristine_start_and_invalid_terminal_window():
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        MultiCollateralEpisode,
        MultiCollateralEpisodeConfig,
    )

    p, t = _case()
    s = _session(p, t)
    for invalid in (0, True, -1, 1.0):
        with pytest.raises(ValueError):
            MultiCollateralEpisodeConfig(_weight_config(), invalid)
    with pytest.raises(ValueError, match="actor window"):
        _episode(p, t, reserve=3)
    advanced = s.advance()[0]
    converted = s.convert("BTC", F(-1))[0]
    pending = s.reserve(
        _intent(s.state, 1), price_ceiling=F(100), fee_rate_ceiling=F(0)
    )
    config = MultiCollateralEpisodeConfig(_weight_config(), 1)
    for invalid in (advanced, converted, pending):
        with pytest.raises(ValueError, match="pristine"):
            MultiCollateralEpisode.open(invalid, config=config)


def test_episode_absolute_nonzero_index_window():
    p, t = _case(offset=9)
    episode = _episode(p, t)
    assert episode.session.event_window == (9, 12)
    assert episode.remaining_actor_events == 2
    a = episode.step((None,))
    assert a.after.session.state.mark_index == 10
    assert a.after.remaining_actor_events == 1
    b = a.after.step((None,))
    assert b.terminated and b.after.session.state.mark_index == 12
    assert b.after.actor_steps == 2
    assert b.settlement_complete


def test_episode_partial_collateral_conversion_is_invalid_even_when_flat():
    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    events = list(t.events)
    for i in (1, 2, 3):
        events[i] = replace(
            events[i],
            collateral=replace(
                events[i].collateral,
                prices=tuple(
                    replace(x, executable_units=F(0))
                    for x in events[i].collateral.prices
                ),
            ),
        )
    t = MultiCollateralEventTape(tuple(events))
    r = _episode(p, t, reserve=2).step((None,))
    assert r.terminated
    assert not r.settlement_complete and not r.objective_endpoint_valid
    assert r.after.session.state.account.positions[0].quantity == 0
    assert r.after.session.state.account.collateral.quantities == (F(2), F(200))
    assert r.reward == 0


def test_episode_snapshot_rejects_forged_actor_count_and_opening_peak():
    p, t = _case()
    e = _episode(p, t)
    with pytest.raises(ValueError):
        replace(e, actor_steps=1)
    with pytest.raises(ValueError):
        replace(e, peak_equity=F(501), max_drawdown=F(1, 501))
    a = e.step((None,)).after
    with pytest.raises(ValueError):
        replace(a, actor_steps=2)
    with pytest.raises(ValueError):
        replace(a, max_drawdown=F(2))
