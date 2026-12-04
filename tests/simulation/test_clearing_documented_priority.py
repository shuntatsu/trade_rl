"""Public-document-derived clearing fixtures, not venue execution records."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_event import _market, _row
from tests.simulation.test_hyperliquid_local_account import HOUR, _local_rules, _state
from tests.simulation.test_liquidation_clearing import _adl_case
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount
from trade_rl.simulation.stateful.clearing_batch import (
    ClearingBatchPlan,
    ClearingClockRequest,
    ClearingMember,
    apply_clearing_request,
)


def cooldown_plan(*, same_owner=True, elapsed_ms=1000, first_capacity=F(1, 5)):
    rules = _local_rules(symbols=("BTC", "ETH"), tier_bound="1000000000")
    start = HOUR - 90_000_000_000
    partial = HOUR - 60_000_000_000
    later = partial + elapsed_ms * 1_000_000
    members = []
    tapes = []
    for symbol in ("BTC", "ETH"):
        local = replace(rules, assets=(rules.asset(symbol),))
        c = LinearContract(
            symbol, F(1), F(5), F(5), F(1, 2 * local.assets[0].tiers[0].max_leverage)
        )
        a = FuturesAccount.open(
            "USDC", F(12000), (c,), (F(60000),), collateral_scope="isolated"
        )
        a = a.fill(symbol, F(2), F(60000), F(0))
        s = FuturesMarginAccount.open(
            a, dataset_id="d" * 64, mark_time_ns=start, hyperliquid_rules=local
        )
        members.append(
            ClearingMember(symbol, s, owner_id="OWNER" if same_owner else symbol)
        )
        tape = HyperliquidEventTape(
            (
                _market(
                    s,
                    index=0,
                    stamp=start,
                    rows=(_row(symbol=symbol, mark=F(60000), fee=F(0)),),
                ),
                _market(
                    s,
                    index=1,
                    stamp=partial,
                    rows=(
                        _row(
                            symbol=symbol,
                            mark=F(54550 if symbol == "BTC" else 60000),
                            capacity=first_capacity,
                            fee=F(0),
                        ),
                    ),
                ),
                _market(
                    s,
                    index=2,
                    stamp=later,
                    rows=(
                        _row(
                            symbol=symbol,
                            mark=F(54550),
                            capacity=F(0 if symbol == "BTC" else 2),
                            fee=F(0),
                        ),
                    ),
                ),
            )
        )
        tapes.append(tape)
    return ClearingBatchPlan(
        "OWNER_CLOCK",
        tuple(members),
        tapes=tuple(tapes),
        clock_enabled=True,
        documented_priority=True,
    )


def advance(p, before, index):
    return apply_clearing_request(
        p, before, ClearingClockRequest(f"MARK{index}", before.head_digest, index)
    )


@pytest.mark.parametrize(
    "same_owner,elapsed_ms,first_capacity,expected",
    [
        (True, 1000, F(1, 5), F(-2)),
        (True, 29999, F(1, 5), F(-2)),
        (True, 30000, F(1, 5), F(-2, 5)),
        (False, 1000, F(1, 5), F(-2, 5)),
        (True, 1000, F(0), F(-2, 5)),
    ],
)
def test_documented_owner_wide_cooldown(
    same_owner, elapsed_ms, first_capacity, expected
):
    from trade_rl.simulation.product_accounts.liquidation import (
        verify_hyperliquid_book_liquidation_receipt,
    )

    p = cooldown_plan(
        same_owner=same_owner, elapsed_ms=elapsed_ms, first_capacity=first_capacity
    )
    a = advance(p, p.initial_snapshot(), 1)
    assert a.receipt.member_events[0][2].liquidation.requested_quantity == F(-2, 5)
    assert a.receipt.member_events[1][2].liquidation is None
    b = advance(p, a.after, 2)
    child = b.receipt.member_events[1][2]
    assert child.liquidation.requested_quantity == expected
    assert child.liquidation.filled_quantity == expected
    assert b.after.member("ETH").account.positions[0].quantity == 2 + expected
    assert b.receipt.mark_delta_quote == -10900
    assert b.receipt.execution_delta_quote == 0
    # Only the owner-derived context, not fabricated local liquidation
    # history, is passed to the native book verifier.
    prior = a.after.member("ETH").mark(
        (F(54550),), processing_index=2, mark_time_ns=child.after.mark_time_ns
    )
    book = child.liquidation
    assert (
        verify_hyperliquid_book_liquidation_receipt(
            prior, book.payload(), expected_digest=book.digest
        )
        == book
    )
    assert prior.hyperliquid_last_partial_ms is None
    if same_owner and first_capacity:
        assert book.owner_prior_partial_block_ms == (HOUR - 60_000_000_000) // 1_000_000
    else:
        assert book.owner_prior_partial_block_ms is None


def ranking_plan(*, tie=False, short_user=False):
    pair, tape = _adl_case(side=-1 if short_user else 1)
    high = replace(
        pair.counterparty,
        account=replace(pair.counterparty.account, initial_wallet_quote=F(400)),
    )
    low = pair.counterparty
    members = [
        ClearingMember("A_LOW", low),
        ClearingMember("USER", pair.user),
        ClearingMember("Z_HIGH", high),
    ]
    if tie:
        rules = pair.user.hyperliquid_rules
        first = tape.events[0]
        same = _state(
            wallet=F(800),
            quantity=F(2 if short_user else -2),
            leverage=5,
            timestamp=first.timestamp_ns,
            rules=rules,
        )
        same = same.mark(
            (pair.user.account.positions[0].mark_price,),
            processing_index=1,
            mark_time_ns=pair.user.mark_time_ns,
        )
        members.insert(1, ClearingMember("B_TIE", same))
    return ClearingBatchPlan(
        "RANK",
        tuple(members),
        tapes=(tape,),
        clock_enabled=True,
        documented_priority=True,
    )


@pytest.mark.parametrize("short_user", [False, True])
@pytest.mark.parametrize("tie", [False, True])
def test_documented_ranked_adl_uses_exact_priority_and_tie_break(short_user, tie):
    from trade_rl.simulation.stateful.clearing_batch import ClearingRankedAdlRequest

    p = ranking_plan(tie=tie, short_user=short_user)
    before = p.initial_snapshot()
    request = ClearingRankedAdlRequest(
        "RANKED", before.head_digest, "USER", "BTC", F(1, 10)
    )
    result = apply_clearing_request(p, before, request)
    expected = "B_TIE" if tie else "Z_HIGH"
    assert result.receipt.selected_account_id == expected
    assert result.receipt.ranking[0][0] == expected
    price = F(1300 if short_user else 700)
    assert result.receipt.ranking[0][1] == price / F(1000) * price / F(700)
    assert result.receipt.ranking[-1][1] == price / F(1000) * price / F(1300)
    assert result.after.member("A_LOW") == before.member("A_LOW")
    assert result.after.member("USER").account.equity_quote == -70
    assert result.after.total_equity_quote == before.total_equity_quote
    assert result.receipt.clearing.user_fills[0][2] == 1000
    assert result.receipt.clearing.after.counterparty_id == expected


def test_documented_mode_rejects_manual_adl_and_duplicate_owner_asset():
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingRankedAdlRequest,
        ClearingRequest,
    )

    p = ranking_plan()
    request = ClearingRequest(
        "BYPASS",
        p.digest,
        "USER",
        "A_LOW",
        "bilateral_adl",
        asset="BTC",
        limit=F(1, 10),
        evidence_digest=p.tapes[0].digest,
    )
    with pytest.raises(ValueError, match="ranked"):
        apply_clearing_request(p, p.initial_snapshot(), request)
    q = replace(p, documented_priority=False)
    with pytest.raises(ValueError, match="documented"):
        apply_clearing_request(
            q,
            q.initial_snapshot(),
            ClearingRankedAdlRequest("DISABLED", q.digest, "USER", "BTC", F(1, 10)),
        )
    with pytest.raises(ValueError, match="owner.*symbol|cross scopes for one owner"):
        replace(p, members=tuple(replace(m, owner_id="SAME") for m in p.members))


def test_documented_rank_is_recomputed_after_partial_adl():
    from trade_rl.simulation.stateful.clearing_batch import ClearingRankedAdlRequest

    plan = ranking_plan()
    q = ClearingRankedAdlRequest("FIRST", plan.digest, "USER", "BTC", F(1, 10))
    first = apply_clearing_request(plan, plan.initial_snapshot(), q)
    second = apply_clearing_request(
        plan,
        first.after,
        replace(q, operation_id="SECOND", expected_head_digest=first.digest),
    )
    assert second.receipt.selected_account_id == "Z_HIGH"
    assert second.receipt.ranking[0][1] == F(7, 10) * F(630, 670)
    assert second.receipt.ranking[0][1] < first.receipt.ranking[0][1]
    assert second.after.member("USER").account.equity_quote == -40
    assert second.after.total_equity_quote == plan.initial_snapshot().total_equity_quote


def test_documented_cooldown_only_applies_after_a_prior_row():
    p = cooldown_plan()
    eth = p.tapes[1]
    rows = tuple(
        replace(row, mark_price=F(54550), buy_price=F(54550), sell_price=F(54550))
        for row in eth.events[1].rows
    )
    eth = HyperliquidEventTape(
        (eth.events[0], replace(eth.events[1], rows=rows), eth.events[2])
    )
    p = replace(p, tapes=(p.tapes[0], eth))
    first = advance(p, p.initial_snapshot(), 1)
    assert [
        r.liquidation.requested_quantity for _, _, r in first.receipt.member_events
    ] == [F(-2, 5), F(-2, 5)]
    assert all(
        r.liquidation.owner_prior_partial_block_ms is None
        for _, _, r in first.receipt.member_events
    )


@pytest.mark.parametrize(
    "name,asset_id,decimals,bound,lo,hi",
    [
        ("BTC", 0, 5, 150_000_000, 40, 20),
        ("ETH", 1, 4, 100_000_000, 25, 15),
        ("SOL", 5, 2, 70_000_000, 20, 10),
        ("HYPE", 159, 2, 20_000_000, 10, 5),
        ("kPEPE", 15, 0, 20_000_000, 10, 5),
    ],
)
def test_pinned_public_mainnet_meta_and_independent_progressive_margin(
    name, asset_id, decimals, bound, lo, hi
):
    from pathlib import Path

    from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules

    # Actual read-only metadata bytes; artificial validity interval and
    # notionals for software conformance only, no historical trading replay.
    raw = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "hyperliquid"
        / "mainnet-meta-20261204.json"
    ).read_bytes()
    rules = HyperliquidRules.from_meta_bytes(
        raw,
        expected_sha256="8dbe94dff7c1b7c03f589a191d89f254cd82fd472612c4105f546d45be17075f",
        network="mainnet",
        observed_at_ns=0,
        valid_until_ns=100_000_000_000,
        symbols=(name,),
    )
    asset = rules.assets[0]
    assert (asset.asset_id, asset.lot_size) == (asset_id, F(1, 10**decimals))
    assert [(t.lower_notional, t.max_leverage) for t in asset.tiers] == [
        (F(0), lo),
        (F(bound), hi),
    ]
    for n in (F(bound - 1), F(bound), F(bound + 1), F(2 * bound)):
        expected = min(n, F(bound)) / (2 * lo) + max(n - bound, F(0)) / (2 * hi)
        for side in (-1, 1):
            actual = rules.margin(
                name, signed_notional=side * n, selected_leverage=5, at_ns=1
            )
            assert actual.initial_usdc == n / 5
            assert actual.maintenance_usdc == expected
            assert actual.max_leverage == (lo if n < bound else hi)


def test_owner_context_refuses_same_row_and_native_boolean():
    from trade_rl.simulation.product_accounts.liquidation import (
        simulate_hyperliquid_book_liquidation,
    )

    p = cooldown_plan()
    first = advance(p, p.initial_snapshot(), 1)
    eth = first.after.member("ETH")
    next_row = p.tapes[1].events[2]
    state = eth.mark(
        (F(54550),), processing_index=2, mark_time_ns=next_row.timestamp_ns
    )
    for invalid in (
        True,
        next_row.timestamp_ns // 1_000_000,
        next_row.timestamp_ns // 1_000_000 + 1,
    ):
        with pytest.raises(ValueError, match="prior block|native integer"):
            simulate_hyperliquid_book_liquidation(
                state,
                "ETH",
                execution_price=F(54550),
                max_executable_quantity=F(2),
                taker_fee_rate=F(0),
                owner_prior_partial_block_ms=invalid,
            )
