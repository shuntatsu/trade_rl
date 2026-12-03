"""Independent exact two-sided liquidation and finite recovery oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_event import _market, _row
from tests.simulation.test_hyperliquid_local_account import (
    HOUR,
    _mark,
    _simulate,
    _state,
)
from tests.simulation.test_product_accounts import _account, _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.futures import FuturesAccount
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount


def _pair(user, counterparty):
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        FuturesClearingPair,
    )

    return FuturesClearingPair("USER", "FUNDER", user, counterparty)


def _flat_debt():
    a = (
        _account()
        .fill("AAA", F(-10), F(100), F(0))
        .mark((F(200), F(200)))
        .fill("AAA", F(10), F(200), F(5))
    )
    user = FuturesMarginAccount.open(a, dataset_id="d" * 64, mark_index=1)
    fund = FuturesMarginAccount.open(
        FuturesAccount.open(
            "USDT", F(600), tuple(p.contract for p in a.positions), (F(200), F(200))
        ),
        dataset_id=user.dataset_id,
        mark_index=1,
    )
    return _pair(user, fund)


def test_funded_flat_debt_partial_payment_and_exhaustion():
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        pay_flat_futures_debt,
        verify_futures_clearing,
    )

    pair = _flat_debt()
    receipt = pay_flat_futures_debt(
        pair, max_payment_quote=F(400), expected_pair_digest=pair.digest
    )
    assert receipt.cash_to_user_quote == 400
    assert receipt.after.user.account.wallet_quote == -605
    assert receipt.after.counterparty.account.wallet_quote == 200
    assert receipt.after.user.account.realized_pnl_quote == -2000
    assert receipt.after.user.account.initial_capital_quote == 1000
    assert receipt.after.user.account.fees_quote == 5
    assert receipt.after.total_equity_quote == pair.total_equity_quote == -405
    assert not receipt.after.user.cash_settled
    assert (
        verify_futures_clearing(
            pair,
            receipt.payload(),
            expected_pair_digest=pair.digest,
            expected_digest=receipt.digest,
        )
        == receipt
    )
    r = pay_flat_futures_debt(
        receipt.after,
        max_payment_quote=F(1000),
        expected_pair_digest=receipt.after.digest,
    )
    assert r.cash_to_user_quote == 200 and r.after.user.account.wallet_quote == -405
    assert r.after.counterparty.account.wallet_quote == 0
    with pytest.raises(ValueError, match="fund"):
        pay_flat_futures_debt(
            r.after, max_payment_quote=F(1), expected_pair_digest=r.after.digest
        )
    for state in (r.after.user, r.after.counterparty):
        assert (
            FuturesMarginAccount.from_payload(
                state.payload(), expected_digest=state.digest
            )
            == state
        )
    bad = r.payload() | {"cash_to_user_quote": "1000"}
    with pytest.raises(ValueError):
        verify_futures_clearing(
            receipt.after,
            bad,
            expected_pair_digest=receipt.after.digest,
            expected_digest=content_digest(bad),
        )
    assert pair.user.account.wallet_quote == -1005


def test_flat_debt_cannot_use_unsettled_inventory_or_pending_cash():
    from tests.simulation.test_futures_multi_collateral import _open as multi
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        pay_flat_futures_debt,
    )

    pair = _flat_debt()
    with pytest.raises(ValueError, match="flat"):
        p = _pair(
            replace(
                pair.user, account=pair.user.account.fill("AAA", F(1), F(200), F(0))
            ),
            pair.counterparty,
        )
        pay_flat_futures_debt(p, max_payment_quote=F(1), expected_pair_digest=p.digest)
    with pytest.raises(ValueError, match="pending"):
        fund = pair.counterparty.reserve(
            _intent(pair.counterparty, 1, seq=1),
            price_ceiling=F(200),
            fee_rate_ceiling=F(0),
        )
        _pair(pair.user, fund)
    with pytest.raises(ValueError):
        pay_flat_futures_debt(
            pair, max_payment_quote=F(1), expected_pair_digest="a" * 64
        )
    # The native owned inventory has value even if its quote wallet is negative.
    m = multi()
    m = replace(
        m,
        account=m.account.fill("X", F(10), F(100), F(0)).fill("X", F(-10), F(50), F(0)),
    )
    fund = FuturesMarginAccount.open(
        FuturesAccount.open(
            "USDC", F(1000), tuple(p.contract for p in m.account.positions), (F(100),)
        ),
        dataset_id=m.dataset_id,
    )
    p = _pair(m, fund)
    with pytest.raises(ValueError, match="inventory"):
        pay_flat_futures_debt(
            p, max_payment_quote=F(1000), expected_pair_digest=p.digest
        )


def _vault_case(*, wallet=F(200), mark=F(810), fund=F(1000)):
    user = _mark(
        _state(wallet=wallet, quantity=F(1), leverage=5, timestamp=HOUR - 2_000_000),
        HOUR - 1_000_000,
        mark,
    )
    book = _simulate(user, capacity=F(0), price=mark, fee_rate=F(0))
    vault = _mark(
        _state(
            wallet=fund,
            leverage=5,
            timestamp=HOUR - 2_000_000,
            rules=user.hyperliquid_rules,
        ),
        HOUR - 1_000_000,
        mark,
    )
    return user, book, _pair(book.after, vault)


@pytest.mark.parametrize("mark,transfer", [(F(805), F(-5)), (F(700), F(100))])
def test_backstop_transfers_entire_remaining_scope_and_cash(mark, transfer):
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        transfer_backstop_scope,
        verify_futures_clearing,
    )

    prior, book, pair = _vault_case(mark=mark)
    assert book.backstop_threshold_crossed
    r = transfer_backstop_scope(
        pair,
        prior_liquidation=prior,
        book_receipt=book,
        expected_book_digest=book.digest,
        expected_pair_digest=pair.digest,
    )
    assert r.cash_to_user_quote == transfer
    assert r.after.user.account.wallet_quote == 0
    assert r.after.user.account.positions[0].quantity == 0
    assert r.after.counterparty.account.positions[0].quantity == 1
    assert r.after.counterparty.account.positions[0].entry_price == mark
    assert r.after.counterparty.account.wallet_quote == 1000 - transfer
    assert r.after.total_equity_quote == pair.total_equity_quote
    assert r.after.user.account.realized_pnl_quote == mark - 1000
    assert r.after.user.account.fees_quote == 0
    assert (
        verify_futures_clearing(
            pair,
            r.payload(),
            expected_pair_digest=pair.digest,
            expected_digest=r.digest,
            prior_liquidation=prior,
            book_receipt=book,
            expected_book_digest=book.digest,
        )
        == r
    )
    for state in (r.after.user, r.after.counterparty):
        assert (
            FuturesMarginAccount.from_payload(
                state.payload(),
                expected_digest=state.digest,
                hyperliquid_rules=state.hyperliquid_rules,
            )
            == state
        )


def test_backstop_refuses_unfunded_vault_and_unverified_or_healthy_book():
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        transfer_backstop_scope,
    )

    prior, book, pair = _vault_case(mark=F(700), fund=F(101))
    with pytest.raises(ValueError, match="vault"):
        transfer_backstop_scope(
            pair,
            prior_liquidation=prior,
            book_receipt=book,
            expected_book_digest=book.digest,
            expected_pair_digest=pair.digest,
        )
    prior, book, pair = _vault_case(mark=F(809))
    with pytest.raises(ValueError):
        transfer_backstop_scope(
            pair,
            prior_liquidation=prior,
            book_receipt=replace(book, backstop_threshold_crossed=True),
            expected_book_digest=book.digest,
            expected_pair_digest=pair.digest,
        )


def _adl_case(*, side=1, other_wallet=F(1000), counterparty_quantity=F(1)):
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape

    stamp = HOUR - 3_000_000
    before = _state(wallet=F(200), quantity=F(side), leverage=5, timestamp=stamp)
    mark = F(700 if side == 1 else 1300)
    other = _state(
        wallet=other_wallet,
        quantity=-side * counterparty_quantity,
        leverage=5,
        timestamp=stamp,
        rules=before.hyperliquid_rules,
    )
    user = _mark(before, stamp + 1_000_000, mark)
    other = _mark(other, stamp + 1_000_000, mark)
    tape = HyperliquidEventTape(
        (
            _market(before, stamp=stamp, rows=(_row(mark=F(1000)),), index=0),
            _market(before, stamp=stamp + 1_000_000, rows=(_row(mark=mark),), index=1),
            _market(user, stamp=stamp + 2_000_000, rows=(_row(mark=mark),), index=2),
        )
    )
    return _pair(user, other), tape


@pytest.mark.parametrize("side", [1, -1])
def test_adl_previous_mark_bilateral_reduction_and_conservation(side):
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        reduce_adl_pair,
        verify_futures_clearing,
    )

    pair, tape = _adl_case(side=side)
    r = reduce_adl_pair(
        pair,
        tape=tape,
        expected_tape_digest=tape.digest,
        asset="BTC",
        max_quantity=F(1),
        expected_pair_digest=pair.digest,
    )
    # The pinned synthetic BTC metadata has szDecimals=5. A deficit of
    # 100 and 300 quote/contract recovery need ceil(100 / 0.003) lots.
    assert pair.user.hyperliquid_rules.asset("BTC").lot_size == F(1, 100000)
    assert r.user_fills == (("BTC", -side * F(33334, 100000), F(1000)),)
    assert r.after.user.account.equity_quote == F(1, 500)
    assert r.after.counterparty.account.equity_quote == F(599999, 500)
    assert r.after.user.account.positions[0].quantity == side * F(66666, 100000)
    assert r.after.counterparty.account.positions[0].quantity == -side * F(
        66666, 100000
    )
    assert r.after.total_equity_quote == pair.total_equity_quote
    assert r.cash_to_user_quote == 0
    assert r.after.user.account.external_clearing_operations == 1
    assert r.after.counterparty.account.external_clearing_operations == 1
    assert r.after.user.account.net_external_clearing_quote == 0
    assert r.after.user.account.payload()["schema"].endswith("_external_clearing_v1")
    assert (
        verify_futures_clearing(
            pair,
            r.payload(),
            expected_pair_digest=pair.digest,
            expected_digest=r.digest,
            tape=tape,
            expected_tape_digest=tape.digest,
        )
        == r
    )
    with pytest.raises(ValueError, match="negative"):
        reduce_adl_pair(
            r.after,
            tape=tape,
            expected_tape_digest=tape.digest,
            asset="BTC",
            max_quantity=F(1),
            expected_pair_digest=r.after.digest,
        )


def test_adl_capacity_and_refuses_flat_or_nonprofitable_counterparty():
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        reduce_adl_pair,
    )

    pair, tape = _adl_case()
    r = reduce_adl_pair(
        pair,
        tape=tape,
        expected_tape_digest=tape.digest,
        asset="BTC",
        max_quantity=F(1, 10),
        expected_pair_digest=pair.digest,
    )
    assert r.after.user.account.equity_quote == -70
    assert r.after.counterparty.account.equity_quote == 1270
    bad = replace(
        pair.counterparty,
        account=pair.counterparty.account.fill("BTC", F(1), F(700), F(0)),
    )
    p = _pair(pair.user, bad)
    with pytest.raises(ValueError, match="opposite"):
        reduce_adl_pair(
            p,
            tape=tape,
            expected_tape_digest=tape.digest,
            asset="BTC",
            max_quantity=F(1),
            expected_pair_digest=p.digest,
        )
    with pytest.raises(ValueError, match="tape"):
        reduce_adl_pair(
            pair,
            tape=tape,
            expected_tape_digest="a" * 64,
            asset="BTC",
            max_quantity=F(1),
            expected_pair_digest=pair.digest,
        )


def test_pair_checkpoint_and_full_debt_payment_never_creates_surplus():
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        FuturesClearingPair,
        pay_flat_futures_debt,
    )

    old = _flat_debt()
    fund = replace(
        old.counterparty,
        account=replace(old.counterparty.account, initial_wallet_quote=F(1200)),
    )
    pair = _pair(old.user, fund)
    result = pay_flat_futures_debt(
        pair, max_payment_quote=F(2000), expected_pair_digest=pair.digest
    )
    assert result.cash_to_user_quote == 1005
    assert (
        result.after.user.cash_settled and result.after.user.account.wallet_quote == 0
    )
    assert result.after.counterparty.account.wallet_quote == 195
    assert (
        FuturesClearingPair.from_payload(
            result.after.payload(), expected_digest=result.after.digest
        )
        == result.after
    )
    with pytest.raises(ValueError, match="negative wallet"):
        pay_flat_futures_debt(
            result.after,
            max_payment_quote=F(1),
            expected_pair_digest=result.after.digest,
        )
    with pytest.raises(ValueError, match="digest"):
        pay_flat_futures_debt(
            result.after, max_payment_quote=F(1), expected_pair_digest=pair.digest
        )


@pytest.mark.parametrize("all_isolated", [False, True])
def test_partition_external_recovery_does_not_use_other_scopes(all_isolated):
    from tests.simulation.test_hyperliquid_isolated import (
        _market,
        _policy,
        _session_order,
        _settlement_session,
    )
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        pay_flat_futures_debt,
    )
    from trade_rl.simulation.stateful.hyperliquid_partition_clearing import (
        apply_partition_clearing,
        verify_partition_clearing,
    )

    p = _policy(all_isolated=all_isolated)
    events = [
        _market(p, 0, HOUR - 5_000_000),
        _market(p, 1, HOUR - 4_000_000),
        _market(p, 2, HOUR - 3_000_000, btc=F(700), btc_capacity=F(0)),
        _market(p, 3, HOUR - 2_000_000, btc=F(650), btc_capacity=F(2)),
    ]
    session = _session_order(_settlement_session(p, events), "BTC", 2)
    session, _ = session.advance()
    terminal = session.settle_terminal(price_buffer_rate=F(1), fee_rate_ceiling=F(0))
    before = terminal.after
    user = before.portfolio.scope_for_symbol("BTC")
    other = before.portfolio.scope_for_symbol("ETH")
    fund = FuturesMarginAccount.open(
        FuturesAccount.open(
            "USDC",
            F(150),
            tuple(pos.contract for pos in user.account.positions),
            tuple(pos.mark_price for pos in user.account.positions),
        ),
        dataset_id=user.dataset_id,
        mark_index=user.mark_index,
        mark_time_ns=user.mark_time_ns,
        hyperliquid_rules=user.hyperliquid_rules,
    )
    pair = _pair(user, fund)
    result = pay_flat_futures_debt(
        pair, max_payment_quote=F(1000), expected_pair_digest=pair.digest
    )
    r = apply_partition_clearing(
        before,
        "BTC",
        pair,
        result.payload(),
        expected_session_digest=before.digest,
        expected_pair_digest=pair.digest,
        expected_clearing_digest=result.digest,
    )
    assert r.after.portfolio.realized_debt_quote == 150
    assert r.after.portfolio.equity_quote == 450
    assert r.after.portfolio.scope_for_symbol("ETH") == other
    assert r.after.portfolio.unallocated_quote == before.portfolio.unallocated_quote
    assert r.clearing.after.counterparty.account.wallet_quote == 0
    assert r.external_equity_delta_quote == 150 and not r.after.cash_settled
    assert terminal.reward == -F(7, 10) and terminal.after == before

    with pytest.raises(ValueError, match="external clearing"):
        from tests.simulation.test_hyperliquid_partition_risk import _config
        from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
            HyperliquidPartitionEpisode,
            HyperliquidPartitionEpisodeConfig,
        )

        HyperliquidPartitionEpisode(
            r.after,
            HyperliquidPartitionEpisodeConfig(_config(), 1),
            F(1000),
            F(7, 10),
            2,
            "actor_window",
        )
    assert (
        verify_partition_clearing(
            before,
            pair,
            r.payload(),
            expected_session_digest=before.digest,
            expected_pair_digest=pair.digest,
            expected_clearing_digest=result.digest,
            expected_digest=r.digest,
        )
        == r
    )
    assert (
        type(before).from_payload(
            r.after.payload(),
            tape=before._tape,
            policy=p,
            expected_tape_digest=before._tape.digest,
            expected_policy_digest=p.digest,
            expected_digest=r.after.digest,
        )
        == r.after
    )
    with pytest.raises(ValueError, match="scope"):
        apply_partition_clearing(
            before,
            "ETH",
            pair,
            result.payload(),
            expected_session_digest=before.digest,
            expected_pair_digest=pair.digest,
            expected_clearing_digest=result.digest,
        )
    bad = r.payload() | {"external_equity_delta_quote": "0"}
    with pytest.raises(ValueError):
        verify_partition_clearing(
            before,
            pair,
            bad,
            expected_session_digest=before.digest,
            expected_pair_digest=pair.digest,
            expected_clearing_digest=result.digest,
            expected_digest=content_digest(bad),
        )


def test_backstop_all_cross_positions_after_partial_book_and_fee():
    from tests.simulation.test_hyperliquid_local_account import DATASET, _local_rules
    from trade_rl.simulation.product_accounts.futures import LinearContract
    from trade_rl.simulation.product_accounts.liquidation import (
        simulate_hyperliquid_book_liquidation,
    )
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        transfer_backstop_scope,
    )

    rules = _local_rules(symbols=("BTC", "ETH"))
    contracts = tuple(
        LinearContract(a.name, F(1), F(5), F(5), F(1, 2 * a.tiers[0].max_leverage))
        for a in rules.assets
    )

    def make(wallet, positions):
        a = FuturesAccount.open("USDC", F(wallet), contracts, (F(1000), F(100)))
        for name, q, price in positions:
            a = a.fill(name, q, price, F(0))
        s = FuturesMarginAccount.open(
            a,
            dataset_id=DATASET,
            hyperliquid_rules=rules,
            mark_time_ns=HOUR - 2_000_000,
        )
        return s.mark(
            (F(700), F(90)), processing_index=1, mark_time_ns=HOUR - 1_000_000
        )

    user = make(200, (("BTC", F(1), F(1000)), ("ETH", F(-2), F(100))))
    vault = make(1000, ())
    book = simulate_hyperliquid_book_liquidation(
        user,
        "BTC",
        execution_price=F(700),
        max_executable_quantity=F(1, 10),
        taker_fee_rate=F(1, 1000),
    )
    assert book.filled_quantity == -F(1, 10) and book.ordinary_fee_quote == F(7, 100)
    pair = _pair(book.after, vault)
    r = transfer_backstop_scope(
        pair,
        prior_liquidation=user,
        book_receipt=book,
        expected_book_digest=book.digest,
        expected_pair_digest=pair.digest,
    )
    assert r.cash_to_user_quote == F(8007, 100)
    assert tuple(p.quantity for p in r.after.user.account.positions) == (0, 0)
    assert tuple(p.quantity for p in r.after.counterparty.account.positions) == (
        F(9, 10),
        F(-2),
    )
    assert r.after.user.account.realized_pnl_quote == -280
    assert r.after.user.account.fees_quote == F(7, 100)
    assert r.after.counterparty.account.wallet_quote == F(91993, 100)
    assert r.after.total_equity_quote == pair.total_equity_quote
    assert r.after.user.cash_settled


def test_vault_tier_and_funding_barrier_fail_closed():
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        transfer_backstop_scope,
    )

    user = _mark(
        _state(wallet=F(400), quantity=F(2), leverage=5, timestamp=HOUR - 2_000_000),
        HOUR - 1_000_000,
        F(800),
    )
    book = _simulate(user, capacity=F(0), price=F(800), fee_rate=F(0))
    vault = _mark(
        _state(
            wallet=F(10000),
            leverage=10,
            timestamp=HOUR - 2_000_000,
            rules=user.hyperliquid_rules,
        ),
        HOUR - 1_000_000,
        F(800),
    )
    pair = _pair(book.after, vault)
    with pytest.raises(ValueError, match="tier leverage"):
        transfer_backstop_scope(
            pair,
            prior_liquidation=user,
            book_receipt=book,
            expected_book_digest=book.digest,
            expected_pair_digest=pair.digest,
        )
    with pytest.raises(ValueError, match="funding"):
        _pair(_mark(user, HOUR, F(800)), _mark(vault, HOUR, F(800)))


def test_partition_backstop_and_adl_use_exact_current_scope():
    from tests.simulation.test_hyperliquid_isolated import (
        _market,
        _policy,
        _session_order,
        _settlement_session,
    )
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        reduce_adl_pair,
        transfer_backstop_scope,
    )
    from trade_rl.simulation.stateful.hyperliquid_partition_clearing import (
        apply_partition_clearing,
        project_partition_clearing_tape,
    )

    p = _policy()
    events = [
        _market(p, 0, HOUR - 5_000_000),
        _market(p, 1, HOUR - 4_000_000),
        _market(p, 2, HOUR - 3_000_000, btc=F(650), btc_capacity=F(0)),
        _market(p, 3, HOUR - 2_000_000, btc=F(650)),
    ]
    s = _session_order(_settlement_session(p, events), "BTC", 2)
    s, _ = s.advance()
    prior = s.portfolio.scope_for_symbol("BTC").mark(
        (F(650),), processing_index=2, mark_time_ns=events[2].timestamp_ns
    )
    s, event = s.advance()
    book = event.results[p.scope_ids.index("isolated:BTC")].liquidation
    assert (
        book.after == s.portfolio.scope_for_symbol("BTC")
        and book.backstop_threshold_crossed
    )
    other = s.portfolio.scope_for_symbol("ETH")

    def fund(short):
        a = FuturesAccount.open(
            "USDC",
            F(1000),
            tuple(x.contract for x in prior.account.positions),
            (F(1000),),
        )
        if short:
            a = a.fill("BTC", F(-2), F(1000), F(0))
        a = a.mark((F(650),))
        return FuturesMarginAccount.open(
            a,
            dataset_id=prior.dataset_id,
            mark_index=2,
            mark_time_ns=events[2].timestamp_ns,
            hyperliquid_rules=prior.hyperliquid_rules,
        )

    pair = _pair(book.after, fund(False))
    backstop = transfer_backstop_scope(
        pair,
        prior_liquidation=prior,
        book_receipt=book,
        expected_book_digest=book.digest,
        expected_pair_digest=pair.digest,
    )
    r = apply_partition_clearing(
        s,
        "BTC",
        pair,
        backstop.payload(),
        expected_session_digest=s.digest,
        expected_pair_digest=pair.digest,
        expected_clearing_digest=backstop.digest,
        prior_liquidation=prior,
        book_receipt=book,
        expected_book_digest=book.digest,
    )
    assert r.external_equity_delta_quote == 300
    assert r.after.portfolio.scope_for_symbol("ETH") == other
    pair = _pair(book.after, fund(True))
    tape = project_partition_clearing_tape(s, "BTC", expected_session_digest=s.digest)
    adl = reduce_adl_pair(
        pair,
        tape=tape,
        expected_tape_digest=tape.digest,
        asset="BTC",
        max_quantity=F(1, 2),
        expected_pair_digest=pair.digest,
    )
    r = apply_partition_clearing(
        s,
        "BTC",
        pair,
        adl.payload(),
        expected_session_digest=s.digest,
        expected_pair_digest=pair.digest,
        expected_clearing_digest=adl.digest,
    )
    assert r.external_equity_delta_quote == 175
    assert r.after.portfolio.scope_for_symbol("BTC").account.equity_quote == -125
    assert r.after.portfolio.scope_for_symbol("ETH") == other
    assert r.after.portfolio.unallocated_quote == s.portfolio.unallocated_quote
