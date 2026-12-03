"""Shared clearing capital: exact native replay, real SQLite concurrency and restart."""

import multiprocessing as mp
import os
import sqlite3
from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_clearing import _pair as credit_pair
from tests.simulation.test_liquidation_clearing import (
    _adl_case,
    _flat_debt,
    _vault_case,
)


def _plan(*, limit=16):
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingBatchPlan,
        ClearingMember,
    )

    pair = _flat_debt()
    # Two genuinely different negative-wallet states (no aliasing).
    debtor2 = replace(
        pair.user, account=replace(pair.user.account, initial_wallet_quote=F(1100))
    )
    return ClearingBatchPlan(
        "POOL",
        (
            ClearingMember("A", pair.user),
            ClearingMember("B", debtor2),
            ClearingMember("FUND", pair.counterparty),
        ),
        max_operations=limit,
    )


def _request(head, key, user="A", cap=F(400)):
    from trade_rl.simulation.stateful.clearing_batch import ClearingRequest

    return ClearingRequest(key, head, user, "FUND", "flat_debt_payment", limit=cap)


def _registry(root, plan):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    return ClearingRegistry.create(root, plan, expected_plan_digest=plan.digest)


def test_shared_fund_cas_retry_and_restart(tmp_path):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    plan = _plan()
    root = tmp_path / "pool"
    store = _registry(root, plan)
    genesis = store.read(expected_head_digest=plan.digest)
    first = _request(genesis.head_digest, "ONE")
    a = store.commit(first, expected_request_digest=first.digest)
    assert a.after.member("A").account.wallet_quote == -605
    assert a.after.member("FUND").account.wallet_quote == 200
    stale = _request(genesis.head_digest, "TWO", "B")
    with pytest.raises(ValueError, match="stale"):
        store.commit(stale, expected_request_digest=stale.digest)
    second = _request(a.digest, "TWO", "B")
    b = store.commit(second, expected_request_digest=second.digest)
    assert b.after.member("B").account.wallet_quote == -705
    assert b.after.member("FUND").account.wallet_quote == 0
    assert b.after.total_equity_quote == genesis.total_equity_quote
    reopened = ClearingRegistry(root, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=b.digest) == b.after
    assert reopened.commit(first, expected_request_digest=first.digest) == a
    changed = replace(first, limit=F(300))
    with pytest.raises(ValueError, match="idempotency"):
        reopened.commit(changed, expected_request_digest=changed.digest)
    with pytest.raises(ValueError, match="head"):
        reopened.read(expected_head_digest=a.digest)
    exhausted = _request(b.digest, "THREE", "A")
    with pytest.raises(ValueError, match="fund"):
        reopened.commit(exhausted, expected_request_digest=exhausted.digest)
    assert reopened.read(expected_head_digest=b.digest) == b.after


def _worker(root, plan, request, ready, go, results):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    store = ClearingRegistry(root, plan, expected_plan_digest=plan.digest)
    ready.put(request.operation_id)
    if not go.wait(15):
        raise RuntimeError("process barrier timeout")
    try:
        result = store.commit(request, expected_request_digest=request.digest)
    except ValueError as error:
        results.put(("refused", str(error)))
    else:
        results.put(("committed", result.digest))


def test_real_process_concurrency_single_winner(tmp_path):
    plan = _plan()
    root = tmp_path / "pool"
    store = _registry(root, plan)
    ctx = mp.get_context("spawn")
    ready, results, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    requests = [_request(plan.digest, "ONE"), _request(plan.digest, "TWO", "B")]
    processes = [
        ctx.Process(target=_worker, args=(root, plan, r, ready, go, results))
        for r in requests
    ]
    try:
        for process in processes:
            process.start()
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"ONE", "TWO"}
        go.set()
        outcomes = [results.get(timeout=20), results.get(timeout=20)]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
        assert sorted(x[0] for x in outcomes) == ["committed", "refused"]
        assert "stale" in next(v for k, v in outcomes if k == "refused")
        head = next(v for k, v in outcomes if k == "committed")
        state = store.read(expected_head_digest=head)
        assert state.member("FUND").account.wallet_quote == 200
        assert state.sequence == 1
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def _crash_worker(root, plan, request):
    from trade_rl.evaluation import clearing_registry as api

    original = api._insert_commit

    def crash(*args):
        original(*args)
        os._exit(73)

    api._insert_commit = crash
    api.ClearingRegistry(root, plan, expected_plan_digest=plan.digest).commit(
        request, expected_request_digest=request.digest
    )


def test_process_exit_before_commit_recovers_both_accounts(tmp_path):
    plan = _plan()
    root = tmp_path / "pool"
    store = _registry(root, plan)
    request = _request(plan.digest, "CRASH")
    process = mp.get_context("spawn").Process(
        target=_crash_worker, args=(root, plan, request)
    )
    process.start()
    try:
        process.join(20)
        assert process.exitcode == 73
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
    # Read/write reopening recovers SQLite's rollback journal without inventing either leg.
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    reopened = ClearingRegistry(root, plan, expected_plan_digest=plan.digest)
    result = reopened.commit(request, expected_request_digest=request.digest)
    assert result.after.sequence == 1
    assert result.after.member("FUND").account.wallet_quote == 200
    assert store.read(expected_head_digest=result.digest) == result.after


def test_registry_tamper_and_capacity_fail_closed(tmp_path):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    plan = _plan(limit=1)
    root = tmp_path / "pool"
    store = _registry(root, plan)
    request = _request(plan.digest, "ONE")
    result = store.commit(request, expected_request_digest=request.digest)
    second = _request(result.digest, "TWO", "B")
    with pytest.raises(ValueError, match="operation bound"):
        store.commit(second, expected_request_digest=second.digest)
    assert store.read(expected_head_digest=result.digest) == result.after
    with pytest.raises(ValueError, match="plan"):
        ClearingRegistry(root, _plan(), expected_plan_digest=plan.digest)
    with sqlite3.connect(root / "clearing.sqlite") as connection:
        connection.execute("UPDATE journal SET digest=? WHERE sequence=1", ("a" * 64,))
    with pytest.raises(ValueError, match="replay"):
        store.read()
    with pytest.raises(ValueError, match="replay"):
        store.commit(request, expected_request_digest=request.digest)


def test_genesis_alias_and_mismatched_plan_refused(tmp_path):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import ClearingMember

    plan = _plan()
    with pytest.raises(ValueError, match="alias"):
        replace(
            plan,
            members=(
                plan.members[0],
                ClearingMember("B", plan.members[0].state),
                plan.members[-1],
            ),
        )
    with pytest.raises(ValueError, match="plan"):
        ClearingRegistry.create(tmp_path / "bad", plan, expected_plan_digest="f" * 64)
    assert not (tmp_path / "bad").exists()
    root = tmp_path / "pool"
    _registry(root, plan)
    with pytest.raises(FileExistsError):
        _registry(root, plan)


def test_credit_registry_consumes_native_units(tmp_path):
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingBatchPlan,
        ClearingMember,
        ClearingRequest,
    )

    pair = credit_pair()
    plan = ClearingBatchPlan(
        "CREDIT",
        (ClearingMember("BORROWER", pair.debtor), ClearingMember("FUND", pair.fund)),
    )
    store = _registry(tmp_path / "credit", plan)
    request = ClearingRequest(
        "PAY",
        plan.digest,
        "BORROWER",
        "FUND",
        "credit_payment",
        asset="AAA",
        limit=F(1, 4),
    )
    result = store.commit(request, expected_request_digest=request.digest)
    a = result.after.member("BORROWER").credit.account.balance("AAA")
    b = result.after.member("FUND").credit.account.balance("AAA")
    assert (a.interest, a.principal, b.free) == (F(1, 4), F(5), F(11, 4))
    assert result.after.total_equity_quote == plan.initial_snapshot().total_equity_quote
    assert store.read(expected_head_digest=result.digest) == result.after


def test_backstop_and_adl_registry_replay(tmp_path):
    from trade_rl.simulation.stateful.clearing_batch import (
        BackstopEvidence,
        ClearingBatchPlan,
        ClearingMember,
        ClearingRequest,
    )

    prior, book, pair = _vault_case(mark=F(700))
    plan = ClearingBatchPlan(
        "VAULT",
        (ClearingMember("FUND", pair.counterparty), ClearingMember("USER", pair.user)),
        backstops=(BackstopEvidence(prior, book),),
    )
    store = _registry(tmp_path / "vault", plan)
    request = ClearingRequest(
        "VAULT",
        plan.digest,
        "USER",
        "FUND",
        "scope_backstop",
        evidence_digest=book.digest,
    )
    result = store.commit(request, expected_request_digest=request.digest)
    assert result.after.member("USER").account.wallet_quote == 0
    assert result.after.member("FUND").account.positions[0].quantity == 1
    assert store.read(expected_head_digest=result.digest) == result.after
    pair, tape = _adl_case()
    plan = ClearingBatchPlan(
        "ADL",
        (ClearingMember("FUND", pair.counterparty), ClearingMember("USER", pair.user)),
        tapes=(tape,),
    )
    store = _registry(tmp_path / "adl", plan)
    request = ClearingRequest(
        "ADL",
        plan.digest,
        "USER",
        "FUND",
        "bilateral_adl",
        asset="BTC",
        limit=F(1, 10),
        evidence_digest=tape.digest,
    )
    result = store.commit(request, expected_request_digest=request.digest)
    assert result.after.member("USER").account.equity_quote == -70
    assert result.after.member("FUND").account.equity_quote == 1270
    assert store.read(expected_head_digest=result.digest) == result.after


def _committed_crash_worker(root, plan, request):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    ClearingRegistry(root, plan, expected_plan_digest=plan.digest).commit(
        request, expected_request_digest=request.digest
    )
    os._exit(74)


def test_process_exit_after_commit_exact_retry_is_idempotent(tmp_path):
    plan = _plan()
    root = tmp_path / "pool"
    store = _registry(root, plan)
    request = _request(plan.digest, "COMMITTED")
    process = mp.get_context("spawn").Process(
        target=_committed_crash_worker, args=(root, plan, request)
    )
    process.start()
    try:
        process.join(20)
        assert process.exitcode == 74
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
    head = store.read()
    assert head.sequence == 1
    result = store.commit(request, expected_request_digest=request.digest)
    assert result.after == head
    assert result.after.member("A").account.wallet_quote == -605
    assert result.after.member("FUND").account.wallet_quote == 200


def test_resealed_false_receipt_and_truncated_history_refused(tmp_path):
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest

    plan = _plan()
    root = tmp_path / "pool"
    store = _registry(root, plan)
    request = _request(plan.digest, "ONE")
    result = store.commit(request, expected_request_digest=request.digest)
    with sqlite3.connect(root / "clearing.sqlite") as connection:
        raw = connection.execute("SELECT payload FROM journal").fetchone()[0]
        value = strict_json_loads(raw.decode())
        value["receipt"]["cash_to_user_quote"] = "600"
        value["receipt_digest"] = content_digest(value["receipt"])
        connection.execute(
            "UPDATE journal SET payload=?, digest=?",
            (canonical_json_bytes(value), content_digest(value)),
        )
    with pytest.raises(ValueError, match="replay"):
        store.read()
    with sqlite3.connect(root / "clearing.sqlite") as connection:
        connection.execute("DELETE FROM journal")
    # A coherent old prefix cannot be distinguished without an external pin.
    with pytest.raises(ValueError, match="head"):
        store.read(expected_head_digest=result.digest)
    assert store.read(expected_head_digest=plan.digest).sequence == 0


def test_registry_schema_and_file_alias_refused(tmp_path):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    plan = _plan()
    root = tmp_path / "pool"
    store = _registry(root, plan)
    with sqlite3.connect(root / "clearing.sqlite") as connection:
        connection.execute("CREATE TABLE sqlitexshadow (a INTEGER)")
    with pytest.raises(ValueError, match="schema"):
        store.read()
    with sqlite3.connect(root / "clearing.sqlite") as connection:
        connection.execute("DROP TABLE sqlitexshadow")
    assert store.read(expected_head_digest=plan.digest).sequence == 0

    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "clearing.sqlite").hardlink_to(root / "clearing.sqlite")
    try:
        with pytest.raises(ValueError, match="unaliased"):
            ClearingRegistry(alias, plan, expected_plan_digest=plan.digest)
        with pytest.raises(ValueError, match="unaliased"):
            store.read()
    finally:
        (alias / "clearing.sqlite").unlink()
    assert store.read(expected_head_digest=plan.digest).sequence == 0


def test_two_backstops_share_vault_and_refuse_unfunded_second(tmp_path):
    from trade_rl.simulation.stateful.clearing_batch import (
        BackstopEvidence,
        ClearingBatchPlan,
        ClearingMember,
        ClearingRequest,
    )

    a_prior, a_book, a_pair = _vault_case(wallet=F(200), mark=F(700), fund=F(400))
    b_prior, b_book, b_pair = _vault_case(wallet=F(100), mark=F(700), fund=F(400))
    plan = ClearingBatchPlan(
        "VAULT",
        (
            ClearingMember("A", a_pair.user),
            ClearingMember("B", b_pair.user),
            ClearingMember("FUND", a_pair.counterparty),
        ),
        backstops=(
            BackstopEvidence(a_prior, a_book),
            BackstopEvidence(b_prior, b_book),
        ),
    )
    store = _registry(tmp_path / "vault", plan)
    a = ClearingRequest(
        "FIRST",
        plan.digest,
        "A",
        "FUND",
        "scope_backstop",
        evidence_digest=a_book.digest,
    )
    first = store.commit(a, expected_request_digest=a.digest)
    assert first.after.member("FUND").account.wallet_quote == 300
    assert first.after.member("FUND").account.positions[0].quantity == 1
    b = ClearingRequest(
        "SECOND",
        first.digest,
        "B",
        "FUND",
        "scope_backstop",
        evidence_digest=b_book.digest,
    )
    with pytest.raises(ValueError, match="vault"):
        store.commit(b, expected_request_digest=b.digest)
    assert store.read(expected_head_digest=first.digest) == first.after
    assert first.after.member("B") == b_pair.user


def test_invalid_request_and_mixed_clock_leave_genesis_unchanged(tmp_path):
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingMember,
        ClearingRequest,
    )

    plan = _plan()
    with pytest.raises(ValueError, match="clock"):
        replace(
            plan,
            members=(
                *plan.members[:-1],
                ClearingMember("FUND", replace(plan.members[-1].state, mark_index=2)),
            ),
        )
    store = _registry(tmp_path / "pool", plan)
    request = _request(plan.digest, "ONE")
    with pytest.raises(ValueError, match="request digest"):
        store.commit(request, expected_request_digest="a" * 64)
    with pytest.raises(ValueError, match="registered"):
        request = replace(request, fund_id="MISSING")
        store.commit(request, expected_request_digest=request.digest)
    wrong_kind = ClearingRequest(
        "WRONG", plan.digest, "A", "FUND", "credit_payment", asset="AAA", limit=F(1)
    )
    with pytest.raises(ValueError, match="product"):
        store.commit(wrong_kind, expected_request_digest=wrong_kind.digest)
    assert store.read(expected_head_digest=plan.digest).sequence == 0


def test_partition_sibling_is_not_external_clearing_fund(tmp_path):
    from tests.simulation.test_hyperliquid_isolated import (
        _market,
        _policy,
        _session_order,
        _settlement_session,
    )
    from tests.simulation.test_hyperliquid_local_account import HOUR
    from trade_rl.simulation.product_accounts.futures import FuturesAccount
    from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingBatchPlan,
        ClearingMember,
        ClearingRequest,
    )

    policy = _policy()
    events = [
        _market(policy, 0, HOUR - 5_000_000),
        _market(policy, 1, HOUR - 4_000_000),
        _market(policy, 2, HOUR - 3_000_000, btc=F(700), btc_capacity=F(0)),
        _market(policy, 3, HOUR - 2_000_000, btc=F(650), btc_capacity=F(2)),
    ]
    s = _session_order(_settlement_session(policy, events), "BTC", 2)
    s, _ = s.advance()
    terminal = s.settle_terminal(price_buffer_rate=F(1), fee_rate_ceiling=F(0))
    user = terminal.after.portfolio.scope_for_symbol("BTC")
    sibling = terminal.after.portfolio.scope_for_symbol("ETH")
    assert user.account.wallet_quote == -300 and sibling.account.wallet_quote == 600
    with pytest.raises(ValueError, match="owner"):
        ClearingMember("BTC", user)
    fund = FuturesMarginAccount.open(
        FuturesAccount.open(
            "USDC",
            F(150),
            tuple(p.contract for p in user.account.positions),
            tuple(p.mark_price for p in user.account.positions),
        ),
        dataset_id=user.dataset_id,
        mark_index=user.mark_index,
        mark_time_ns=user.mark_time_ns,
        hyperliquid_rules=user.hyperliquid_rules,
    )
    plan = ClearingBatchPlan(
        "SCOPES",
        (
            ClearingMember("BTC", user, owner_id="PORTFOLIO"),
            ClearingMember("ETH", sibling, owner_id="PORTFOLIO"),
            ClearingMember("FUND", fund),
        ),
    )
    store = _registry(tmp_path / "scope", plan)
    invalid = ClearingRequest(
        "SIBLING", plan.digest, "BTC", "ETH", "flat_debt_payment", limit=F(300)
    )
    with pytest.raises(ValueError, match="same owner"):
        store.commit(invalid, expected_request_digest=invalid.digest)
    request = ClearingRequest(
        "OUTSIDE", plan.digest, "BTC", "FUND", "flat_debt_payment", limit=F(300)
    )
    result = store.commit(request, expected_request_digest=request.digest)
    assert result.after.member("BTC").account.wallet_quote == -150
    assert result.after.member("ETH") == sibling
    assert result.after.member("FUND").account.wallet_quote == 0
    assert store.read(expected_head_digest=result.digest) == result.after
    assert result.after.members[0].owner_id == "PORTFOLIO"
    assert result.after.members[1].owner_id == "PORTFOLIO"
    # The verified registry commit remains usable by the original scope adapter;
    # it cannot turn an incomplete actor objective into a success.
    from trade_rl.simulation.product_accounts.liquidation_clearing import (
        FuturesClearingPair,
    )
    from trade_rl.simulation.stateful.hyperliquid_partition_clearing import (
        apply_partition_clearing,
    )

    pair = FuturesClearingPair("BTC", "FUND", user, fund)
    applied = apply_partition_clearing(
        terminal.after,
        "BTC",
        pair,
        result.receipt.payload(),
        expected_session_digest=terminal.after.digest,
        expected_pair_digest=pair.digest,
        expected_clearing_digest=result.receipt.digest,
    )
    assert applied.after.portfolio.scope_for_symbol("BTC") == result.after.member("BTC")
    assert applied.after.portfolio.scope_for_symbol("ETH") == sibling
    assert applied.payload()["objective_endpoint_authorized"] is False
