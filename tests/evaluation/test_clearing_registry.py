"""Shared clearing capital: exact native replay, real PostgreSQL concurrency and restart."""

import multiprocessing as mp
import os
import uuid
from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_clearing import _pair as credit_pair
from tests.simulation.test_liquidation_clearing import (
    _adl_case,
    _flat_debt,
    _vault_case,
)
from trade_rl.evaluation.clearing_registry import _connect


@pytest.fixture
def url():
    """Every integration test owns a fresh disposable dedicated database."""
    value = os.environ.get("TRADE_RL_TEST_CLEARING_URL")
    if not value:
        pytest.skip("dedicated clearing PostgreSQL test URL not set")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from trade_rl.evaluation.clearing_registry import (
        initialize_postgres_clearing_registry,
    )

    if conninfo_to_dict(value).get("dbname") != "clearing_registry":
        raise ValueError(
            "clearing integration requires its dedicated test server/database"
        )
    database = "clearing_registry_test_" + uuid.uuid4().hex
    with _connect(value) as connection:
        connection.execute(
            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database))
        )
    test_url = make_conninfo(value, dbname=database)
    try:
        initialize_postgres_clearing_registry(test_url)
        yield test_url
    finally:
        with psycopg.connect(value, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP DATABASE {}").format(sql.Identifier(database))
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


def _registry(url, plan):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    return ClearingRegistry.create(url, plan, expected_plan_digest=plan.digest)


def test_shared_fund_cas_retry_and_restart(url):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    plan = _plan()
    root = url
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


def test_real_process_concurrency_single_winner(url):
    plan = _plan()
    root = url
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


def test_process_exit_before_commit_recovers_both_accounts(url):
    plan = _plan()
    root = url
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
    # The disconnected backend aborts its uncommitted transaction.
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    reopened = ClearingRegistry(root, plan, expected_plan_digest=plan.digest)
    result = reopened.commit(request, expected_request_digest=request.digest)
    assert result.after.sequence == 1
    assert result.after.member("FUND").account.wallet_quote == 200
    assert store.read(expected_head_digest=result.digest) == result.after


def test_registry_tamper_and_capacity_fail_closed(url):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    plan = _plan(limit=1)
    root = url
    store = _registry(root, plan)
    request = _request(plan.digest, "ONE")
    result = store.commit(request, expected_request_digest=request.digest)
    second = _request(result.digest, "TWO", "B")
    with pytest.raises(ValueError, match="operation bound"):
        store.commit(second, expected_request_digest=second.digest)
    assert store.read(expected_head_digest=result.digest) == result.after
    with pytest.raises(ValueError, match="plan"):
        ClearingRegistry(root, _plan(), expected_plan_digest=plan.digest)
    with _connect(url) as connection:
        connection.execute(
            "UPDATE clearing_registry_v1.journal SET digest=%s WHERE batch_id=%s AND sequence=1",
            ("a" * 64, plan.batch_id),
        )
    with pytest.raises(ValueError, match="replay"):
        store.read()
    with pytest.raises(ValueError, match="replay"):
        store.commit(request, expected_request_digest=request.digest)


def test_genesis_alias_and_mismatched_plan_refused(url):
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
        ClearingRegistry.create(url, plan, expected_plan_digest="f" * 64)
    root = url
    _registry(root, plan)
    with pytest.raises(ValueError, match="already registered"):
        _registry(root, plan)


def test_credit_registry_consumes_native_units(url):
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
    store = _registry(url, plan)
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


def test_backstop_and_adl_registry_replay(url):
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
    store = _registry(url, plan)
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
        (
            ClearingMember("ADL_FUND", pair.counterparty),
            ClearingMember("ADL_USER", pair.user),
        ),
        tapes=(tape,),
    )
    store = _registry(url, plan)
    request = ClearingRequest(
        "ADL",
        plan.digest,
        "ADL_USER",
        "ADL_FUND",
        "bilateral_adl",
        asset="BTC",
        limit=F(1, 10),
        evidence_digest=tape.digest,
    )
    result = store.commit(request, expected_request_digest=request.digest)
    assert result.after.member("ADL_USER").account.equity_quote == -70
    assert result.after.member("ADL_FUND").account.equity_quote == 1270
    assert store.read(expected_head_digest=result.digest) == result.after


def _committed_crash_worker(root, plan, request):
    from trade_rl.evaluation.clearing_registry import ClearingRegistry

    ClearingRegistry(root, plan, expected_plan_digest=plan.digest).commit(
        request, expected_request_digest=request.digest
    )
    os._exit(74)


def test_process_exit_after_commit_exact_retry_is_idempotent(url):
    plan = _plan()
    root = url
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


def test_resealed_false_receipt_and_truncated_history_refused(url):
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest

    plan = _plan()
    root = url
    store = _registry(root, plan)
    request = _request(plan.digest, "ONE")
    result = store.commit(request, expected_request_digest=request.digest)
    with _connect(url) as connection:
        raw = connection.execute(
            "SELECT payload FROM clearing_registry_v1.journal WHERE batch_id=%s",
            (plan.batch_id,),
        ).fetchone()[0]
        value = strict_json_loads(raw.decode())
        value["receipt"]["cash_to_user_quote"] = "600"
        value["receipt_digest"] = content_digest(value["receipt"])
        connection.execute(
            "UPDATE clearing_registry_v1.journal SET payload=%s, digest=%s WHERE batch_id=%s",
            (canonical_json_bytes(value), content_digest(value), plan.batch_id),
        )
    with pytest.raises(ValueError, match="replay"):
        store.read()
    with _connect(url) as connection:
        connection.execute(
            "DELETE FROM clearing_registry_v1.journal WHERE batch_id=%s",
            (plan.batch_id,),
        )
    with pytest.raises(ValueError, match="replay"):
        store.read()
    with _connect(url) as connection:
        connection.execute(
            "UPDATE clearing_registry_v1.batches SET count=0,head=%s,total=0 WHERE id=%s",
            (plan.digest, plan.batch_id),
        )
    # A coherent old prefix cannot be distinguished without an external pin.
    with pytest.raises(ValueError, match="head"):
        store.read(expected_head_digest=result.digest)
    assert store.read(expected_head_digest=plan.digest).sequence == 0


def test_registry_schema_and_unlogged_storage_refused(url):
    plan = _plan()
    store = _registry(url, plan)
    with _connect(url) as connection:
        connection.execute("CREATE TABLE clearing_registry_v1.extra_table (a INTEGER)")
    with pytest.raises(ValueError, match="schema"):
        store.read()
    with _connect(url) as connection:
        connection.execute("DROP TABLE clearing_registry_v1.extra_table")
        connection.execute("ALTER TABLE clearing_registry_v1.journal SET UNLOGGED")
    with pytest.raises(ValueError, match="logged"):
        store.read()
    with _connect(url) as connection:
        connection.execute("ALTER TABLE clearing_registry_v1.journal SET LOGGED")
    with _connect(url) as connection:
        connection.execute(
            "ALTER TABLE clearing_registry_v1.claims DROP CONSTRAINT claims_opening_digest_key"
        )
    with pytest.raises(ValueError, match="key constraints"):
        store.read()
    with _connect(url) as connection:
        connection.execute(
            "ALTER TABLE clearing_registry_v1.claims ADD UNIQUE (opening_digest)"
        )
    assert store.read(expected_head_digest=plan.digest).sequence == 0


def test_two_backstops_share_vault_and_refuse_unfunded_second(url):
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
    store = _registry(url, plan)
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


def test_invalid_request_and_mixed_clock_leave_genesis_unchanged(url):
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
    store = _registry(url, plan)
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


def test_partition_sibling_is_not_external_clearing_fund(url):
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
    store = _registry(url, plan)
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


def _independent_plan(plan):
    from trade_rl.simulation.stateful.clearing_batch import ClearingMember

    members = []
    for member in plan.members:
        state = member.state
        state = replace(
            state,
            account=replace(
                state.account,
                initial_wallet_quote=state.account.initial_wallet_quote + F(7),
            ),
        )
        members.append(ClearingMember("OTHER-" + member.account_id, state))
    return replace(plan, batch_id="OTHER", members=tuple(members))


def test_database_global_capital_claims_and_atomic_creation(url):
    from trade_rl.simulation.stateful.clearing_batch import ClearingMember

    plan = _plan()
    store = _registry(url, plan)
    aliases = replace(
        plan,
        batch_id="ALIASED",
        members=tuple(
            ClearingMember("ALIAS-" + m.account_id, m.state) for m in plan.members
        ),
    )
    with pytest.raises(ValueError, match="capital already registered"):
        _registry(url, aliases)
    other = _independent_plan(plan)
    duplicate_identity = replace(
        other,
        batch_id="DUPLICATE",
        members=(ClearingMember("A", other.members[0].state), *other.members[1:]),
    )
    with pytest.raises(ValueError, match="capital already registered"):
        _registry(url, duplicate_identity)
    with _connect(url) as connection:
        assert connection.execute(
            "SELECT id FROM clearing_registry_v1.batches"
        ).fetchall() == [(plan.batch_id,)]
        assert connection.execute(
            "SELECT count(*) FROM clearing_registry_v1.claims"
        ).fetchone() == (3,)
    assert store.read(expected_head_digest=plan.digest).sequence == 0
    independent = _registry(url, other)
    assert independent.read(expected_head_digest=other.digest).sequence == 0


def test_independent_batch_not_blocked_by_frontier_lock(url):
    from concurrent.futures import ThreadPoolExecutor

    from trade_rl.simulation.stateful.clearing_batch import ClearingRequest

    plan = _plan()
    store = _registry(url, plan)
    other = _independent_plan(plan)
    independent = _registry(url, other)
    request = ClearingRequest(
        "ONE", other.digest, "OTHER-A", "OTHER-FUND", "flat_debt_payment", limit=F(400)
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        with _connect(url) as connection, connection.transaction():
            assert connection.execute(
                "SELECT id FROM clearing_registry_v1.batches WHERE id=%s FOR UPDATE",
                (plan.batch_id,),
            ).fetchone() == (plan.batch_id,)
            future = pool.submit(
                independent.commit, request, expected_request_digest=request.digest
            )
            result = future.result(timeout=8)
            assert result.after.member("OTHER-FUND").account.wallet_quote == 207
            # Read-only replay uses a consistent snapshot even while a writer holds a lock.
            assert store.read(expected_head_digest=plan.digest).sequence == 0
    assert independent.read(expected_head_digest=result.digest) == result.after


def test_connection_configuration_refuses_other_databases_without_connection(
    monkeypatch,
):
    import psycopg

    from trade_rl.evaluation.clearing_registry import URL_ENV, ClearingRegistry

    monkeypatch.setattr(
        psycopg,
        "connect",
        lambda *a, **kw: pytest.fail("unexpected database connection"),
    )
    for value in (
        "dbname=market_store_test",
        "dbname=ppo_evidence",
        "dbname=postgres",
        "dbname=clearing_registry_other",
    ):
        with pytest.raises(ValueError, match="separate clearing_registry"):
            _connect(value)
    monkeypatch.delenv(URL_ENV, raising=False)
    plan = _plan()
    store = ClearingRegistry(None, plan, expected_plan_digest=plan.digest)
    with pytest.raises(ValueError, match=URL_ENV):
        store.read()


def test_atomic_frontier_and_journal_abort_after_insert(url, monkeypatch):
    from trade_rl.evaluation import clearing_registry as api

    plan = _plan()
    store = _registry(url, plan)
    request = _request(plan.digest, "ONE")
    original = api._insert_commit

    def fail(connection, batch_id, result, raw):
        original(connection, batch_id, result, raw)
        raise RuntimeError("injected after journal insert")

    with monkeypatch.context() as patch:
        patch.setattr(api, "_insert_commit", fail)
        with pytest.raises(RuntimeError, match="injected"):
            store.commit(request, expected_request_digest=request.digest)
    assert store.read(expected_head_digest=plan.digest).sequence == 0
    with _connect(url) as connection:
        assert connection.execute(
            "SELECT count(*) FROM clearing_registry_v1.journal WHERE batch_id=%s",
            (plan.batch_id,),
        ).fetchone() == (0,)
    committed = store.commit(request, expected_request_digest=request.digest)
    assert committed.after.member("FUND").account.wallet_quote == 200


def test_clock_registry_native_history_restart_and_tamper(url):
    from tests.simulation.test_clearing_clock import _plan as clock_plan
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
        apply_clearing_request,
    )

    plan = clock_plan()
    store = _registry(url, plan)
    state = plan.initial_snapshot()
    committed = []

    def submit(request):
        nonlocal state
        expected = apply_clearing_request(plan, state, request)
        actual = store.commit(request, expected_request_digest=request.digest)
        assert actual == expected
        committed.append(actual)
        state = actual.after
        return actual

    first = submit(ClearingClockRequest("HOUR", state.head_digest, 1))
    submit(
        ClearingRequest(
            "PAY", state.head_digest, "A", "FUND", "flat_debt_payment", limit=F(80)
        )
    )
    book = state.current_backstops[0].book
    submit(
        ClearingRequest(
            "BACKSTOP",
            state.head_digest,
            "B",
            "FUND",
            "scope_backstop",
            evidence_digest=book.digest,
        )
    )
    last = submit(ClearingClockRequest("NEXT", state.head_digest, 2))
    reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=last.digest) == state
    assert state.member("FUND").account.wallet_quote == F(7191, 10)
    assert state.member("FUND").account.equity_quote == F(7691, 10)
    assert (
        reopened.commit(first.request, expected_request_digest=first.request.digest)
        == first
    )
    with pytest.raises(ValueError, match="idempotency"):
        wrong = replace(first.request, next_index=2)
        reopened.commit(wrong, expected_request_digest=wrong.digest)
    with pytest.raises(ValueError, match="stale"):
        old = ClearingClockRequest("OLD", first.digest, 2)
        reopened.commit(old, expected_request_digest=old.digest)
    # Re-seal the last row and database frontier consistently; only native
    # financial replay can expose the fabricated mark increment.
    with _connect(url) as connection, connection.transaction():
        raw = connection.execute(
            "SELECT payload FROM clearing_registry_v1.journal WHERE batch_id=%s AND sequence=%s",
            (plan.batch_id, last.sequence),
        ).fetchone()[0]
        value = strict_json_loads(raw.decode())
        value["receipt"]["mark_delta_quote"] = "100"
        value["receipt_digest"] = content_digest(value["receipt"])
        changed = canonical_json_bytes(value)
        digest = content_digest(value)
        connection.execute(
            "UPDATE clearing_registry_v1.journal SET payload=%s,digest=%s WHERE batch_id=%s AND sequence=%s",
            (changed, digest, plan.batch_id, last.sequence),
        )
        connection.execute(
            "UPDATE clearing_registry_v1.batches SET head=%s,total=total+%s WHERE id=%s",
            (digest, len(changed) - len(raw), plan.batch_id),
        )
    with pytest.raises(ValueError, match="replay"):
        reopened.read()
    with pytest.raises(ValueError, match="replay"):
        reopened.commit(first.request, expected_request_digest=first.request.digest)


def test_clock_and_payment_share_one_postgres_frontier(url):
    from tests.simulation.test_clearing_clock import _plan as clock_plan
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
        apply_clearing_request,
    )

    plan = clock_plan()
    store = _registry(url, plan)
    initial = ClearingClockRequest("HOUR", plan.digest, 1)
    first = store.commit(initial, expected_request_digest=initial.digest)
    requests = (
        ClearingClockRequest("CLOCK", first.digest, 2),
        ClearingRequest(
            "PAY", first.digest, "A", "FUND", "flat_debt_payment", limit=F(80)
        ),
    )
    expected = {
        r.operation_id: apply_clearing_request(plan, first.after, r) for r in requests
    }
    ctx = mp.get_context("spawn")
    ready, results, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    processes = [
        ctx.Process(target=_worker, args=(url, plan, r, ready, go, results))
        for r in requests
    ]
    try:
        for process in processes:
            process.start()
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"CLOCK", "PAY"}
        go.set()
        outcomes = [results.get(timeout=25), results.get(timeout=25)]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
        assert sorted(k for k, v in outcomes) == ["committed", "refused"]
        assert "stale" in next(v for k, v in outcomes if k == "refused")
        head = next(v for k, v in outcomes if k == "committed")
        winner = next(r for r in expected.values() if r.digest == head)
        assert store.read(expected_head_digest=head) == winner.after
        assert winner.after.sequence == 2
        loser = next(
            r for r in requests if r.operation_id != winner.request.operation_id
        )
        fresh = replace(loser, expected_head_digest=head)
        final = store.commit(fresh, expected_request_digest=fresh.digest)
        assert final.after.member("A").account.wallet_quote == -F(108, 5)
        assert final.after.member("FUND").account.wallet_quote == 920
        assert all(m.state.mark_index == 2 for m in final.after.members)
        assert store.read(expected_head_digest=final.digest) == final.after
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def test_clock_postgres_process_exit_before_commit_rolls_back_all_members(url):
    from tests.simulation.test_clearing_clock import _plan as clock_plan
    from trade_rl.simulation.stateful.clearing_batch import ClearingClockRequest

    plan = clock_plan()
    store = _registry(url, plan)
    request = ClearingClockRequest("CRASH", plan.digest, 1)
    process = mp.get_context("spawn").Process(
        target=_crash_worker, args=(url, plan, request)
    )
    process.start()
    try:
        process.join(20)
        assert process.exitcode == 73
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert store.read(expected_head_digest=plan.digest) == plan.initial_snapshot()
    result = store.commit(request, expected_request_digest=request.digest)
    assert result.after.member("A").account.funding_pnl_quote == -F(9, 10)
    assert result.after.member("B").account.funding_pnl_quote == -F(9, 10)
    assert result.after.member("A").account.wallet_quote == -F(508, 5)
    assert store.read(expected_head_digest=result.digest) == result.after


def test_credit_clock_postgres_repayment_interest_and_restart(url):
    from tests.simulation.test_clearing_product_clock import credit_plan
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
        apply_clearing_request,
    )

    plan = credit_plan()
    store = _registry(url, plan)
    state = plan.initial_snapshot()
    commits = []

    def submit(request):
        nonlocal state
        expected = apply_clearing_request(plan, state, request)
        result = store.commit(request, expected_request_digest=request.digest)
        assert result == expected
        commits.append(result)
        state = result.after
        return result

    submit(ClearingClockRequest("MARK2", state.head_digest, 2))
    first = submit(
        ClearingRequest(
            "PAY",
            state.head_digest,
            "A",
            "FUND",
            "credit_payment",
            asset="AAA",
            limit=F(1),
        )
    )
    submit(ClearingClockRequest("MARK3", state.head_digest, 3))
    submit(
        ClearingRequest(
            "PAY2",
            state.head_digest,
            "A",
            "FUND",
            "credit_payment",
            asset="AAA",
            limit=F(100),
        )
    )
    final = submit(ClearingClockRequest("MARK4", state.head_digest, 4))
    assert final.receipt.interest_delta_quote == -440
    assert state.member("FUND").credit.account.balance("AAA").free == 0
    assert state.member("A").credit.account.balance("AAA").principal == 4
    assert state.total_equity_quote == -4140
    reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=final.digest) == state
    assert (
        reopened.commit(first.request, expected_request_digest=first.request.digest)
        == first
    )
    assert reopened.read(expected_head_digest=final.digest) == state


def test_multi_clock_postgres_collateral_sale_shared_capacity_and_recovery(url):
    from tests.simulation.test_clearing_product_clock import multi_plan
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingCollateralSaleRequest,
    )

    plan = multi_plan()
    store = _registry(url, plan)
    a = ClearingClockRequest("MARK1", plan.digest, 1)
    r = store.commit(a, expected_request_digest=a.digest)
    a = ClearingClockRequest("MARK2", r.digest, 2)
    r = store.commit(a, expected_request_digest=a.digest)
    requests = tuple(
        ClearingCollateralSaleRequest(f"SALE{key}", r.digest, key, "BTC", F(2))
        for key in ("A", "B")
    )
    ctx = mp.get_context("spawn")
    ready, results, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    processes = [
        ctx.Process(target=_worker, args=(url, plan, q, ready, go, results))
        for q in requests
    ]
    try:
        for process in processes:
            process.start()
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"SALEA", "SALEB"}
        go.set()
        outcomes = [results.get(timeout=25), results.get(timeout=25)]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
        assert sorted(k for k, v in outcomes) == ["committed", "refused"]
        assert "stale" in next(v for k, v in outcomes if k == "refused")
        head = next(v for k, v in outcomes if k == "committed")
        state = store.read(expected_head_digest=head)
        sold = next(
            key
            for key in ("A", "B")
            if state.member(key).account.collateral.quantities[0] == 0
        )
        loser = "B" if sold == "A" else "A"
        assert state.member(loser).account.collateral.quantities[0] == 2
        q = ClearingCollateralSaleRequest("DOUBLE", head, loser, "BTC", F(1))
        with pytest.raises(ValueError, match="shared.*capacity"):
            store.commit(q, expected_request_digest=q.digest)
        assert store.read(expected_head_digest=head) == state
        q = ClearingClockRequest("MARK3", head, 3)
        advanced = store.commit(q, expected_request_digest=q.digest)
        q = ClearingCollateralSaleRequest(
            "NEXTSALE", advanced.digest, loser, "BTC", F(1)
        )
        sale = store.commit(q, expected_request_digest=q.digest)
        assert sale.after.member(loser).account.collateral.quantities[0] == 1
        # A process crash after the sale insert must not spend the remaining
        # one unit; the identical pinned request can then be committed once.
        q = ClearingCollateralSaleRequest("CRASH", sale.digest, loser, "BTC", F(1))
        child = ctx.Process(target=_crash_worker, args=(url, plan, q))
        child.start()
        try:
            child.join(20)
            assert child.exitcode == 73
        finally:
            if child.is_alive():
                child.terminate()
                child.join(5)
        reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
        assert reopened.read(expected_head_digest=sale.digest) == sale.after
        final = reopened.commit(q, expected_request_digest=q.digest)
        assert final.after.member(loser).account.collateral.quantities[0] == 0
        assert reopened.commit(q, expected_request_digest=q.digest) == final
        assert reopened.read(expected_head_digest=final.digest) == final.after
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def test_capital_lifecycle_postgres_topup_retirement_replay_and_claims(url):
    from tests.simulation.test_clearing_capital_lifecycle import funded_plan
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingCapitalTransferRequest,
        ClearingMembershipRequest,
    )

    plan = funded_plan()
    store = _registry(url, plan)
    before = store.read(expected_head_digest=plan.digest)
    q = _request(before.head_digest, "PAY", cap=F(600))
    paid = store.commit(q, expected_request_digest=q.digest)
    q = ClearingCapitalTransferRequest(
        "TOPUP", paid.digest, "RESERVE", "FUND", "USDT", F(250)
    )
    topup = store.commit(q, expected_request_digest=q.digest)
    q = ClearingMembershipRequest("RETIRE", topup.digest, "RESERVE", "retire")
    retired = store.commit(q, expected_request_digest=q.digest)
    reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=retired.digest) == retired.after
    assert (
        reopened.commit(topup.request, expected_request_digest=topup.request.digest)
        == topup
    )
    assert retired.after.lifecycle.retired_ids == ("RESERVE",)
    assert retired.after.member("FUND").account.wallet_quote == 250
    assert retired.after.member("RESERVE").account.wallet_quote == 0
    assert retired.after.total_equity_quote == before.total_equity_quote
    with _connect(url) as c:
        assert c.execute(
            "SELECT count(*) FROM clearing_registry_v1.claims WHERE batch_id=%s",
            (plan.batch_id,),
        ).fetchone() == (4,)
    # Retiring an identity does not release its claim or let its original
    # opening snapshot be enrolled in another batch.
    with pytest.raises(ValueError, match="capital already registered"):
        _registry(url, replace(plan, batch_id="OTHER"))
    # Reseal a false lifecycle state and frontier: native replay must refuse.
    with _connect(url) as c, c.transaction():
        raw = c.execute(
            "SELECT payload FROM clearing_registry_v1.journal WHERE batch_id=%s AND sequence=%s",
            (plan.batch_id, retired.sequence),
        ).fetchone()[0]
        value = strict_json_loads(raw.decode())
        value["lifecycle"]["retired_ids"] = []
        value["receipt"]["after"]["retired_ids"] = []
        value["receipt_digest"] = content_digest(value["receipt"])
        changed = canonical_json_bytes(value)
        digest = content_digest(value)
        c.execute(
            "UPDATE clearing_registry_v1.journal SET payload=%s,digest=%s WHERE batch_id=%s AND sequence=%s",
            (changed, digest, plan.batch_id, retired.sequence),
        )
        c.execute(
            "UPDATE clearing_registry_v1.batches SET head=%s,total=total+%s WHERE id=%s",
            (digest, len(changed) - len(raw), plan.batch_id),
        )
    with pytest.raises(ValueError, match="replay"):
        reopened.read()


def test_capital_lifecycle_postgres_activation_topup_race_and_crash(url):
    from tests.simulation.test_clearing_capital_lifecycle import funded_plan
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingCapitalTransferRequest,
        ClearingMembershipRequest,
    )

    plan = funded_plan()
    store = _registry(url, plan)
    q = ClearingCapitalTransferRequest(
        "CRASH", plan.digest, "RESERVE", "FUND", "USDT", F(50)
    )
    ctx = mp.get_context("spawn")
    child = ctx.Process(target=_crash_worker, args=(url, plan, q))
    child.start()
    try:
        child.join(20)
        assert child.exitcode == 73
    finally:
        if child.is_alive():
            child.terminate()
            child.join(5)
    assert store.read(expected_head_digest=plan.digest) == plan.initial_snapshot()
    first = store.commit(q, expected_request_digest=q.digest)
    requests = (
        ClearingCapitalTransferRequest(
            "DRAIN", first.digest, "RESERVE", "FUND", "USDT", F(200)
        ),
        ClearingMembershipRequest("ACTIVATE", first.digest, "RESERVE", "activate"),
    )
    ready, results, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    processes = [
        ctx.Process(target=_worker, args=(url, plan, r, ready, go, results))
        for r in requests
    ]
    try:
        for process in processes:
            process.start()
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"DRAIN", "ACTIVATE"}
        go.set()
        outcomes = [results.get(timeout=25), results.get(timeout=25)]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
        assert sorted(k for k, v in outcomes) == ["committed", "refused"]
        assert "stale" in next(v for k, v in outcomes if k == "refused")
        head = next(v for k, v in outcomes if k == "committed")
        reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
        state = reopened.read(expected_head_digest=head)
        if state.lifecycle.reserve_ids:
            assert state.member("RESERVE").account.wallet_quote == 0
            assert state.member("FUND").account.wallet_quote == 850
            bad = ClearingMembershipRequest("EMPTY", head, "RESERVE", "activate")
            with pytest.raises(ValueError, match="positive"):
                reopened.commit(bad, expected_request_digest=bad.digest)
        else:
            assert state.member("RESERVE").account.wallet_quote == 200
            assert state.member("FUND").account.wallet_quote == 650
            bad = ClearingCapitalTransferRequest(
                "ACTIVE", head, "RESERVE", "FUND", "USDT", F(200)
            )
            with pytest.raises(ValueError, match="reserve"):
                reopened.commit(bad, expected_request_digest=bad.digest)
        assert state.total_equity_quote == plan.initial_snapshot().total_equity_quote
        assert reopened.read(expected_head_digest=head) == state
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


def test_credit_capital_lifecycle_postgres_clock_and_in_kind_replenishment(url):
    from tests.simulation.test_clearing_capital_lifecycle import credit_funded_plan
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingCapitalTransferRequest,
        ClearingClockRequest,
        ClearingMembershipRequest,
        ClearingRequest,
    )

    plan = credit_funded_plan()
    store = _registry(url, plan)
    q = ClearingClockRequest("MARK2", plan.digest, 2)
    a = store.commit(q, expected_request_digest=q.digest)
    q = ClearingCapitalTransferRequest(
        "TOPUP", a.digest, "RESERVE", "FUND", "AAA", F(2)
    )
    b = store.commit(q, expected_request_digest=q.digest)
    q = ClearingRequest(
        "PAY", b.digest, "A", "FUND", "credit_payment", asset="AAA", limit=F(3)
    )
    c = store.commit(q, expected_request_digest=q.digest)
    q = ClearingClockRequest("MARK3", c.digest, 3)
    d = store.commit(q, expected_request_digest=q.digest)
    assert d.receipt.interest_delta_quote == -660
    q = ClearingCapitalTransferRequest(
        "CASH", d.digest, "RESERVE", "FUND", "USDT", F(700)
    )
    e = store.commit(q, expected_request_digest=q.digest)
    q = ClearingMembershipRequest("RETIRE", e.digest, "RESERVE", "retire")
    f = store.commit(q, expected_request_digest=q.digest)
    q = ClearingClockRequest("MARK4", f.digest, 4)
    g = store.commit(q, expected_request_digest=q.digest)
    assert g.receipt.interest_delta_quote == -330
    assert g.after.lifecycle.retired_ids == ("RESERVE",)
    assert g.after.member("RESERVE").credit.account.equity_quote == 0
    reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=g.digest) == g.after
    assert reopened.commit(b.request, expected_request_digest=b.request.digest) == b


def test_documented_owner_cooldown_postgres_replay(url):
    from tests.simulation.test_clearing_documented_priority import cooldown_plan
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import ClearingClockRequest

    plan = cooldown_plan()
    store = _registry(url, plan)
    q = ClearingClockRequest("MARK1", plan.digest, 1)
    first = store.commit(q, expected_request_digest=q.digest)
    q = ClearingClockRequest("MARK2", first.digest, 2)
    second = store.commit(q, expected_request_digest=q.digest)
    book = second.receipt.member_events[1][2].liquidation
    assert (
        book.owner_prior_partial_block_ms
        == first.after.member("BTC").hyperliquid_last_partial_ms
    )
    assert book.filled_quantity == -2 and book.requested_quantity == -2
    reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=second.digest) == second.after
    assert reopened.commit(q, expected_request_digest=q.digest) == second


def test_documented_ranked_adl_postgres_race_and_resealed_rank_refusal(url):
    from tests.simulation.test_clearing_documented_priority import ranking_plan
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingRankedAdlRequest,
        apply_clearing_request,
    )

    plan = ranking_plan(tie=True)
    _registry(url, plan)
    requests = tuple(
        ClearingRankedAdlRequest(k, plan.digest, "USER", "BTC", F(1, 10))
        for k in ("FIRST", "SECOND")
    )
    expected = {
        q.operation_id: apply_clearing_request(plan, plan.initial_snapshot(), q)
        for q in requests
    }
    ctx = mp.get_context("spawn")
    ready, results, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    processes = [
        ctx.Process(target=_worker, args=(url, plan, q, ready, go, results))
        for q in requests
    ]
    try:
        for proc in processes:
            proc.start()
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"FIRST", "SECOND"}
        go.set()
        outcomes = [results.get(timeout=25), results.get(timeout=25)]
        assert sorted(k for k, v in outcomes) == ["committed", "refused"]
        assert "stale" in next(v for k, v in outcomes if k == "refused")
        head = next(v for k, v in outcomes if k == "committed")
        winner = next(r for r in expected.values() if r.digest == head)
        assert winner.receipt.selected_account_id == "B_TIE"
        for proc in processes:
            proc.join(10)
            assert proc.exitcode == 0
        reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
        assert reopened.read(expected_head_digest=head) == winner.after
        assert (
            reopened.commit(
                winner.request, expected_request_digest=winner.request.digest
            )
            == winner
        )
        with _connect(url) as c, c.transaction():
            raw = c.execute(
                "SELECT payload FROM clearing_registry_v1.journal WHERE batch_id=%s AND sequence=1",
                (plan.batch_id,),
            ).fetchone()[0]
            value = strict_json_loads(raw.decode())
            value["receipt"]["ranking"].reverse()
            value["receipt_digest"] = content_digest(value["receipt"])
            changed = canonical_json_bytes(value)
            digest = content_digest(value)
            c.execute(
                "UPDATE clearing_registry_v1.journal SET payload=%s,digest=%s WHERE batch_id=%s AND sequence=1",
                (changed, digest, plan.batch_id),
            )
            c.execute(
                "UPDATE clearing_registry_v1.batches SET head=%s,total=total+%s WHERE id=%s",
                (digest, len(changed) - len(raw), plan.batch_id),
            )
        with pytest.raises(ValueError, match="replay"):
            reopened.read()
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(5)


def test_binance_hourly_clearing_postgres_replay_and_repayment(url):
    from tests.simulation.test_binance_credit_interest import hourly_clearing_plan
    from trade_rl.evaluation.clearing_registry import ClearingRegistry
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
    )

    plan = hourly_clearing_plan()
    store = _registry(url, plan)
    q = ClearingClockRequest("HOUR1", plan.digest, 2)
    first = store.commit(q, expected_request_digest=q.digest)
    assert first.receipt.interest_delta_quote == -1200
    assert first.after.member("A").credit.account.balance("AAA").interest == F(3, 2)
    q = ClearingRequest(
        "PAY", first.digest, "A", "FUND", "credit_payment", asset="AAA", limit=F(2)
    )
    paid = store.commit(q, expected_request_digest=q.digest)
    assert paid.receipt.principal_paid_units == F(1, 2)
    q = ClearingClockRequest("HOUR2", paid.digest, 3)
    second = store.commit(q, expected_request_digest=q.digest)
    assert second.receipt.interest_delta_quote == -495
    reopened = ClearingRegistry(url, plan, expected_plan_digest=plan.digest)
    assert reopened.read(expected_head_digest=second.digest) == second.after
    assert reopened.commit(q, expected_request_digest=q.digest) == second
    assert (
        reopened.commit(first.request, expected_request_digest=first.request.digest)
        == first
    )
    stale = ClearingClockRequest("OLD", second.digest, 3)
    with pytest.raises(ValueError, match="next"):
        reopened.commit(stale, expected_request_digest=stale.digest)
    assert reopened.read(expected_head_digest=second.digest) == second.after
