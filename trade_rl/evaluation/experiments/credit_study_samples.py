"""Exact fixed-capital event samples for already replay-verified credit outcomes.

A numeric summary is not an execution verifier or research authorization.
The Study orchestrator regenerates the actual actor/ledger receipts first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from statistics import median
from typing import Any

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.evaluation.comparison.bootstrap import moving_block_mean_test
from trade_rl.evaluation.experiments.contracts._common import (
    contract_non_negative_int,
    contract_non_negative_int_tuple,
    contract_positive_int,
)
from trade_rl.simulation.product_accounts._values import amount, fraction
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventPolicy,
    CreditEventState,
    _pin,
)
from trade_rl.simulation.product_accounts.credit_margin import CreditLimitPolicy
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.stateful.credit_session import (
    CreditTargetSession,
    CreditTargetSessionConfig,
)
from trade_rl.strategies.rl.credit_replay import _MAX_RECEIPT_BYTES, CreditPolicyReplay

MAX_SEEDS = 32
MAX_SEED_EVENT_ROWS = 1_000_000
MAX_BOOTSTRAP = 10_000
MAX_BOOTSTRAP_WORK = 10_000_000
_YEAR_NS = 365 * 86400 * 10**9


def require_seed_budget(
    *,
    seeds: int,
    intervals: int,
    n_bootstrap: int,
    bootstrap_seed: int,
    block_size_events: int,
) -> None:
    contract_positive_int(n_bootstrap, field="n_bootstrap", maximum=MAX_BOOTSTRAP)
    contract_non_negative_int(bootstrap_seed, field="bootstrap_seed")
    contract_positive_int(block_size_events, field="block_size_events")
    if (
        not 2 <= seeds <= MAX_SEEDS
        or intervals < 1
        or bootstrap_seed > 2**32 - 1
        or block_size_events > intervals
        or intervals * n_bootstrap > MAX_BOOTSTRAP_WORK
        or seeds * intervals > MAX_SEED_EVENT_ROWS
    ):
        raise ValueError("credit Study seed/event/bootstrap work exceeds bound")


def credit_event_rewards(
    replay: CreditPolicyReplay,
    *,
    tape: CreditEventTape,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
    published_dataset_artifact_digest: str | None = None,
) -> tuple[Fraction, ...]:
    """Join all ordinary and terminal event deltas to the original capital."""
    if type(replay) is not CreditPolicyReplay:
        raise ValueError("credit samples require native replay")
    native = CreditTargetSession(
        tape,
        policy,
        limits,
        config=config,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
        published_dataset_artifact_digest=published_dataset_artifact_digest,
    )
    first, last = tape.events[0], tape.events[-1]
    _pin(replay.environment_digest, "credit sample environment")
    _pin(replay.terminal_state_digest, "credit sample terminal state")
    if (
        type(replay.settlement_complete) is not bool
        or any(
            type(v) is not int
            for v in (replay.start_index, replay.end_index, replay.expected_end_index)
        )
        or type(replay.actions) is not tuple
        or type(replay.step_receipts) is not tuple
        or type(replay.step_digests) is not tuple
        or type(replay.terminal_state_bytes) is not bytes
        or replay.start_index != first.index
        or replay.expected_end_index != last.index
        or replay.end_index != last.index
        or len(replay.step_receipts) != len(replay.actions)
        or len(replay.step_receipts) != len(replay.step_digests)
        or not 1 <= len(replay.actions) < len(tape.events)
    ):
        raise ValueError("credit event sample endpoint or actor roster differs")
    if (
        any(type(raw) is not bytes for raw in replay.step_receipts)
        or len(replay.terminal_state_bytes) + sum(map(len, replay.step_receipts))
        > _MAX_RECEIPT_BYTES
    ):
        raise ValueError("credit event sample receipts exceed byte bound")
    amount(replay.total_reward, "credit sample total reward")
    amount(replay.final_equity_quote, "credit sample terminal equity")
    try:
        terminal = replay.terminal_state_payload
        state = CreditEventState.from_payload(
            terminal,
            expected_digest=replay.terminal_state_digest,
            policy=policy,
            expected_policy_digest=policy.digest,
        )
    except RecursionError as error:
        raise ValueError(
            "credit terminal state exceeds JSON recursion limit"
        ) from error
    ledger = state.account.credit.account
    balances = ledger.balances
    settled = (
        not state.account.order_book.active_orders
        and not balances[0].debt
        and not any(b.free or b.debt for b in balances[1:])
    )
    if (
        canonical_json_bytes(state.payload()) != replay.terminal_state_bytes
        or state.account.mark_index != last.index
        or state.account.dataset_id != last.dataset_id
        or state.timestamp_ns != last.timestamp_ns
        or state.annual_rates != last.next_annual_rates
        or state.hourly_interest_rates != last.hourly_interest_rates
        or state.account.credit.borrowing != last.borrowing
        or state.account.credit.policy.digest != limits.digest
        or tuple(b.mark_price_quote for b in balances[1:])
        != tuple(row.mark_price for row in last.rows)
        or ledger.equity_quote != replay.final_equity_quote
        or replay.settlement_complete is not settled
    ):
        raise ValueError("credit terminal ledger differs from replay")
    capital = config.initial_quote
    previous = native.state.digest
    session_digest = native.digest
    values: list[Fraction] = []
    terminal_started = False
    step_schema = (
        "local_credit_binance_weight_step_v1"
        if policy.binance_order_execution
        else "local_credit_weight_step_v1"
    )
    event_schema = (
        "local_credit_binance_order_event_receipt_v1"
        if policy.binance_order_execution
        else "local_credit_event_risk_receipt_v1"
    )
    for i, (raw, digest) in enumerate(
        zip(replay.step_receipts, replay.step_digests, strict=True)
    ):
        try:
            receipt = strict_json_loads(raw.decode("utf-8"))
            canonical = canonical_json_bytes(receipt) if type(receipt) is dict else None
        except RecursionError as error:
            raise ValueError(
                "credit actor receipt exceeds JSON recursion limit"
            ) from error
        final_step = i == len(replay.step_receipts) - 1
        if (
            type(receipt) is not dict
            or canonical != raw
            # The preceding equality proves raw is the canonical byte string.
            or sha256(raw).hexdigest() != digest
            or receipt.get("schema") != step_schema
            or receipt.get("session_digest") != session_digest
            or receipt.get("terminated") is not final_step
            or receipt.get("settlement_complete") is not (final_step and settled)
            or receipt.get("objective_endpoint_valid") is not (final_step and settled)
        ):
            raise ValueError("credit actor receipt differs from sample context")
        transitions = receipt.get("transitions")
        if (
            type(transitions) is not list
            or not transitions
            or (not final_step and len(transitions) != 1)
        ):
            raise ValueError("credit event transition roster differs")
        subtotal = Fraction(0)
        for j, transition in enumerate(transitions):
            if (
                type(transition) is not dict
                or type(transition.get("event")) is not dict
            ):
                raise ValueError("invalid credit native event receipt")
            expected_kind = (
                "terminal_settlement" if terminal_started or j else "actor_action"
            )
            if (
                j == 0
                and final_step
                and transition.get("kind") == "terminal_settlement"
            ):
                # A nonpositive observed equity may preempt the actor immediately.
                expected_kind = "terminal_settlement"
            event = transition["event"]
            offset = len(values) + 1
            if (
                offset >= len(tape.events)
                or transition.get("before_digest") != previous
                or transition.get("kind") != expected_kind
                or (expected_kind == "terminal_settlement" and not final_step)
                or event.get("schema")
                != (
                    event_schema.removesuffix("_v1") + "_fractional_terminal_v1"
                    if expected_kind == "terminal_settlement"
                    and config.terminal_fractional_settlement
                    else event_schema
                )
                or event.get("event_digest") != tape.event_digests[offset]
                or fraction(event.get("elapsed_years"), "event elapsed years")
                != Fraction(
                    tape.events[offset].timestamp_ns
                    - tape.events[offset - 1].timestamp_ns,
                    _YEAR_NS,
                )
            ):
                raise ValueError("credit event sample order, clock or chain differs")
            terminal_started = expected_kind == "terminal_settlement"
            after_digest = transition.get("after_digest")
            if type(after_digest) is not str:
                raise ValueError("credit transition lacks after-state digest")
            _pin(after_digest, "credit transition after-state")
            previous = after_digest
            delta = fraction(event.get("net_equity_delta_quote"), "event equity delta")
            reward = amount(delta / capital, "event fixed-capital reward")
            values.append(reward)
            subtotal = amount(subtotal + reward, "actor event subtotal")
        if receipt.get("after_digest") != previous or subtotal != fraction(
            receipt.get("reward"), "actor reward"
        ):
            raise ValueError("credit actor and event rewards do not reconcile")
    if (
        previous != replay.terminal_state_digest
        or len(values) != len(tape.events) - 1
        or sum(values, Fraction(0)) != replay.total_reward
        or replay.total_reward != (ledger.equity_quote - capital) / capital
    ):
        raise ValueError("credit event samples do not reconcile")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class CreditSeedSample:
    seed: int
    environment_digest: str
    total_reward: Fraction
    final_equity_quote: Fraction
    settlement_complete: bool
    terminal_state_digest: str
    event_rewards: tuple[Fraction, ...]

    def payload(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "total_reward": str(self.total_reward),
            "final_equity_quote": str(self.final_equity_quote),
            "full_window": True,
            "settlement_complete": self.settlement_complete,
            "terminal_state_digest": self.terminal_state_digest,
        }


def credit_seed_sample(
    seed: int,
    replay: CreditPolicyReplay,
    *,
    tape: CreditEventTape,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
    published_dataset_artifact_digest: str | None = None,
) -> CreditSeedSample:
    contract_non_negative_int(seed, field="PPO seed")
    if seed > 2**32 - 1:
        raise ValueError("credit seed exceeds runtime range")
    values = credit_event_rewards(
        replay,
        tape=tape,
        policy=policy,
        limits=limits,
        config=config,
        published_dataset_artifact_digest=published_dataset_artifact_digest,
    )
    return CreditSeedSample(
        seed,
        replay.environment_digest,
        replay.total_reward,
        replay.final_equity_quote,
        replay.settlement_complete,
        replay.terminal_state_digest,
        values,
    )


def summarize_credit_samples(
    tape: CreditEventTape,
    samples: tuple[CreditSeedSample, ...],
    *,
    n_bootstrap: int,
    bootstrap_seed: int,
    block_size_events: int,
) -> dict[str, Any]:
    seeds = contract_non_negative_int_tuple(
        tuple(s.seed for s in samples), field="PPO seeds", minimum_items=2
    )
    intervals = len(tape.events) - 1
    require_seed_budget(
        seeds=len(seeds),
        intervals=intervals,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        block_size_events=block_size_events,
    )
    if len({s.environment_digest for s in samples}) != 1 or any(
        len(s.event_rewards) != intervals for s in samples
    ):
        raise ValueError("credit seed evaluation context or event roster differs")
    summary: dict[str, Any] = {
        "status": "incomplete",
        "seed_roster": list(seeds),
        "seeds": [s.payload() for s in samples],
        "median_total_reward": None,
        "worst_seed": None,
        "worst_total_reward": None,
        "mean_median_event_increment": None,
        "bootstrap": None,
        "bootstrap_status": "invalid_endpoint",
    }
    if not all(s.settlement_complete for s in samples):
        return summary
    worst = min(samples, key=lambda s: (s.total_reward, s.seed))
    events = tuple(
        amount(median(column), "median event reward")
        for column in zip(*(s.event_rewards for s in samples), strict=True)
    )
    summary.update(
        {
            "status": "complete",
            "median_total_reward": str(
                amount(median(s.total_reward for s in samples), "median total reward")
            ),
            "worst_seed": worst.seed,
            "worst_total_reward": str(worst.total_reward),
            "mean_median_event_increment": str(
                amount(sum(events, Fraction(0)) / intervals, "mean median event reward")
            ),
        }
    )
    if (
        len(
            {
                b.timestamp_ns - a.timestamp_ns
                for a, b in zip(tape.events, tape.events[1:])
            }
        )
        != 1
    ):
        summary["bootstrap_status"] = "irregular_event_clock"
    elif intervals < 2 * block_size_events:
        summary["bootstrap_status"] = "fewer_than_two_blocks"
    else:
        result = moving_block_mean_test(
            tuple(float(x) for x in events),
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
            block_size=block_size_events,
        )
        summary["bootstrap"] = asdict(result)
        summary["bootstrap_status"] = "descriptive_fixed_capital_event_mean"
    return summary


def summarize_credit_seed_outcomes(
    outcomes: tuple[tuple[int, CreditPolicyReplay], ...],
    *,
    tape: CreditEventTape,
    policy: CreditEventPolicy,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
    n_bootstrap: int,
    bootstrap_seed: int,
    block_size_events: int,
    published_dataset_artifact_digest: str | None = None,
) -> dict[str, Any]:
    if type(outcomes) is not tuple or any(
        type(row) is not tuple or len(row) != 2 for row in outcomes
    ):
        raise ValueError("credit seed outcome roster differs")
    require_seed_budget(
        seeds=len(outcomes),
        intervals=len(tape.events) - 1,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        block_size_events=block_size_events,
    )
    samples = tuple(
        credit_seed_sample(
            seed,
            replay,
            tape=tape,
            policy=policy,
            limits=limits,
            config=config,
            published_dataset_artifact_digest=published_dataset_artifact_digest,
        )
        for seed, replay in outcomes
    )
    return summarize_credit_samples(
        tape,
        samples,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        block_size_events=block_size_events,
    )
