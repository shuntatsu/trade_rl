"""Fixed-capital paired samples from exact native collateral episode replays.

One sample per observed interval. A conversion at row k is attributed to the
interval ending at k, including final-row conversions. The native episode
replays every submitted action; this module does not simulate financial state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import median
from typing import Any

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.comparison.bootstrap import moving_block_mean_test
from trade_rl.evaluation.experiments.contracts._common import (
    contract_non_negative_int,
    contract_non_negative_int_tuple,
)
from trade_rl.evaluation.experiments.credit_study_samples import (
    MAX_SEEDS,
    require_seed_budget,
)
from trade_rl.simulation.product_accounts._values import ZERO, amount
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_event import (
    MultiCollateralEventPolicy,
    MultiCollateralEventResult,
)
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.stateful.multi_collateral_episode import (
    MultiCollateralEpisode,
    MultiCollateralEpisodeConfig,
)
from trade_rl.simulation.stateful.multi_collateral_session import MultiCollateralSession
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.multi_collateral_actions import (
    CollateralAllocationActionGrid,
    flat_derivatives_action,
    joint_targets,
)
from trade_rl.strategies.rl.multi_collateral_replay import (
    _MAX_RECEIPT_BYTES,
    MultiCollateralPolicyReplay,
)

# The generic numeric work budget is shared with the earlier credit cohort
# without changing the older product's exact-source identity.
__all__ = [
    "MAX_SEEDS",
    "require_seed_budget",
    "MultiCollateralSeedSample",
    "multi_collateral_event_rewards",
    "multi_collateral_seed_sample",
    "summarize_multi_collateral_samples",
]


def multi_collateral_event_rewards(
    replay: MultiCollateralPolicyReplay,
    *,
    tape: MultiCollateralEventTape,
    policy: MultiCollateralEventPolicy,
    config: MultiCollateralEpisodeConfig,
    exposure_grid: ExposureActionGrid,
    expected_environment_digest: str,
    published_dataset_artifact_digest: str | None = None,
    allocation_grid: CollateralAllocationActionGrid | None = None,
) -> tuple[Fraction, ...]:
    """Regenerate receipts from codes and reconcile marked equity by interval."""
    _pin(expected_environment_digest, "multi-collateral sample environment")
    if (
        type(replay) is not MultiCollateralPolicyReplay
        or type(tape) is not MultiCollateralEventTape
        or type(policy) is not MultiCollateralEventPolicy
        or type(config) is not MultiCollateralEpisodeConfig
        or type(exposure_grid) is not ExposureActionGrid
        or exposure_grid.symbols != policy.symbols
        or (config.allocation is None) != (allocation_grid is None)
        or (
            allocation_grid is not None
            and (
                type(allocation_grid) is not CollateralAllocationActionGrid
                or allocation_grid.assets != policy.collateral.symbols
            )
        )
    ):
        raise ValueError("multi-collateral sample context differs")
    _pin(replay.environment_digest, "multi-collateral replay environment")
    if replay.environment_digest != expected_environment_digest:
        raise ValueError("multi-collateral sample environment differs")
    _pin(replay.terminal_state_digest, "multi-collateral sample terminal state")
    first, last = tape.events[0], tape.events[-1]
    if (
        type(replay.settlement_complete) is not bool
        or any(
            type(v) is not int
            for v in (replay.start_index, replay.expected_end_index, replay.end_index)
        )
        or replay.start_index != first.index
        or replay.end_index != last.index
        or replay.expected_end_index != last.index
        or type(replay.actions) is not tuple
        or type(replay.step_receipts) is not tuple
        or type(replay.step_digests) is not tuple
        or type(replay.terminal_state_bytes) is not bytes
        or not 1
        <= len(replay.actions)
        <= last.index - first.index - config.terminal_reserve_events
        or len(replay.actions) != len(replay.step_receipts)
        or len(replay.actions) != len(replay.step_digests)
    ):
        raise ValueError("multi-collateral sample endpoint or actor roster differs")
    if (
        any(type(raw) is not bytes for raw in replay.step_receipts)
        or sum(map(len, replay.step_receipts)) + len(replay.terminal_state_bytes)
        > _MAX_RECEIPT_BYTES
    ):
        raise ValueError("multi-collateral sample receipt byte bound exceeded")
    amount(replay.total_reward, "sample total reward")
    amount(replay.final_equity_quote, "sample terminal equity")
    episode = MultiCollateralEpisode.open(
        MultiCollateralSession.open(
            tape,
            policy,
            expected_tape_digest=tape.digest,
            expected_policy_digest=policy.digest,
            published_dataset_artifact_digest=published_dataset_artifact_digest,
        ),
        config=config,
    )
    capital = episode.session.state.account.initial_capital_quote
    equity = capital
    values: list[Fraction] = []

    def append_event(event: MultiCollateralEventResult) -> None:
        nonlocal equity
        offset = len(values) + 1
        if (
            offset >= len(tape.events)
            or event.event_digest != tape.event_digests[offset]
            or event.after.mark_index != first.index + offset
            or event.after.account.initial_capital_quote != capital
        ):
            raise ValueError("multi-collateral sample event clock or capital differs")
        next_equity = event.after.account.equity_quote
        delta = amount(next_equity - equity, "event marked equity increment")
        if delta != event.net_equity_delta_quote or delta / capital != event.reward:
            raise ValueError("multi-collateral sample event equity differs")
        values.append(event.reward)
        equity = next_equity

    for i, (codes, raw, digest) in enumerate(
        zip(replay.actions, replay.step_receipts, replay.step_digests, strict=True)
    ):
        _pin(digest, "sample step receipt")
        if (
            episode.terminated
            or type(codes) is not tuple
            or any(type(code) is not int for code in codes)
        ):
            raise ValueError("multi-collateral sample actor sequence differs")
        targets, collateral_targets = joint_targets(
            codes, exposure_grid, allocation_grid
        )
        before_equity = equity
        subtotal_before = len(values)
        step = episode.step(targets, collateral_targets=collateral_targets)
        if (
            canonical_json_bytes(step.payload()) != raw
            or step.digest != digest
            or step.terminated is not (i == len(replay.actions) - 1)
        ):
            raise ValueError(
                "multi-collateral sample receipt differs from native action replay"
            )
        allocation_reward = ZERO
        if step.allocation is not None:
            if step.allocation.before_exposure.equity_quote != equity:
                raise ValueError("joint sample allocation opening equity differs")
            next_equity = step.allocation.after.state.account.equity_quote
            allocation_reward = amount(
                (next_equity - equity) / capital, "actor allocation interval reward"
            )
            if allocation_reward != step.allocation.reward:
                raise ValueError("joint sample allocation reward differs")
            equity = next_equity
        append_event(step.actor.event)
        values[-1] = amount(
            values[-1] + allocation_reward, "allocation-inclusive actor event reward"
        )
        if step.terminal is not None:
            for row in step.terminal.steps:
                for conversion in row.conversions:
                    if (
                        not values
                        or conversion.processing_index != first.index + len(values)
                        or conversion.after.mark_index != conversion.processing_index
                        or conversion.after.account.initial_capital_quote != capital
                    ):
                        raise ValueError(
                            "multi-collateral sample conversion clock differs"
                        )
                    next_equity = conversion.after.account.equity_quote
                    values[-1] = amount(
                        values[-1] + (next_equity - equity) / capital,
                        "conversion-inclusive event reward",
                    )
                    equity = next_equity
                if row.event is not None:
                    append_event(row.event)
                if row.after.state.account.equity_quote != equity:
                    raise ValueError("multi-collateral terminal row equity differs")
        episode = step.after
        if (
            equity != episode.session.state.account.equity_quote
            or sum(values[subtotal_before:], ZERO) != step.reward
            or (equity - before_equity) / capital != step.reward
        ):
            raise ValueError("multi-collateral actor/event rewards do not reconcile")
    if (
        not episode.terminated
        or episode.settlement_complete is not replay.settlement_complete
        or episode.digest != replay.terminal_state_digest
        or canonical_json_bytes(episode.payload()) != replay.terminal_state_bytes
        or equity != replay.final_equity_quote
        or len(values) != last.index - first.index
        or sum(values, ZERO) != replay.total_reward
        or (equity - capital) / capital != replay.total_reward
    ):
        raise ValueError("multi-collateral sample terminal evidence does not reconcile")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class MultiCollateralSeedSample:
    seed: int
    environment_digest: str
    baseline_digest: str
    total_reward: Fraction
    baseline_reward: Fraction
    final_equity_quote: Fraction
    settlement_complete: bool
    baseline_settlement_complete: bool
    terminal_state_digest: str
    event_rewards: tuple[Fraction, ...]
    baseline_event_rewards: tuple[Fraction, ...]

    @property
    def paired_event_rewards(self) -> tuple[Fraction, ...]:
        return tuple(
            amount(x - y, "paired event increment")
            for x, y in zip(
                self.event_rewards, self.baseline_event_rewards, strict=True
            )
        )

    @property
    def comparison_delta(self) -> Fraction | None:
        if not (self.settlement_complete and self.baseline_settlement_complete):
            return None
        return amount(self.total_reward - self.baseline_reward, "paired total reward")

    def payload(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "total_reward": str(self.total_reward),
            "baseline_reward": str(self.baseline_reward),
            "comparison_delta": None
            if self.comparison_delta is None
            else str(self.comparison_delta),
            "final_equity_quote": str(self.final_equity_quote),
            "full_window": True,
            "settlement_complete": self.settlement_complete,
            "baseline_settlement_complete": self.baseline_settlement_complete,
            "terminal_state_digest": self.terminal_state_digest,
        }


def multi_collateral_seed_sample(
    seed: int,
    candidate: MultiCollateralPolicyReplay,
    baseline: MultiCollateralPolicyReplay,
    *,
    tape: MultiCollateralEventTape,
    policy: MultiCollateralEventPolicy,
    config: MultiCollateralEpisodeConfig,
    exposure_grid: ExposureActionGrid,
    expected_environment_digest: str,
    published_dataset_artifact_digest: str | None = None,
    allocation_grid: CollateralAllocationActionGrid | None = None,
) -> MultiCollateralSeedSample:
    contract_non_negative_int(seed, field="PPO seed")
    if seed > 2**32 - 1:
        raise ValueError("multi-collateral seed exceeds runtime range")
    if (
        type(exposure_grid) is not ExposureActionGrid
        or type(baseline) is not MultiCollateralPolicyReplay
        or (
            allocation_grid is not None
            and type(allocation_grid) is not CollateralAllocationActionGrid
        )
    ):
        raise ValueError("multi-collateral sample requires native baseline and grid")
    flat = flat_derivatives_action(exposure_grid, allocation_grid)
    # Explicit calls retain typed context and do not allow arbitrary raw data
    # from a receipt to select the account or risk policy.
    common = multi_collateral_event_rewards(
        baseline,
        tape=tape,
        policy=policy,
        config=config,
        exposure_grid=exposure_grid,
        expected_environment_digest=expected_environment_digest,
        published_dataset_artifact_digest=published_dataset_artifact_digest,
        allocation_grid=allocation_grid,
    )
    if baseline.manifest_digest is not None or any(
        codes != flat for codes in baseline.actions
    ):
        raise ValueError("multi-collateral sample requires a flat derivative baseline")
    values = multi_collateral_event_rewards(
        candidate,
        tape=tape,
        policy=policy,
        config=config,
        exposure_grid=exposure_grid,
        expected_environment_digest=expected_environment_digest,
        published_dataset_artifact_digest=published_dataset_artifact_digest,
        allocation_grid=allocation_grid,
    )
    return MultiCollateralSeedSample(
        seed,
        candidate.environment_digest,
        baseline.digest,
        candidate.total_reward,
        baseline.total_reward,
        candidate.final_equity_quote,
        candidate.settlement_complete,
        baseline.settlement_complete,
        candidate.terminal_state_digest,
        values,
        common,
    )


def summarize_multi_collateral_samples(
    tape: MultiCollateralEventTape,
    samples: tuple[MultiCollateralSeedSample, ...],
    *,
    n_bootstrap: int,
    bootstrap_seed: int,
    block_size_events: int,
) -> dict[str, Any]:
    if (
        type(tape) is not MultiCollateralEventTape
        or type(samples) is not tuple
        or any(type(s) is not MultiCollateralSeedSample for s in samples)
    ):
        raise ValueError("multi-collateral samples require native tape and roster")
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
    if (
        len({s.environment_digest for s in samples}) != 1
        or len({s.baseline_digest for s in samples}) != 1
    ):
        raise ValueError("multi-collateral seed environment or baseline differs")
    base = samples[0]
    for s in samples:
        _pin(s.environment_digest, "sample environment")
        _pin(s.baseline_digest, "sample baseline")
        _pin(s.terminal_state_digest, "sample terminal")
        if (
            s.seed > 2**32 - 1
            or type(s.settlement_complete) is not bool
            or type(s.baseline_settlement_complete) is not bool
            or type(s.event_rewards) is not tuple
            or type(s.baseline_event_rewards) is not tuple
            or len(s.event_rewards) != intervals
            or s.baseline_event_rewards != base.baseline_event_rewards
            or s.baseline_reward != base.baseline_reward
            or s.baseline_settlement_complete is not base.baseline_settlement_complete
            or any(
                type(x) is not Fraction
                for x in (*s.event_rewards, *s.baseline_event_rewards)
            )
            or sum(s.event_rewards, ZERO)
            != amount(s.total_reward, "sample total reward")
            or sum(s.baseline_event_rewards, ZERO)
            != amount(s.baseline_reward, "sample baseline reward")
        ):
            raise ValueError("multi-collateral seed event or baseline roster differs")
        amount(s.final_equity_quote, "sample terminal equity")
    summary: dict[str, Any] = {
        "status": "incomplete",
        "seed_roster": list(seeds),
        "seeds": [s.payload() for s in samples],
        "baseline_reward": str(base.baseline_reward),
        "baseline_settlement_complete": base.baseline_settlement_complete,
        "median_total_reward": None,
        "median_comparison_delta": None,
        "worst_seed": None,
        "worst_comparison_delta": None,
        "mean_median_paired_event_increment": None,
        "bootstrap": None,
        "bootstrap_status": "invalid_endpoint",
    }
    if not all(
        s.settlement_complete and s.baseline_settlement_complete for s in samples
    ):
        return summary
    # All samples now have a common valid baseline, so total-return order
    # and paired-delta order coincide. Never select a favorable seed.
    worst = min(samples, key=lambda s: (s.total_reward, s.seed))
    paired = tuple(
        amount(median(col), "median paired event increment")
        for col in zip(*(s.paired_event_rewards for s in samples), strict=True)
    )
    med = amount(median(s.total_reward for s in samples), "median total reward")
    summary.update(
        status="complete",
        median_total_reward=str(med),
        median_comparison_delta=str(
            amount(med - base.baseline_reward, "median paired total")
        ),
        worst_seed=worst.seed,
        worst_comparison_delta=str(worst.comparison_delta),
        mean_median_paired_event_increment=str(
            amount(sum(paired, ZERO) / intervals, "mean paired event increment")
        ),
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
        summary["bootstrap"] = asdict(
            moving_block_mean_test(
                tuple(float(x) for x in paired),
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
                block_size=block_size_events,
            )
        )
        summary["bootstrap_status"] = "descriptive_paired_fixed_capital_event_mean"
    return summary
