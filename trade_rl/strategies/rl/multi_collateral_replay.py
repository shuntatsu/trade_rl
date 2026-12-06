"""Bounded deterministic replay over the native multi_collateral Gym, not another ledger."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast

import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import amount, fraction
from trade_rl.strategies.rl.multi_collateral_env import (
    IncompleteMultiCollateralSettlement,
    MultiCollateralGymEnv,
)

_MAX_STEPS = 100_000
_MAX_RECEIPT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class MultiCollateralPolicyReplay:
    environment_digest: str
    actions: tuple[tuple[int, ...], ...]
    step_digests: tuple[str, ...]
    step_receipts: tuple[bytes, ...]
    total_reward: Fraction
    final_equity_quote: Fraction
    terminal_state_digest: str
    terminal_state_bytes: bytes
    start_index: int
    expected_end_index: int
    end_index: int
    settlement_complete: bool
    manifest_digest: str | None = None

    @property
    def full_window(self) -> bool:
        return self.end_index == self.expected_end_index

    @property
    def comparable(self) -> bool:
        return self.full_window and self.settlement_complete

    @property
    def terminal_state_payload(self) -> dict[str, Any]:
        return cast(
            dict[str, Any], strict_json_loads(self.terminal_state_bytes.decode("utf-8"))
        )

    def payload(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": "local_multi_collateral_policy_replay_v1"
            if self.manifest_digest is None
            else "local_multi_collateral_frozen_policy_replay_v1",
            "environment_digest": self.environment_digest,
            "actions": [list(a) for a in self.actions],
            "step_digests": list(self.step_digests),
            "step_receipts": [
                strict_json_loads(b.decode("utf-8")) for b in self.step_receipts
            ],
            "total_reward": str(self.total_reward),
            "final_equity_quote": str(self.final_equity_quote),
            "terminal_state_digest": self.terminal_state_digest,
            "terminal_state": self.terminal_state_payload,
            "start_index": self.start_index,
            "expected_end_index": self.expected_end_index,
            "end_index": self.end_index,
            "settlement_complete": self.settlement_complete,
            "full_window": self.full_window,
            "comparable": self.comparable,
        }
        if self.manifest_digest is not None:
            result["manifest_digest"] = self.manifest_digest
        return result

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def replay_multi_collateral_actor(
    env: MultiCollateralGymEnv,
    actor: Callable[[np.ndarray], object],
    *,
    require_settled: bool = False,
) -> MultiCollateralPolicyReplay:
    """Replay a caller-provided actor on a fresh exact multi_collateral environment.

    Incomplete settlement is evidence, not a training success. Unexpected
    structural/numerical errors propagate rather than become valid endpoints.
    """
    if type(env) is not MultiCollateralGymEnv or type(require_settled) is not bool:
        raise ValueError(
            "multi_collateral replay requires a native environment and bool policy"
        )
    env = env.fresh()
    start, end = env.event_window
    capital = env.initial_quote
    obs, _ = env.reset()
    actions: list[tuple[int, ...]] = []
    digests: list[str] = []
    receipts: list[bytes] = []
    total = Fraction(0)
    receipt_bytes = 0
    while len(actions) < min(end - start, _MAX_STEPS):
        codes = env.decode_action(actor(obs))
        try:
            obs, _, terminated, truncated, info = env.step(codes)
            if truncated:
                raise RuntimeError("multi_collateral replay unexpectedly truncated")
            receipt, digest = info["step_receipt"], info["step_digest"]
        except IncompleteMultiCollateralSettlement as error:
            if require_settled:
                raise
            terminated = True
            receipt, digest = error.result.payload(), error.result.digest
        if (
            type(receipt) is not dict
            or type(digest) is not str
            or content_digest(receipt) != digest
            or receipt["after_digest"] != env.episode.digest
            or receipt["terminated"] is not terminated
        ):
            raise ValueError("multi_collateral replay lost canonical step receipt")
        encoded = canonical_json_bytes(receipt)
        receipt_bytes += len(encoded)
        if receipt_bytes > _MAX_RECEIPT_BYTES:
            raise ValueError("multi_collateral replay exceeds receipt byte bound")
        actions.append(codes)
        digests.append(digest)
        receipts.append(encoded)
        total = amount(
            total + fraction(receipt["reward"], "multi_collateral replay reward"),
            "multi_collateral replay total reward",
        )
        if terminated:
            state = env.episode
            account = state.session.state.account
            inventory = account.collateral
            assert inventory is not None
            settled = (
                not state.session.state.order_book.active_orders
                and account.wallet_quote >= 0
                and not any(p.quantity for p in account.positions)
                and not any(inventory.quantities)
            )
            if (
                total != (account.equity_quote - capital) / capital
                or receipt["settlement_complete"] is not settled
                or receipt["objective_endpoint_valid"] is not settled
                or state.session.state.mark_index != end
            ):
                raise ValueError(
                    "multi_collateral replay receipt/equity/endpoint mismatch"
                )
            terminal = canonical_json_bytes(state.payload())
            if receipt_bytes + len(terminal) > _MAX_RECEIPT_BYTES:
                raise ValueError("multi_collateral replay exceeds receipt byte bound")
            return MultiCollateralPolicyReplay(
                env.environment_digest,
                tuple(actions),
                tuple(digests),
                tuple(receipts),
                total,
                account.equity_quote,
                state.digest,
                terminal,
                start,
                end,
                state.session.state.mark_index,
                settled,
            )
    raise ValueError("multi_collateral replay exceeds actor step bound")
