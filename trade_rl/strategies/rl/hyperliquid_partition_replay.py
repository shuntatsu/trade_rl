"""Bounded deterministic replay over the native hyperliquid_partition Gym, not another ledger."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import amount, fraction
from trade_rl.strategies.rl.hyperliquid_partition_env import (
    HyperliquidPartitionGymEnv,
    IncompleteHyperliquidPartitionSettlement,
)

_MAX_STEPS = 100_000
_MAX_RECEIPT_BYTES = 64 * 1024 * 1024


def _decode_replay_object(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = strict_json_loads(raw.decode("utf-8"))
    except RecursionError as error:
        raise ValueError(
            f"hyperliquid_partition replay {label} exceeds JSON recursion limit"
        ) from error
    if type(value) is not dict:
        raise ValueError(f"hyperliquid_partition replay {label} must be a JSON object")
    return value


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionPolicyReplay:
    """Native result projection, not admission of arbitrary receipt bytes.

    payload() decodes the recorded objects; digest additionally canonicalizes
    that projection and classifies serialization recursion as ValueError.
    Callers serializing arbitrary projections directly own their error boundary.
    Published evidence is verified against deterministic replay, not this type
    or a digest of an independently constructed result alone.
    """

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
        return _decode_replay_object(self.terminal_state_bytes, "terminal state")

    def payload(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema": "hyperliquid_local_partition_policy_replay_v1"
            if self.manifest_digest is None
            else "hyperliquid_local_partition_frozen_policy_replay_v1",
            "environment_digest": self.environment_digest,
            "actions": [list(a) for a in self.actions],
            "step_digests": list(self.step_digests),
            "step_receipts": [
                _decode_replay_object(b, "step receipt") for b in self.step_receipts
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
        payload = self.payload()
        try:
            return content_digest(payload)
        except RecursionError as error:
            raise ValueError(
                "hyperliquid_partition replay exceeds canonical JSON recursion limit"
            ) from error


def replay_hyperliquid_partition_actor(
    env: HyperliquidPartitionGymEnv,
    actor: Callable[[np.ndarray], object],
    *,
    require_settled: bool = False,
) -> HyperliquidPartitionPolicyReplay:
    """Replay a caller-provided actor on a fresh exact hyperliquid_partition environment.

    Incomplete settlement is evidence, not a training success. Unexpected
    structural/numerical errors propagate rather than become valid endpoints.
    """
    if type(env) is not HyperliquidPartitionGymEnv or type(require_settled) is not bool:
        raise ValueError(
            "hyperliquid_partition replay requires a native environment and bool policy"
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
                raise RuntimeError(
                    "hyperliquid_partition replay unexpectedly truncated"
                )
            receipt, digest = info["step_receipt"], info["step_digest"]
        except IncompleteHyperliquidPartitionSettlement as error:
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
            raise ValueError("hyperliquid_partition replay lost canonical step receipt")
        encoded = canonical_json_bytes(receipt)
        receipt_bytes += len(encoded)
        if receipt_bytes > _MAX_RECEIPT_BYTES:
            raise ValueError("hyperliquid_partition replay exceeds receipt byte bound")
        actions.append(codes)
        digests.append(digest)
        receipts.append(encoded)
        total = amount(
            total + fraction(receipt["reward"], "hyperliquid_partition replay reward"),
            "hyperliquid_partition replay total reward",
        )
        if terminated:
            state = env.episode
            account = state.session.portfolio
            settled = all(
                scope.account.wallet_quote >= 0
                and not scope.order_book.active_orders
                and not any(p.quantity for p in scope.account.positions)
                for scope in account.scopes
            )
            if (
                total != (account.equity_quote - capital) / capital
                or receipt["settlement_complete"] is not settled
                or receipt["objective_endpoint_valid"] is not settled
                or receipt["terminal_reason"] != state.terminal_reason
                or account.mark_index != end
            ):
                raise ValueError(
                    "hyperliquid_partition replay receipt/equity/endpoint mismatch"
                )
            terminal = canonical_json_bytes(state.payload())
            if receipt_bytes + len(terminal) > _MAX_RECEIPT_BYTES:
                raise ValueError(
                    "hyperliquid_partition replay exceeds receipt byte bound"
                )
            return HyperliquidPartitionPolicyReplay(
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
                account.mark_index,
                settled,
            )
    raise ValueError("hyperliquid_partition replay exceeds actor step bound")
