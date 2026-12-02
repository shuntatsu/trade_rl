"""One deterministic actor replay owner over the product-wallet Gym environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast

import numpy as np

from trade_rl._validation import require_sha256
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import fraction
from trade_rl.strategies.rl.hyperliquid_env import (
    HyperliquidPortfolioGymEnv,
    IncompleteHyperliquidSettlement,
)

_MAX_STEPS = 100_000
_MAX_RECEIPT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class HyperliquidPolicyReplay:
    environment_digest: str
    manifest_digest: str | None
    actions: tuple[tuple[int, ...], ...]
    step_digests: tuple[str, ...]
    step_receipts: tuple[bytes, ...]
    total_reward: Fraction
    final_equity_quote: Fraction
    terminal_account_digest: str
    terminal_account_bytes: bytes
    start_index: int
    expected_end_index: int
    end_index: int
    settlement_complete: bool

    @property
    def actor_steps(self) -> int:
        return len(self.actions)

    @property
    def full_window(self) -> bool:
        return self.end_index == self.expected_end_index

    @property
    def comparable(self) -> bool:
        return self.settlement_complete and self.full_window

    @property
    def terminal_account_payload(self) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            strict_json_loads(self.terminal_account_bytes.decode("utf-8")),
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_product_replay_v1",
            "environment_digest": self.environment_digest,
            "manifest_digest": self.manifest_digest,
            "actions": [list(a) for a in self.actions],
            "step_digests": list(self.step_digests),
            "step_receipts": [
                strict_json_loads(r.decode("utf-8")) for r in self.step_receipts
            ],
            "total_reward": str(self.total_reward),
            "final_equity_quote": str(self.final_equity_quote),
            "terminal_account_digest": self.terminal_account_digest,
            "terminal_account": self.terminal_account_payload,
            "start_index": self.start_index,
            "expected_end_index": self.expected_end_index,
            "end_index": self.end_index,
            "settlement_complete": self.settlement_complete,
            "full_window": self.full_window,
            "comparable": self.comparable,
        }


def replay_hyperliquid_actor(
    env: HyperliquidPortfolioGymEnv,
    actor: Callable[[np.ndarray], object],
    *,
    manifest_digest: str | None,
    require_settled: bool = False,
) -> HyperliquidPolicyReplay:
    """Run a fresh exact-wallet episode; never floor debt or invent settlement."""
    if type(env) is not HyperliquidPortfolioGymEnv:
        raise ValueError("replay requires native product environment")
    if manifest_digest is not None:
        if type(manifest_digest) is not str:
            raise ValueError("replay manifest digest must be native")
        require_sha256(manifest_digest, field="replay manifest digest")
    if type(require_settled) is not bool:
        raise ValueError("require_settled must be boolean")
    env = env.fresh()
    start, end = env.event_window
    obs, _ = env.reset()
    actions: list[tuple[int, ...]] = []
    digests: list[str] = []
    receipts: list[bytes] = []
    total = Fraction(0)
    receipt_bytes = 0
    while len(actions) < _MAX_STEPS:
        codes = env.decode_action(actor(obs))
        try:
            obs, _, terminated, truncated, info = env.step(codes)
            if truncated:
                raise RuntimeError("product replay unexpectedly truncated")
            receipt = info["step_receipt"]
            digest = info["step_digest"]
        except IncompleteHyperliquidSettlement as error:
            if require_settled:
                raise
            terminated = True
            receipt = error.result.payload()
            digest = error.result.digest
        if (
            type(receipt) is not dict
            or type(digest) is not str
            or content_digest(receipt) != digest
        ):
            raise RuntimeError("product replay lost canonical step receipt")
        encoded = canonical_json_bytes(receipt)
        receipt_bytes += len(encoded)
        if receipt_bytes > _MAX_RECEIPT_BYTES:
            raise ValueError("product replay exceeds receipt byte bound")
        actions.append(codes)
        digests.append(digest)
        receipts.append(encoded)
        total += fraction(receipt["reward"], "product replay reward")
        if terminated:
            state = env.account
            account = state.account
            flat = not state.order_book.active_orders and all(
                not p.quantity for p in account.positions
            )
            if (
                total
                != (account.equity_quote - account.initial_wallet_quote)
                / account.initial_wallet_quote
                or receipt["settlement_complete"] is not flat
                or receipt["objective_endpoint_valid"] is not flat
                or receipt["after_digest"] != state.digest
                or not start < state.mark_index <= end
            ):
                raise ValueError("product replay receipt/equity/endpoint mismatch")
            terminal = canonical_json_bytes(state.payload())
            if receipt_bytes + len(terminal) > _MAX_RECEIPT_BYTES:
                raise ValueError("product replay exceeds receipt byte bound")
            return HyperliquidPolicyReplay(
                env.environment_digest,
                manifest_digest,
                tuple(actions),
                tuple(digests),
                tuple(receipts),
                total,
                account.equity_quote,
                state.digest,
                terminal,
                start,
                end,
                state.mark_index,
                flat,
            )
    raise ValueError("product replay exceeds actor step bound")
