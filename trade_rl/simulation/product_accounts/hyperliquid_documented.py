"""Pinned public-document conformance profile for local Hyperliquid clearing.

The SHA-256 values identify downloaded official Markdown source bytes.
They are provenance, not proof of exchange execution or of owner identity.
The existing native rule/event owners still perform every monetary update.
"""

from __future__ import annotations

from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import amount
from trade_rl.simulation.product_accounts.futures import FuturesPosition

_SOURCE = (
    (
        "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/liquidations.md",
        "5c9104fab74c65563108df9e34eccfdd32097b2a7fe48abae48b4aa614da39c0",
    ),
    (
        "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/auto-deleveraging.md",
        "ae1a0b0a699f9d07b74b73664fdd7b4197dd81b66a4194f4ba7edd043526cc91",
    ),
    (
        "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding.md",
        "2a567c0ae41b05a86b32aa2be9c4e591b2487ee12cbc3eb6c0b6182fe208cf23",
    ),
    (
        "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/margin-tiers.md",
        "2c1baa71f6b2088d9ea476a100650dda1d995b240175173cbd14f58218d776a0",
    ),
    (
        "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/margining.md",
        "a23f42f24a5b367948cf7991b20ae6fb43067fb678cb7bea5c94080b28857ec6",
    ),
)


def documented_priority_payload() -> dict[str, object]:
    return {
        "schema": "local_hyperliquid_documented_priority_profile_v1",
        "retrieved_date_jst": "2026-12-04",
        "sources": [{"url": url, "sha256": digest} for url, digest in _SOURCE],
        "owner_cooldown": "latest_registered_owner_partial_from_strictly_prior_observed_row",
        "adl_score": "mark_div_entry_times_absolute_mark_notional_div_scope_equity",
        "adl_population": "active_distinct_owner_healthy_profitable_opposite_exact_rule_roster",
        "adl_tie_break": "ascending_registered_account_id",
        "adl_execution": "one_top_candidate_per_request_at_prior_observed_mark_fail_closed",
        "venue_ordering_certified": False,
    }


def documented_priority_digest() -> str:
    return content_digest(documented_priority_payload())


def documented_adl_score(position: FuturesPosition, equity_quote: Fraction) -> Fraction:
    """Exact positive score for an eligible profitable position, not discovery."""
    amount(equity_quote, "ADL scope equity", positive=True)
    if (
        type(position) is not FuturesPosition
        or not position.quantity
        or position.entry_price is None
        or position.unrealized_pnl_quote <= 0
    ):
        raise ValueError("ADL score requires a profitable open position")
    return amount(
        position.mark_price
        / position.entry_price
        * abs(position.mark_notional)
        / equity_quote,
        "documented local ADL score",
        positive=True,
    )
