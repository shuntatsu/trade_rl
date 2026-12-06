"""Exact long-only owned-collateral action levels, separate from futures codes."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from trade_rl._array_snapshot import checked_array_input
from trade_rl.simulation.product_accounts._values import ZERO, amount, symbol
from trade_rl.simulation.stateful.multi_collateral_allocation import CollateralTargets
from trade_rl.simulation.stateful.multi_collateral_session import WeightTargets
from trade_rl.strategies.portfolio_policy_codec import (
    ExposureActionGrid,
    _decode_action_counts,
)


@dataclass(frozen=True, slots=True)
class CollateralAllocationActionGrid:
    assets: tuple[str, ...]
    targets: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self) -> None:
        if (
            type(self.assets) is not tuple
            or not 1 <= len(self.assets) <= 1024
            or type(self.targets) is not tuple
            or len(self.targets) != len(self.assets)
        ):
            raise ValueError("invalid collateral action roster")
        for name in self.assets:
            symbol(name)
        if len(set(self.assets)) != len(self.assets):
            raise ValueError("duplicate collateral action asset")
        for row in self.targets:
            if type(row) is not tuple or not 1 <= len(row) <= 65:
                raise ValueError("invalid collateral action levels")
            for v in row:
                amount(v, "collateral action target", nonnegative=True)
            if (
                row[0] != ZERO
                or row[-1] > 10
                or any(a >= b for a, b in zip(row, row[1:]))
            ):
                raise ValueError(
                    "collateral levels must be increasing, nonnegative, include zero and be bounded"
                )

    @property
    def action_counts(self) -> tuple[int, ...]:
        return tuple(len(row) + 1 for row in self.targets)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_action_grid_v1",
            "assets": list(self.assets),
            "targets": [[str(x) for x in row] for row in self.targets],
        }

    def decode_targets(self, action: object) -> CollateralTargets:
        return tuple(
            None if c == 0 else row[c - 1]
            for c, row in zip(
                _decode_action_counts(action, self.action_counts),
                self.targets,
                strict=True,
            )
        )


def joint_action_counts(
    grid: ExposureActionGrid, allocation: CollateralAllocationActionGrid | None
) -> tuple[int, ...]:
    return grid.action_counts + (() if allocation is None else allocation.action_counts)


def _joint_action_snapshot(action: object) -> object:
    """Admit the known SB3 CPU Tensor->ndarray bridge, not opaque array owners."""
    if type(action) is np.ndarray and action.dtype.kind in "iu":
        owner: object = action.base
        # Only exact native ndarray links may lead to the known Tensor owner.
        while type(owner) is np.ndarray:
            owner = owner.base
        torch = sys.modules.get("torch")
        tensor_type = None if torch is None else getattr(torch, "Tensor", None)
        if torch is not None and tensor_type is not None and type(owner) is tensor_type:
            if (
                getattr(owner, "device").type != "cpu"
                or getattr(owner, "layout") != getattr(torch, "strided")
                or getattr(owner, "dtype")
                not in (
                    getattr(torch, "int8"),
                    getattr(torch, "uint8"),
                    getattr(torch, "int16"),
                    getattr(torch, "int32"),
                    getattr(torch, "int64"),
                )
                or getattr(owner, "element_size")() != action.dtype.itemsize
            ):
                raise ValueError("joint allocation action requires CPU strided tensor")
            # Tensor storage is a supported native integer source, not an
            # arbitrary array-conversion protocol. Snapshot once before decode.
            return action.copy()
    return checked_array_input(
        action, field_name="joint allocation action", allow_object_arrays=False
    )


def decode_joint_action(
    action: object,
    grid: ExposureActionGrid,
    allocation: CollateralAllocationActionGrid | None,
) -> tuple[int, ...]:
    if allocation is not None:
        action = _joint_action_snapshot(action)
    return _decode_action_counts(action, joint_action_counts(grid, allocation))


def joint_targets(
    action: object,
    grid: ExposureActionGrid,
    allocation: CollateralAllocationActionGrid | None,
) -> tuple[WeightTargets, CollateralTargets | None]:
    codes = decode_joint_action(action, grid, allocation)
    n = len(grid.symbols)
    return (
        tuple(
            None if c == 0 else row[c - 1]
            for c, row in zip(codes[:n], grid.signed_targets, strict=True)
        ),
        None if allocation is None else allocation.decode_targets(codes[n:]),
    )


def flat_derivatives_action(
    grid: ExposureActionGrid, allocation: CollateralAllocationActionGrid | None
) -> tuple[int, ...]:
    return tuple(row.index(0.0) + 1 for row in grid.signed_targets) + (
        () if allocation is None else (0,) * len(allocation.assets)
    )
