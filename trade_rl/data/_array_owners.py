"""Shared native array ownership admission before numeric normalization."""

from __future__ import annotations

import numpy as np


def require_unmasked_array_owners(
    value: np.ndarray | memoryview, *, field_name: str
) -> None:
    """Verify only closed native owner chains, before reading numeric values."""
    owner: object = value
    while True:
        if type(owner) is np.ndarray:
            owner = np.ndarray.base.__get__(owner)
        elif type(owner) is memoryview:
            owner = owner.obj
        elif owner is None or type(owner) is bytes or type(owner) is bytearray:
            return
        elif issubclass(type(owner), np.ma.MaskedArray):
            raise ValueError(f"{field_name} must not contain a masked array")
        else:
            # Never invoke foreign base or __class__ getters. A subclass or
            # opaque array-interface wrapper may retain missingness we cannot
            # authenticate through native owner links.
            raise ValueError(f"{field_name} has opaque or subclass array ownership")
