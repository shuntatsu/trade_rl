"""Standard-library canonical JSON conversion for content identities."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias, cast

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def _datetime_value(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime values must be timezone-aware")
    normalized = value.astimezone(UTC).isoformat()
    return normalized.removesuffix("+00:00") + "Z"


class NonNativeMappingKeyError(ValueError):
    """A strict conversion encountered a string subclass as a mapping key."""

    def __init__(self, *, root: bool) -> None:
        super().__init__("canonical JSON mapping keys must be native strings")
        self.root = root


def _mapping_value(
    value: Mapping[object, object], require_native_keys: bool, *, root: bool
) -> dict[str, JsonValue]:
    converted: dict[str, JsonValue] = {}
    for key, item in value.items():
        if type(key) is not str:
            if not issubclass(type(key), str) or not isinstance(key, str):
                raise TypeError("canonical JSON mapping keys must be strings")
            if require_native_keys:
                raise NonNativeMappingKeyError(root=root)
            # Compare the actual JSON member name, not subclass hash/equality hooks.
            key = str.__str__(key)
        if key in converted:
            raise ValueError("duplicate JSON member")
        converted[key] = to_json_value(
            item, require_native_keys=require_native_keys, _root=False
        )
    return converted


def _dataclass_value(value: object, require_native_keys: bool) -> dict[str, JsonValue]:
    dataclass_value = cast(Any, value)
    return {
        field.name: to_json_value(
            getattr(dataclass_value, field.name),
            require_native_keys=require_native_keys,
            _root=False,
        )
        for field in fields(dataclass_value)
    }


def to_json_value(
    value: object, *, require_native_keys: bool = False, _root: bool = True
) -> JsonValue:
    """Convert to a deterministic tree, optionally refusing string key aliases.

    Strict owners can reject aliases in the same traversal, before their
    original type would be lost through canonical wire-name normalization.
    """

    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("canonical JSON floats must be finite")
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON floats must be finite")
        return value
    if type(value) is dict:
        return _mapping_value(value, require_native_keys, root=_root)
    if type(value) is list and not isinstance(value, Mapping):
        return [
            to_json_value(item, require_native_keys=require_native_keys, _root=False)
            for item in value
        ]
    if isinstance(value, datetime):
        return _datetime_value(value)
    if isinstance(value, Enum):
        return to_json_value(
            value.value, require_native_keys=require_native_keys, _root=_root
        )
    if isinstance(value, Path):
        return value.as_posix()
    if is_dataclass(value) and not isinstance(value, type):
        return _dataclass_value(value, require_native_keys)
    if isinstance(value, Mapping):
        return _mapping_value(value, require_native_keys, root=_root)
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    ):
        return [
            to_json_value(item, require_native_keys=require_native_keys, _root=False)
            for item in value
        ]
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def freeze_json_value(
    value: object,
    *,
    require_native_text: bool = False,
    require_native_numbers: bool = False,
) -> object:
    """Canonicalize one JSON-compatible value into deep read-only containers.

    Genuine string and numeric subclasses are detached to their actual wire
    values. Strict owners instead reject aliases of the selected scalar types
    before freezing can hide those types. The generic conversion API remains
    unchanged. This is not a sandbox for arbitrary Python objects.
    """

    normalized = to_json_value(value, require_native_keys=require_native_text)

    def freeze_item(item: JsonValue) -> object:
        # Metaclasses can override class equality; native checks use identity.
        if (
            item is None
            or type(item) is str
            or type(item) is int
            or type(item) is float
            or type(item) is bool
        ):
            return item
        if issubclass(type(item), str):
            if require_native_text:
                raise ValueError("canonical JSON text leaves must be native strings")
            # The base descriptor extracts actual wire text without alias hooks.
            return str.__str__(item)
        if issubclass(type(item), int):
            if require_native_numbers:
                raise ValueError("canonical JSON numeric leaves must be native numbers")
            return int.__int__(cast(int, item))
        if issubclass(type(item), float):
            if require_native_numbers:
                raise ValueError("canonical JSON numeric leaves must be native numbers")
            return float.__float__(cast(float, item))
        if isinstance(item, dict):
            return MappingProxyType(
                {key: freeze_item(child) for key, child in item.items()}
            )
        if isinstance(item, list):
            return tuple(freeze_item(child) for child in item)
        if require_native_text and isinstance(item, str):
            raise ValueError("canonical JSON text leaves must be native strings")
        if require_native_numbers and isinstance(item, (int, float)):
            raise ValueError("canonical JSON numeric leaves must be native numbers")
        return item

    return freeze_item(normalized)


def _unique_json_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON member")
        result[name] = value
    return result


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON numbers must be finite")
    return value


def _reject_json_constant(_text: str) -> None:
    raise ValueError("JSON numbers must be finite")


_JSON_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _require_utf8_json_strings(value: object) -> None:
    # JSON decoding combines a valid escaped surrogate pair into one scalar.
    # Reject remaining surrogate code points without copying/re-encoding the
    # entire decoded tree. Iterator frames scale with nesting, not breadth.
    pending: list[Iterator[object]] = [iter((value,))]
    while pending:
        try:
            item = next(pending[-1])
        except StopIteration:
            pending.pop()
            continue
        if isinstance(item, str):
            if _JSON_SURROGATE.search(item):
                raise ValueError("JSON strings must be valid UTF-8")
        elif isinstance(item, dict):
            pending.append(chain.from_iterable(item.items()))
        elif isinstance(item, list):
            pending.append(iter(item))


def strict_json_loads(text: str) -> object:
    """Decode unambiguous JSON representable by canonical UTF-8.

    Refuse duplicate member names, nonfinite numbers and unpaired surrogate
    code points in keys and values. Preserve ordinary JSON whitespace,
    member ordering, valid Unicode and finite numeric types. Schema and
    identity validation remain the responsibility of the caller.
    """
    decoded = json.loads(
        text,
        object_pairs_hook=_unique_json_members,
        parse_float=_finite_json_float,
        parse_constant=_reject_json_constant,
    )
    _require_utf8_json_strings(decoded)
    return decoded


def canonical_json_bytes(value: object) -> bytes:
    """Encode a supported value as stable UTF-8 canonical JSON bytes."""

    normalized = to_json_value(value)
    text = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return text.encode("utf-8")


__all__ = [
    "JsonScalar",
    "JsonValue",
    "NonNativeMappingKeyError",
    "canonical_json_bytes",
    "freeze_json_value",
    "strict_json_loads",
    "to_json_value",
]
