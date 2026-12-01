"""Single-snapshot reads for bootstrap JSON configuration and evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from trade_rl.artifacts.canonical import strict_json_loads
from trade_rl.artifacts.verified_file import read_regular_file_snapshot


def _read_json_object(
    path: Path, *, label: str, invalid_json_message: str | None = None
) -> dict[str, object]:
    """Reject observed replacement/mutation before decoding a JSON snapshot.

    The descriptor remains the no-follow read authority. The pathname
    recheck detects disappearance or replacement; it is not a filesystem
    transaction, a byte budget, or authentication of historical contents.
    """
    invalid_error = invalid_json_message or f"{label} is invalid JSON"
    try:
        encoded = read_regular_file_snapshot(path, field=label)
    except OSError as error:
        raise ValueError(invalid_error) from error

    try:
        decoded = strict_json_loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(invalid_error) from error
    if not isinstance(decoded, dict) or any(
        not isinstance(key, str) for key in decoded
    ):
        raise ValueError(f"{label} must be a JSON object")
    return cast(dict[str, object], decoded)
