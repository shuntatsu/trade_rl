"""Single-snapshot reads for bootstrap JSON configuration and evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from trade_rl.artifacts.canonical import strict_json_loads
from trade_rl.evaluation.experiments._json_io import read_m2_json_snapshot


def _read_json_object(
    path: Path, *, label: str, invalid_json_message: str | None = None
) -> dict[str, object]:
    """Reject observed replacement/mutation before decoding a JSON snapshot.

    The descriptor remains the no-follow read authority. The pathname
    recheck detects disappearance or replacement; it is not a filesystem
    transaction or authentication of historical contents. The M2 per-file
    byte limit is enforced before opening the snapshot.
    """
    invalid_error = invalid_json_message or f"{label} is invalid JSON"
    encoded = read_m2_json_snapshot(path, field=label)

    try:
        decoded = strict_json_loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(invalid_error) from error
    if not isinstance(decoded, dict) or any(
        not isinstance(key, str) for key in decoded
    ):
        raise ValueError(f"{label} must be a JSON object")
    return cast(dict[str, object], decoded)
