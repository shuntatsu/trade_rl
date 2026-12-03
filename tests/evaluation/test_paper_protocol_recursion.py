"""Malformed synthetic protocol inputs must retain the pre-lock refusal contract."""

from pathlib import Path

import pytest

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.paper.predecessor import (
    ProtocolFormatError,
    load_canonical_protocol,
    loads_without_duplicate_keys,
)


@pytest.mark.parametrize("opening,closing", [(b"[", b"]"), (b'{"x":', b"}")])
@pytest.mark.parametrize(
    "loader", [load_canonical_protocol, loads_without_duplicate_keys]
)
def test_deep_protocol_decode_is_classified(opening, closing, loader):
    raw = (
        b'{"protocol":'
        + opening * 10000
        + b"null"
        + closing * 10000
        + b',"schema":"synthetic"}'
    )
    with pytest.raises(ProtocolFormatError) as caught:
        loader(raw)
    assert isinstance(caught.value.__cause__, RecursionError)
    normal = {"protocol": {"synthetic": True}, "schema": "synthetic"}
    assert loader(canonical_json_bytes(normal)) == normal


def test_real_canonical_recursion_is_classified_in_child_process():
    import subprocess
    import sys

    script = """
import sys
from pathlib import Path
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.paper.predecessor import (
    ProtocolFormatError, load_canonical_protocol, loads_without_duplicate_keys,
)
assert Path(load_canonical_protocol.__code__.co_filename).resolve() == (
    Path.cwd() / "trade_rl/evaluation/paper/predecessor.py"
).resolve()
sys.setrecursionlimit(500)
raw = b'{"protocol":' + b'{"x":' * 300 + b'null' + b'}' * 300 + b',"schema":"synthetic"}'
value = loads_without_duplicate_keys(raw)
try:
    canonical_json_bytes(value)
except RecursionError:
    pass
else:
    raise AssertionError("canonical recursion witness disappeared")
try:
    load_canonical_protocol(raw)
except ProtocolFormatError as error:
    assert isinstance(error.__cause__, RecursionError)
else:
    raise AssertionError("malformed protocol was accepted")
normal = {"protocol": {}, "schema": "synthetic"}
assert load_canonical_protocol(canonical_json_bytes(normal)) == normal
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
