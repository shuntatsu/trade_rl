from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("opening,closing", [('{"x":', "}")])
def test_evidence_semantic_digest_recursion_is_integrity_error(
    tmp_path: Path, opening: str, closing: str
) -> None:
    # Build malformed synthetic manifest bytes without calling the canonicalizer.
    # A separate interpreter bounds recursion without altering pytest's state.
    nested = opening * 300 + "0" + closing * 300
    raw = (
        '{"schema_version":"controlled_evidence_set_v1",'
        '"fingerprint":"' + "a" * 64 + '",'
        '"semantic_config_digest":"' + "b" * 64 + '",'
        '"research_context_digest":"' + "c" * 64 + '",'
        '"ppo_seeds":[1],"run_digests":[],"semantic_config":{"x":' + nested + "}}"
    ).encode("utf-8")
    (tmp_path / "runs").mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(raw)
    script = """
import json
import sys
from pathlib import Path
from trade_rl.evaluation.experiments.evidence import load_evidence_set
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.artifacts.canonical import strict_json_loads
root = Path(sys.argv[1])
raw = (root / 'manifest.json').read_bytes()
sys.setrecursionlimit(500)
assert isinstance(json.loads(raw), dict)
assert isinstance(strict_json_loads(raw.decode('utf-8')), dict)
try:
    load_evidence_set(root)
except ArtifactIntegrityError as error:
    assert 'semantic config' in str(error)
    assert isinstance(error.__cause__, RecursionError)
else:
    raise AssertionError('malformed manifest accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert manifest.read_bytes() == raw
