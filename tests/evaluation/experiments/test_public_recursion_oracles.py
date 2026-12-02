"""Public read-boundary regression oracles for the historical M2 review findings."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.evaluation.experiments.bootstrap.test_workflow import (
    _config_path,
    _install_fakes,
)
from tests.evaluation.experiments.test_lineage import _decided_first_experiment
from tests.evaluation.experiments.test_workflow import _with_baseline
from tests.evaluation.test_candidate_run_artifact_identity import _write_root
from trade_rl.evaluation.experiments import ExperimentDecisionKind, inspect_study
from trade_rl.evaluation.experiments.bootstrap.workflow import (
    bootstrap_canonical_m2_study,
    inspect_canonical_m2_bootstrap,
)
from trade_rl.evaluation.experiments.evidence import load_evidence_set
from trade_rl.evaluation.runs.artifact import (
    inspect_candidate_run_artifact,
    load_candidate_run_artifact,
)


def _run_child(script: str, *args: object) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).resolve().parents[3]),
            *(str(arg) for arg in args),
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def _wire(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_wire(value)).hexdigest()


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


_DECODER_CHILD = """
import json
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from trade_rl.evaluation.experiments.bootstrap.config import load_canonical_m2_bootstrap_config
from trade_rl.evaluation.experiments.bootstrap.workflow import inspect_canonical_m2_bootstrap
from trade_rl.evaluation.experiments.evidence import load_evidence_set
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.runs.artifact import load_candidate_run_artifact, inspect_candidate_run_artifact
root, path, reader, message = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
readers = {
    "bootstrap_config": lambda: load_canonical_m2_bootstrap_config(path),
    "bootstrap_inspect": lambda: inspect_canonical_m2_bootstrap(root),
    "evidence": lambda: load_evidence_set(root),
    "candidate_load": lambda: load_candidate_run_artifact(root),
    "candidate_inspect": lambda: inspect_candidate_run_artifact(root),
}
sys.setrecursionlimit(500)
try:
    json.loads(path.read_bytes())
except RecursionError:
    pass
else:
    raise AssertionError("decoder recursion precondition absent")
try:
    readers[reader]()
except ValueError as error:
    expected_type = ArtifactIntegrityError if reader == "evidence" else ValueError
    assert type(error) is expected_type, type(error)
    assert str(error) == message, str(error)
    assert type(error.__cause__) is RecursionError, type(error.__cause__)
else:
    raise AssertionError("malformed persisted JSON was accepted")
"""


def _deep_wire(kind: str, depth: int = 10_000) -> bytes:
    # CPython 3.12's C decoder stack budget is independent of the Python
    # recursion limit. The child checks an actual decoder-failure witness.
    left, right = (b"[", b"]") if kind == "array" else (b'{"x":', b"}")
    return b'{"nested":' + left * depth + b"0" + right * depth + b"}"


@pytest.mark.parametrize("kind", ["array", "object"])
@pytest.mark.parametrize("filename", ["summary.json", "provenance.json"])
@pytest.mark.parametrize("reader", ["candidate_load", "candidate_inspect"])
def test_public_candidate_decoder_boundary(
    tmp_path: Path, kind: str, filename: str, reader: str
) -> None:
    root = tmp_path / "run"
    _write_root(root, compressed=True)
    original = inspect_candidate_run_artifact(root)
    path = root / filename
    valid = path.read_bytes()
    path.write_bytes(_deep_wire(kind))
    before = _files(root)
    _run_child(
        _DECODER_CHILD,
        root,
        path,
        reader,
        f"malformed candidate {filename.removesuffix('.json')} JSON",
    )
    assert _files(root) == before
    path.write_bytes(valid)
    assert inspect_candidate_run_artifact(root) == original
    assert load_candidate_run_artifact(root).artifact_digest == original.artifact_digest


@pytest.mark.parametrize("kind", ["array", "object"])
def test_public_evidence_decoder_boundary(tmp_path, monkeypatch, kind):
    study, _, snapshot = _with_baseline(tmp_path, monkeypatch)
    root = study / "baseline" / "evidence"
    original = load_evidence_set(root)
    path = root / "manifest.json"
    valid = path.read_bytes()
    path.write_bytes(_deep_wire(kind))
    before = _files(root)
    _run_child(
        _DECODER_CHILD, root, path, "evidence", "EvidenceSet manifest is malformed"
    )
    assert _files(root) == before
    path.write_bytes(valid)
    assert load_evidence_set(root).evidence == original.evidence == snapshot.baseline


@pytest.mark.parametrize("kind", ["array", "object"])
@pytest.mark.parametrize("filename", ["bootstrap.json", "bootstrap-manifest.json"])
def test_public_bootstrap_decoder_boundary(tmp_path, monkeypatch, kind, filename):
    _install_fakes(monkeypatch)
    root = tmp_path / "bootstrap"
    original = bootstrap_canonical_m2_study(_config_path(tmp_path), root)
    path = root / filename
    valid = path.read_bytes()
    path.write_bytes(_deep_wire(kind))
    before = _files(root)
    if filename == "bootstrap.json":
        _run_child(
            _DECODER_CHILD,
            root,
            path,
            "bootstrap_config",
            "bootstrap config is not valid JSON",
        )
    message = (
        "bootstrap config is not valid JSON"
        if filename == "bootstrap.json"
        else "bootstrap manifest is invalid JSON"
    )
    _run_child(_DECODER_CHILD, root, path, "bootstrap_inspect", message)
    assert _files(root) == before
    path.write_bytes(valid)
    assert inspect_canonical_m2_bootstrap(root) == original


_STUDY_CHILD = """
import sys
import traceback
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from trade_rl.evaluation.experiments import inspect_study
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.store import StudyStore
root, relative, stage = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
from trade_rl.artifacts.hashing import content_digest
payload = StudyStore(root).read_json(relative)
if stage != "comparison":
    analysis = payload["analysis"]
    inner = {key: value for key, value in analysis.items() if key != "analysis_digest"}
    outer = {key: value for key, value in payload.items() if key != "analysis_digest"}
    assert content_digest(inner) == analysis["analysis_digest"]
    assert content_digest(outer) == payload["analysis_digest"]

# At depth 300 each nested object consumes two Python frames. Find the
# narrow actual public-reader boundary where the inner digest succeeds
# but the extra outer mapping exhausts recursion. Do not fake a hash error.
limits = range(600, 661) if stage == "outer_analysis" else (500,)
original_limit = sys.getrecursionlimit()
for limit in limits:
    sys.setrecursionlimit(limit)
    assert type(StudyStore(root).read_json(relative)) is dict
    try:
        inspect_study(root)
    except ArtifactIntegrityError as error:
        sys.setrecursionlimit(original_limit)
        expected = (
            "comparison.json violates ExperimentComparison contract"
            if stage == "comparison"
            else "analysis binding exceeds canonical JSON recursion limit"
        )
        assert str(error) == expected, (limit, str(error))
        assert type(error.__cause__) is RecursionError
        boundary_frames = {
            (frame.f_globals.get("__name__"), frame.f_code.co_name)
            for frame, _ in traceback.walk_tb(error.__traceback__)
        }
        owner = "_comparison_from_payload" if stage == "comparison" else "_analysis_binding_from_payload"
        assert ("trade_rl.evaluation.experiments.codec", owner) in boundary_frames
        if stage != "comparison":
            digest_inputs = [
                frame.f_locals["value"]
                for frame, _ in traceback.walk_tb(error.__cause__.__traceback__)
                if frame.f_globals.get("__name__") == "trade_rl.artifacts.hashing"
                and frame.f_code.co_name == "content_digest"
            ]
            assert len(digest_inputs) == 1
            failed_body = digest_inputs[0]
            is_outer = set(failed_body) == {"schema_version", "evidence_fingerprint", "analysis"}
            if stage == "outer_analysis" and not is_outer:
                assert "deep" in failed_body
                continue
            assert is_outer == (stage == "outer_analysis"), (limit, set(failed_body))
        break
    finally:
        sys.setrecursionlimit(original_limit)
else:
    raise AssertionError("required public-reader recursion stage was not observed")
"""


@pytest.mark.parametrize("stage", ["analysis", "outer_analysis", "comparison"])
def test_public_study_postdecode_recursion(tmp_path, monkeypatch, stage):
    root, _, _, _, _ = _decided_first_experiment(
        tmp_path, monkeypatch, decision=ExperimentDecisionKind.KEEP_BASELINE
    )
    original = inspect_study(root)
    relative = (
        "baseline/analysis.json"
        if stage != "comparison"
        else "experiments/0001/comparison.json"
    )
    path = root / relative
    valid = path.read_bytes()
    payload = json.loads(valid)
    nested = json.loads('{"x":' * 300 + "0" + "}" * 300)
    if stage != "comparison":
        analysis = payload["analysis"]
        analysis["deep"] = nested
        analysis["analysis_digest"] = _digest(
            {key: value for key, value in analysis.items() if key != "analysis_digest"}
        )
        payload["analysis_digest"] = _digest(
            {key: value for key, value in payload.items() if key != "analysis_digest"}
        )
    else:
        effect = payload["factor_effect"]
        effect["deep"] = nested
        digest = _digest(
            {key: value for key, value in effect.items() if key != "analysis_digest"}
        )
        effect["analysis_digest"] = payload["factor_effect_digest"] = digest
    path.write_bytes(_wire(payload))
    before = _files(root)
    _run_child(_STUDY_CHILD, root, relative, stage)
    assert _files(root) == before
    path.write_bytes(valid)
    assert inspect_study(root) == original
