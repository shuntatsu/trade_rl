from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_lineage import _decided_first_experiment
from tests.evaluation.experiments.test_workflow import _with_baseline
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.evaluation.experiments import (
    ArtifactIntegrityError,
    ContractViolationError,
    ExperimentDecisionKind,
    InvalidExperimentStateError,
    StudyOutcome,
    freeze_study,
)
from trade_rl.evaluation.final_test import (
    FinalEvaluationAuthorization,
    authorize_final_evaluation,
    inspect_final_evaluation_authorization,
)

_AUTHORIZED_AT = datetime(2026, 9, 13, 11, 45, tzinfo=UTC)
_DEVELOPMENT_STOP = "2026-01-01T20:00:00.000000000"
_FINAL_START = "2026-01-02T00:00:00.000000000"
_FINAL_STOP = "2026-01-03T00:00:00.000000000"


def _study_file_digests(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        result[str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return result


def _winner_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rationale: str = "Accepted development evidence supports final-test authorization.",
) -> tuple[Path, str]:
    root, _, _, candidate, _ = _decided_first_experiment(
        tmp_path,
        monkeypatch,
        decision=ExperimentDecisionKind.ACCEPT_CANDIDATE,
        final_evaluation_start=_FINAL_START,
        final_evaluation_stop_exclusive=_FINAL_STOP,
    )
    freeze_study(
        root,
        outcome=StudyOutcome.WINNER,
        selected_evidence_digest=candidate.fingerprint,
        selected_strategy="ppo",
        rationale=rationale,
        frozen_by="researcher",
        frozen_at=datetime(2026, 9, 13, 11, 30, tzinfo=UTC),
    )
    return root, candidate.fingerprint


def test_winner_study_can_issue_one_sealed_authorization_without_mutating_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, winner_digest = _winner_study(tmp_path, monkeypatch)
    before = _study_file_digests(study_root)
    output = tmp_path / "final-authorization"

    authorization = authorize_final_evaluation(
        output,
        study_root=study_root,
        authorized_by="final-gate",
        authorized_at=_AUTHORIZED_AT,
    )

    assert authorization.winner_evidence_digest == winner_digest
    assert authorization.winner_strategy == "ppo"
    assert authorization.development_evaluation_stop_exclusive == _DEVELOPMENT_STOP
    assert authorization.final_evaluation_start == _FINAL_START
    assert authorization.final_evaluation_stop_exclusive == _FINAL_STOP
    assert set(path.name for path in output.iterdir()) == {"authorization.json"}
    assert (
        inspect_final_evaluation_authorization(output, study_root=study_root)
        == authorization
    )
    assert _study_file_digests(study_root) == before

    with pytest.raises(InvalidExperimentStateError, match="already exists"):
        authorize_final_evaluation(
            output,
            study_root=study_root,
            authorized_by="second-attempt",
            authorized_at=_AUTHORIZED_AT,
        )


def test_legacy_v1_winner_without_preregistered_final_window_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _, _, candidate, _ = _decided_first_experiment(
        tmp_path,
        monkeypatch,
        decision=ExperimentDecisionKind.ACCEPT_CANDIDATE,
    )
    freeze_study(
        root,
        outcome=StudyOutcome.WINNER,
        selected_evidence_digest=candidate.fingerprint,
        selected_strategy="ppo",
        rationale="Legacy Study intentionally lacks a preregistered final window.",
        frozen_by="researcher",
        frozen_at=datetime(2026, 9, 13, 11, 30, tzinfo=UTC),
    )

    with pytest.raises(
        InvalidExperimentStateError,
        match="preregistered final|final.*window|StudyPlan",
    ):
        authorize_final_evaluation(
            tmp_path / "legacy-final-authorization",
            study_root=root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )


def test_authorization_api_has_no_final_window_override() -> None:
    parameters = signature(authorize_final_evaluation).parameters

    assert "final_evaluation_start" not in parameters
    assert "final_evaluation_stop_exclusive" not in parameters


def test_authorization_rejects_unfrozen_and_no_winner_studies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _, _ = _with_baseline(tmp_path, monkeypatch)

    with pytest.raises(InvalidExperimentStateError, match="WINNER"):
        authorize_final_evaluation(
            tmp_path / "unfrozen-authorization",
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )

    freeze_study(
        study_root,
        outcome=StudyOutcome.NO_WINNER,
        rationale="Development evidence supports no winner.",
        frozen_by="researcher",
        frozen_at=datetime(2026, 9, 13, 11, 30, tzinfo=UTC),
    )
    with pytest.raises(InvalidExperimentStateError, match="WINNER"):
        authorize_final_evaluation(
            tmp_path / "no-winner-authorization",
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )


@pytest.mark.parametrize(
    ("final_start", "final_stop", "match"),
    (
        ("2026-01-01T19:00:00.000000000", _FINAL_STOP, "development"),
        (_FINAL_START, _FINAL_START, "strictly later"),
    ),
)
def test_authorization_contract_rejects_overlap_or_empty_window(
    final_start: str,
    final_stop: str,
    match: str,
) -> None:
    with pytest.raises(ContractViolationError, match=match):
        FinalEvaluationAuthorization(
            study_digest="a" * 64,
            study_freeze_digest="b" * 64,
            winner_evidence_digest="c" * 64,
            winner_strategy="ppo",
            development_evaluation_stop_exclusive=_DEVELOPMENT_STOP,
            final_evaluation_start=final_start,
            final_evaluation_stop_exclusive=final_stop,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )


def test_authorization_rejects_timestamp_before_study_freeze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)

    with pytest.raises(ContractViolationError, match="freeze"):
        authorize_final_evaluation(
            tmp_path / "early-authorization",
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=datetime(2026, 9, 13, 11, 29, tzinfo=UTC),
        )


def test_inspection_rejects_authorization_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)
    output = tmp_path / "authorization"
    authorize_final_evaluation(
        output,
        study_root=study_root,
        authorized_by="final-gate",
        authorized_at=_AUTHORIZED_AT,
    )

    artifact_path = output / "authorization.json"
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["authorization"]["final_evaluation_stop_exclusive"] = (
        "2026-01-03T20:00:00.000000000"
    )
    artifact_path.write_bytes(canonical_json_bytes(payload))

    with pytest.raises(ArtifactIntegrityError, match="digest"):
        inspect_final_evaluation_authorization(output, study_root=study_root)


def test_inspection_rejects_noncanonical_json_rewrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)
    output = tmp_path / "authorization"
    authorize_final_evaluation(
        output,
        study_root=study_root,
        authorized_by="final-gate",
        authorized_at=_AUTHORIZED_AT,
    )
    artifact_path = output / "authorization.json"
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactIntegrityError, match="canonical"):
        inspect_final_evaluation_authorization(output, study_root=study_root)


def test_inspection_rejects_symlinked_parent_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path / "study", monkeypatch)
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    output = real_parent / "authorization"
    authorize_final_evaluation(
        output,
        study_root=study_root,
        authorized_by="final-gate",
        authorized_at=_AUTHORIZED_AT,
    )
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(real_parent, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable")

    with pytest.raises(ArtifactIntegrityError, match="symlink|trusted"):
        inspect_final_evaluation_authorization(
            alias / "authorization",
            study_root=study_root,
        )


@pytest.mark.parametrize("occupied", (False, True))
def test_publication_race_is_reported_as_one_shot_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    occupied: bool,
) -> None:
    """An empty or populated competitor must not be replaced at the OS rename."""
    from trade_rl.artifacts.atomic_write import _rename_directory_no_replace

    study_root, _ = _winner_study(tmp_path / "study", monkeypatch)
    output = tmp_path / "authorization"
    intercepted = False

    def competitor(staging: Path, target: Path) -> None:
        nonlocal intercepted
        assert staging.is_dir() and target == output
        assert not intercepted
        intercepted = True
        output.mkdir()
        if occupied:
            (output / "claimed").write_text("other publisher", encoding="utf-8")
        _rename_directory_no_replace(staging, target)

    monkeypatch.setattr(
        "trade_rl.artifacts.atomic_write._rename_directory_no_replace", competitor
    )

    with pytest.raises(InvalidExperimentStateError, match="already exists"):
        authorize_final_evaluation(
            output,
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )

    assert intercepted
    assert output.is_dir()
    assert {entry.name for entry in output.iterdir()} == (
        {"claimed"} if occupied else set()
    )
    assert not list(tmp_path.glob(".authorization.staging-*"))
    # The failed publication leaves its separate one-shot claim conservatively.
    assert (tmp_path / ".authorization.claim").exists()


def test_publication_unsupported_exclusive_rename_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported OS no-replace must never fall back to a replacing rename."""
    import errno

    study_root, _ = _winner_study(tmp_path / "study", monkeypatch)
    output = tmp_path / "authorization"

    def unsupported(_stage: Path, _target: Path) -> None:
        raise OSError(errno.ENOTSUP, "no exclusive directory rename")

    monkeypatch.setattr(
        "trade_rl.artifacts.atomic_write._rename_directory_no_replace", unsupported
    )
    with pytest.raises(ArtifactIntegrityError, match="rename failed"):
        authorize_final_evaluation(
            output,
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )

    assert not output.exists()
    assert not list(tmp_path.glob(".authorization.staging-*"))
    assert (tmp_path / ".authorization.claim").exists()


def test_inspection_rejects_malformed_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)
    output = tmp_path / "authorization"
    authorize_final_evaluation(
        output,
        study_root=study_root,
        authorized_by="final-gate",
        authorized_at=_AUTHORIZED_AT,
    )
    (output / "authorization.json").write_text("{", encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="JSON"):
        inspect_final_evaluation_authorization(output, study_root=study_root)


def test_inspection_rejects_different_bound_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_root, _ = _winner_study(tmp_path / "first", monkeypatch)
    second_root, _ = _winner_study(
        tmp_path / "second",
        monkeypatch,
        rationale="Semantically distinct freeze for substitution testing.",
    )
    output = tmp_path / "authorization"
    authorize_final_evaluation(
        output,
        study_root=first_root,
        authorized_by="final-gate",
        authorized_at=_AUTHORIZED_AT,
    )

    with pytest.raises(ArtifactIntegrityError, match="Study"):
        inspect_final_evaluation_authorization(output, study_root=second_root)


def test_authorization_rejects_symlink_output_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)
    real = tmp_path / "real"
    real.mkdir()
    symlink = tmp_path / "authorization-link"
    try:
        symlink.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable")

    with pytest.raises((ArtifactIntegrityError, InvalidExperimentStateError)):
        authorize_final_evaluation(
            symlink,
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )


def test_authorization_rejects_output_inside_frozen_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)
    before = _study_file_digests(study_root)

    with pytest.raises(InvalidExperimentStateError, match="outside"):
        authorize_final_evaluation(
            study_root / "final-authorization",
            study_root=study_root,
            authorized_by="final-gate",
            authorized_at=_AUTHORIZED_AT,
        )

    assert _study_file_digests(study_root) == before


def test_concurrent_authorization_publication_has_single_winner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_root, _ = _winner_study(tmp_path, monkeypatch)
    output = tmp_path / "authorization"

    def attempt(
        actor: str,
    ) -> FinalEvaluationAuthorization | InvalidExperimentStateError:
        try:
            return authorize_final_evaluation(
                output,
                study_root=study_root,
                authorized_by=actor,
                authorized_at=_AUTHORIZED_AT,
            )
        except InvalidExperimentStateError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(attempt, ("gate-a", "gate-b")))

    successes = [
        item for item in results if isinstance(item, FinalEvaluationAuthorization)
    ]
    failures = [
        item for item in results if isinstance(item, InvalidExperimentStateError)
    ]
    assert len(successes) == 1
    assert len(failures) == 1
    assert "already exists" in str(failures[0])
    assert (
        inspect_final_evaluation_authorization(output, study_root=study_root)
        == successes[0]
    )


@pytest.mark.parametrize(
    ("raw", "cause", "match"),
    [
        (b"[" * 10000 + b"0" + b"]" * 10000, RecursionError, "JSON"),
        (b'{"x":' * 10000 + b"0" + b"}" * 10000, RecursionError, "JSON"),
        (b'{"x":1e999}', ValueError, "canonical"),
        (b'{"x":"\\ud800"}', UnicodeEncodeError, "canonical"),
    ],
    ids=("decoder-array", "decoder-object", "nonfinite", "surrogate"),
)
def test_inspection_classifies_malformed_authorization_before_study_read(
    tmp_path: Path,
    raw: bytes,
    cause: type[Exception],
    match: str,
) -> None:
    output = tmp_path / "authorization"
    output.mkdir()
    artifact = output / "authorization.json"
    artifact.write_bytes(raw)
    absent_study = tmp_path / "never-created-study"

    with pytest.raises(ArtifactIntegrityError, match=match) as exc:
        inspect_final_evaluation_authorization(output, study_root=absent_study)

    assert isinstance(exc.value.__cause__, cause)
    assert artifact.read_bytes() == raw
    assert not absent_study.exists()


def test_malformed_authorization_precedes_existing_unfrozen_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study_root, _, snapshot = _with_baseline(tmp_path, monkeypatch)
    assert study_root.is_dir()
    assert snapshot.freeze is None
    before = _study_file_digests(study_root)
    output = tmp_path / "malformed-authorization"
    output.mkdir()
    raw = b'{"x":1e999}'
    artifact = output / "authorization.json"
    artifact.write_bytes(raw)

    with pytest.raises(ArtifactIntegrityError, match="non-canonical") as exc:
        inspect_final_evaluation_authorization(output, study_root=study_root)

    assert isinstance(exc.value.__cause__, ValueError)
    assert artifact.read_bytes() == raw
    assert _study_file_digests(study_root) == before


def test_inspection_classifies_post_decode_recursion(tmp_path: Path) -> None:
    output = tmp_path / "authorization"
    output.mkdir()
    raw = b'{"x":' * 300 + b"0" + b"}" * 300
    artifact = output / "authorization.json"
    artifact.write_bytes(raw)

    # Isolate the interpreter limit; the decoder succeeds while the recursive
    # canonical conversion exceeds its stack budget on the same input bytes.
    script = """
import json
import sys
from pathlib import Path
from trade_rl.evaluation.experiments import ArtifactIntegrityError
from trade_rl.evaluation.final_test import inspect_final_evaluation_authorization

root = Path(sys.argv[1])
sys.setrecursionlimit(500)
assert type(json.loads((root / "authorization.json").read_bytes())) is dict
try:
    inspect_final_evaluation_authorization(root, study_root=root / "absent-study")
except ArtifactIntegrityError as error:
    assert isinstance(error.__cause__, RecursionError)
    assert "canonical" in str(error)
else:
    raise AssertionError("malformed authorization was accepted")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(output)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert artifact.read_bytes() == raw
