from pathlib import Path

import pytest

from tests.evaluation.experiments.test_workflow import _created_study
from trade_rl.evaluation.experiments import ArtifactIntegrityError, inspect_study


@pytest.mark.parametrize("name", ["０００１", "٠٠٠١", "000²", "0000", "000a"])
def test_inspection_rejects_noncanonical_experiment_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    root, _, snapshot = _created_study(tmp_path, monkeypatch)
    assert inspect_study(root) == snapshot
    (root / "experiments" / name).mkdir(parents=True)
    with pytest.raises(ArtifactIntegrityError, match="directory sequence is malformed"):
        inspect_study(root)


def test_ascii_sequence_reaches_baseline_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _ = _created_study(tmp_path, monkeypatch)
    (root / "experiments" / "0001").mkdir(parents=True)
    with pytest.raises(ArtifactIntegrityError, match="require a published baseline"):
        inspect_study(root)
