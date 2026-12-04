"""The retired documentation UI is not part of the current software gate."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_documentation_has_one_current_authority() -> None:
    assert (ROOT / "docs/README.md").is_file()
    tracked = subprocess.check_output(["git", "ls-files", "--", "guide"], cwd=ROOT)
    assert not tracked
    assert not (ROOT / ".github/workflows/deploy-guide.yml").exists()
    assert not list((ROOT / "tests/architecture").glob("test_human_guide*.py"))
    assert not (ROOT / "tests/architecture/test_guide_pages_deployment.py").exists()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/README.md" in readme
    assert "github.io/trade_rl" not in readme
    assert "guide/README.md" not in readme


def test_retired_ui_has_no_active_ci_or_dependency_update_path() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "\n  guide:\n" not in workflow
    assert "GUIDE_RESULT" not in workflow
    assert "actions/setup-node" not in workflow
    assert "needs: [core, ppo-runtime, market-store]" in workflow
    assert "needs: [fast, core, ppo-runtime, market-store]" in workflow
    for command in (
        "python -m tools.docs_source_consistency --check",
        "python -m tools.agent_docs_context --check",
        "python -m tools.markdown_links --check",
    ):
        assert workflow.count(command) == 2
    dependabot = (ROOT / ".github/dependabot.yml").read_text(encoding="utf-8")
    assert 'package-ecosystem: "npm"' not in dependabot
