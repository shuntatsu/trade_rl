"""Review-only CI must not repeat Full or weaken the software gate."""

from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"


def _concurrency_group(event_name: str, ref: str = "refs/pull/42/merge") -> str:
    """Interpolate the checked-in group fields, not GitHub scheduler behavior."""
    text = WORKFLOW.read_text(encoding="utf-8")
    assert text.count("\nconcurrency:\n") == 1
    section = text.split("\nconcurrency:\n", 1)[1].split("\njobs:\n", 1)[0]
    groups = [
        line.strip().removeprefix("group: ")
        for line in section.splitlines()
        if line.strip().startswith("group: ")
    ]
    assert len(groups) == 1
    group = groups[0]
    for field, value in (
        ("github.workflow", "CI"),
        ("github.ref", ref),
        ("github.event_name", event_name),
    ):
        group = group.replace("${{ " + field + " }}", value)
    assert "${{" not in group
    return group


def test_latest_event_supersedes_only_its_own_group() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    section = text.split("\nconcurrency:\n", 1)[1].split("\njobs:\n", 1)[0]
    assert section.count("cancel-in-progress:") == 1
    assert "  cancel-in-progress: true\n" in section


def test_review_and_ordinary_pr_ci_use_independent_pending_groups() -> None:
    ordinary = _concurrency_group("pull_request")
    review = _concurrency_group("pull_request_review")
    assert ordinary == "ci-CI-refs/pull/42/merge-pull_request"
    assert review == "ci-CI-refs/pull/42/merge-pull_request_review"
    assert ordinary != review
    assert ordinary != _concurrency_group("pull_request", "refs/pull/43/merge")
    assert ordinary != _concurrency_group("push")


def test_review_triggers_and_required_gate_roster_are_preserved() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "types: [submitted, edited, dismissed]" in text
    assert "  pull_request:\n    branches:\n      - main" in text
    for job in (
        "Fast Push",
        "Lean Core",
        "PPO Runtime",
        "Market Store PostgreSQL",
        "PR Software Verification",
        "Generic Independent Research Review",
    ):
        assert f"name: {job}" in text


def _software_gate() -> str:
    text = WORKFLOW.read_text(encoding="utf-8")
    gate = text.split("  pr-software-verification:\n", 1)[1].split(
        "  independent-review:\n", 1
    )[0]
    assert "needs: [core, ppo-runtime, market-store]" in gate
    assert (
        "if: always() && github.event_name == 'pull_request' "
        "&& github.event.pull_request.base.ref == 'main'"
    ) in gate
    assert "continue-on-error" not in gate
    assert "permissions: {}" in gate
    return gate.split("      - name: Require comprehensive verification\n", 1)[1].split(
        "\n  # Review edits", 1
    )[0]


def test_pr_software_gate_requires_all_three_job_results_without_exceptions() -> None:
    env, run = _software_gate().split("        run: |\n", 1)
    assert textwrap.dedent(env).splitlines() == [
        "env:",
        "  CORE_RESULT: ${{ needs.core.result }}",
        "  PPO_RESULT: ${{ needs.ppo-runtime.result }}",
        "  MARKET_STORE_RESULT: ${{ needs.market-store.result }}",
    ]
    assert textwrap.dedent(run).strip().splitlines() == [
        "set -euo pipefail",
        'test "$CORE_RESULT" = "success"',
        'test "$PPO_RESULT" = "success"',
        'test "$MARKET_STORE_RESULT" = "success"',
    ]


@pytest.mark.parametrize("lane", ["CORE_RESULT", "PPO_RESULT", "MARKET_STORE_RESULT"])
@pytest.mark.parametrize("bad_result", ["failure", "cancelled", "skipped", "", None])
def test_pr_software_gate_refuses_incomplete_lanes(
    lane: str, bad_result: str | None
) -> None:
    run = textwrap.dedent(_software_gate().split("        run: |\n", 1)[1])
    env = {
        **os.environ,
        "CORE_RESULT": "success",
        "PPO_RESULT": "success",
        "MARKET_STORE_RESULT": "success",
    }
    good = subprocess.run(["bash", "-c", run], env=env, check=False)
    assert good.returncode == 0
    if bad_result is None:
        del env[lane]
    else:
        env[lane] = bad_result
    bad = subprocess.run(["bash", "-c", run], env=env, check=False)
    assert bad.returncode != 0


def test_review_event_runs_only_review_validation_on_exact_head() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    review = text.split("  independent-review:\n", 1)[1]
    assert (
        "if: github.event_name == 'pull_request_review' "
        "&& github.event.pull_request.base.ref == 'main'"
    ) in review
    assert "needs:" not in review
    assert "continue-on-error" not in review
    assert "ref: ${{ github.event.pull_request.head.sha }}" in review
    assert "HEAD_SHA: ${{ github.event.pull_request.head.sha }}" in review
    assert 'gh api "repos/${REPO}/pulls/${PR_NUMBER}"' in review
    assert 'gh api --paginate "repos/${REPO}/pulls/${PR_NUMBER}/reviews"' in review
    assert '--expected-head "$HEAD_SHA"' in review
    assert 'if [ "$OUTCOME" = "APPROVED" ]; then' in review
    assert 'elif [ "$OUTCOME" = "BLOCKED" ]; then' in review
    assert 'elif [ "$OUTCOME" = "PENDING" ]; then' in review
    assert "uv sync" not in review
    assert "pytest" not in review


@pytest.mark.parametrize(
    "lane", ["FAST_RESULT", "CORE_RESULT", "PPO_RESULT", "MARKET_STORE_RESULT"]
)
@pytest.mark.parametrize("bad_result", ["failure", "cancelled", "skipped", "", None])
def test_integrated_gate_refuses_incomplete_lanes(lane, bad_result) -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    gate = text.split("  main-integrated-software-verification:\n", 1)[1].split(
        "  pr-software-verification:\n", 1
    )[0]
    assert "needs: [fast, core, ppo-runtime, market-store]" in gate
    run = textwrap.dedent(
        gate.split("        run: |\n", 1)[1].split("\n  # Full software", 1)[0]
    )
    env = {
        **os.environ,
        "FAST_RESULT": "success",
        "CORE_RESULT": "success",
        "PPO_RESULT": "success",
        "MARKET_STORE_RESULT": "success",
    }
    assert subprocess.run(["bash", "-c", run], env=env, check=False).returncode == 0
    if bad_result is None:
        del env[lane]
    else:
        env[lane] = bad_result
    assert subprocess.run(["bash", "-c", run], env=env, check=False).returncode != 0
