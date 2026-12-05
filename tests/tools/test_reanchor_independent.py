"""A new exact reviewed writer anchor can reset the bounded chain, not skip review."""

from pathlib import Path

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import WriterWire
from tests.tools.test_github_coordination_production_rollover_preview import TASK, TOKEN
from tools import github_coordination_cooperative_rollover_http as http
from tools.github_coordination_cooperative_bootstrap import OWNER_ID
from tools.independent_research_review import _render_receipt


@pytest.mark.parametrize("all_writer_paths", [True, False])
def test_exact_new_writer_review_anchor(tmp_path, monkeypatch, all_writer_paths):
    wire = WriterWire(tmp_path, monkeypatch)
    # Re-establish the entire runtime from a normal PR whose first parent
    # contains an older version of the writer. This is a native fixture only.
    current = wire.main
    runtime = Path(__file__).resolve().parents[2]
    files = {
        p.relative_to(runtime).as_posix(): p.read_bytes()
        for p in (runtime / "tools").rglob("*.py")
    }
    files.update({"task.py": b"base\n", "main.py": b"main change\n"})
    changes = (
        http._RUNTIME_WRITER_PATHS
        if all_writer_paths
        else http._RUNTIME_WRITER_PATHS[:-1]
    )
    prior_files = dict(files)
    for name in changes:
        prior_files[name] += b"\n# older synthetic writer runtime\n"
    prior = wire.commit(
        wire.recursive_tree(prior_files), "prior reviewed runtime fixture", current
    )
    tree = wire.recursive_tree(files)
    head = wire.commit(tree, "re-establish reviewed writer fixture", prior)
    merge = wire.commit(tree, "normal exact review merge", prior, head)
    wire.git("update-ref", "refs/heads/main", merge, current)
    wire.main = wire.refs["main"] = merge
    wire.pr["head"]["sha"] = head
    wire.pr["base"]["sha"] = prior
    wire.pr["merge_commit_sha"] = merge
    wire.reviews[0]["commit_id"] = head
    wire.reviews[0]["body"] = _render_receipt(
        {
            "schema": "software_source_review_v2",
            "head_sha": head,
            "publisher_user_id": OWNER_ID,
            "scope": "software-only",
            "disposition": "APPROVED",
            "reviewer_model_id": "fixture-reviewer",
            "review_result": "PASS",
            "blocking_findings": 0,
            "report": "Synthetic independent exact new writer anchor review fixture; no actual GitHub review, approval or production authority is represented.",
        }
    )
    pins = dict(wire.impl_pins, pr_head_sha=head, merge_sha=merge)
    for rid in (200, 201, 202, 203):
        run, names = wire.impl_runs[rid]
        run["head_sha"] = merge if rid == 203 else head
        wire.impl_runs[rid] = (run, names)
    api = http._WriterApi(
        TOKEN,
        task_id=TASK,
        epoch=1,
        source_repository=wire.root,
        implementation=pins,
    )
    if all_writer_paths:
        api.require_reviewed_implementation(merge, pins)
        assert api._implementation_observed is True
        assert {kind for kind, _ in wire.implementation_reads} >= {
            "pr",
            "reviews",
            "threads",
        }
    else:
        with pytest.raises(
            ValueError, match="review did not cover the production writer"
        ):
            api.require_reviewed_implementation(merge, pins)
        assert api._implementation_observed is False
    assert wire.writes == []
