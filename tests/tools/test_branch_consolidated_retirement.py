from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.branch_hygiene import (
    BranchInfo,
    GitHubApi,
    MergedPullRequestSource,
    OpenPullRequestRefs,
    plan_merged_retirement,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _graph(repo: Path) -> tuple[str, str, str, str, str]:
    """Real normal merge with a constituent commit and a separate divergence."""
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "synthetic@example.invalid")
    _git(repo, "config", "user.name", "Synthetic")
    _git(repo, "commit", "--allow-empty", "-qm", "initial")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-qc", "constituent")
    _git(repo, "commit", "--allow-empty", "-qm", "constituent")
    source = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "--allow-empty", "-qm", "carrier")
    carrier = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "main")
    _git(repo, "merge", "--no-ff", "-qm", "accepted merge", carrier)
    merged = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-qc", "divergent", base)
    _git(repo, "commit", "--allow-empty", "-qm", "not integrated")
    divergent = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-q", "main")
    return base, source, carrier, merged, divergent


def _entry(
    number: int,
    name: str,
    sha: str,
    *,
    merged_sha: str | None = None,
    base: str = "main",
    repo: str = "shuntatsu/trade_rl",
) -> dict:
    return {
        "number": number,
        "state": "closed",
        "merged_at": "2026-11-26T00:00:00Z" if merged_sha else None,
        "merge_commit_sha": merged_sha,
        "head": {"ref": name, "sha": sha, "repo": {"full_name": repo}},
        "base": {"ref": base, "repo": {"full_name": "shuntatsu/trade_rl"}},
    }


@pytest.mark.parametrize(
    "carrier_fault",
    [
        None,
        "wrong_head",
        "wrong_merge",
        "nested",
        "unmerged",
        "speculative",
        "fork",
        "foreign_base",
    ],
)
def test_closed_constituents_need_real_main_merge_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, carrier_fault: str | None
) -> None:
    base, source, carrier, merged, divergent = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    branches = (
        BranchInfo("main", merged, False),
        BranchInfo("fix/constituent", source, False),
        BranchInfo("fix/nested-constituent", source, False),
        BranchInfo("fix/old-main", base, False),
        BranchInfo("fix/no-pr", source, False),
        BranchInfo("fix/divergent", divergent, False),
        BranchInfo("fix/moved", source, False),
        BranchInfo("fix/foreign", source, False),
    )
    accepted = _entry(
        10,
        "fix/carrier",
        source if carrier_fault == "wrong_head" else carrier,
        merged_sha=(
            base
            if carrier_fault == "wrong_merge"
            else None
            if carrier_fault == "unmerged"
            else merged
        ),
        base="fix/intermediate" if carrier_fault == "nested" else "main",
        repo="other/repo" if carrier_fault == "fork" else "shuntatsu/trade_rl",
    )
    if carrier_fault == "speculative":
        accepted["merged_at"] = None
    elif carrier_fault == "foreign_base":
        accepted["base"]["repo"]["full_name"] = "other/repo"
    records = [
        accepted,
        _entry(1, "fix/constituent", source),
        _entry(2, "fix/nested-constituent", source, base="fix/other"),
        _entry(3, "fix/old-main", base),
        _entry(4, "fix/divergent", divergent),
        _entry(5, "fix/moved", base),
        _entry(6, "fix/foreign", source, repo="other/repo"),
    ]
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    monkeypatch.setattr(api, "_list_pages", lambda *a, **kw: records)
    result = api.consolidated_pr_source_refs(branches, main_sha=merged)
    assert [
        (x.name, x.sha, x.source_pr_number, x.carrier_pr_number) for x in result
    ] == (
        [("fix/constituent", source, 1, 10), ("fix/nested-constituent", source, 2, 10)]
        if carrier_fault is None
        else []
    )


def test_consolidated_proof_cannot_override_live_or_reserved_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, source, carrier, merged, divergent = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    names = (
        "fix/retire",
        "fix/open",
        "fix/active",
        "fix/protected",
        "research/saved",
        "fix/m1-retain",
        "fix/issue1112-m1-audit-20261123",
        "fix/issue1112-junit-nested-counts-20261124",
        "audit/m1-retained",
        "coordination/task-registry",
        "task/lease",
        "lease/task",
        "agent/T1057-HEAD-ADVANCE-20261203/e0001-shuntatsu",
    )
    branches = (
        BranchInfo("main", merged, False),
        *(BranchInfo(n, source, n == "fix/protected") for n in names),
    )
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    monkeypatch.setattr(
        api,
        "_list_pages",
        lambda *a, **kw: [
            _entry(100, "fix/carrier", carrier, merged_sha=merged),
            *(_entry(i, n, source) for i, n in enumerate(names, 1)),
        ],
    )
    proof = api.consolidated_pr_source_refs(branches, main_sha=merged)
    result = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(
            OpenPullRequestRefs("fix/open", source, "main", merged),
        ),
        active_workflow_branches=frozenset({"fix/active"}),
        reachable_from_main=frozenset({base, source, carrier, merged}),
        merged_pr_sources=(),
        consolidated_pr_sources=proof,
    )
    assert [(x.branch.name, x.reason) for x in result if x.action == "delete"] == [
        ("fix/retire", "exact-closed-pr-consolidated-in-main")
    ]
    from tools.branch_hygiene import apply_merged_retirement

    monkeypatch.setattr(
        api,
        "delete_branches_with_leases",
        lambda *_: pytest.fail("protected ref reached deletion"),
    )
    for name in names[1:]:
        with pytest.raises(ValueError, match="not eligible in preview"):
            apply_merged_retirement(
                api,
                result,
                default_branch="main",
                expected_main_sha=merged,
                reachable_from_main=frozenset({base, source, carrier, merged}),
                include_consolidated_prs=True,
                approved_consolidated_refs=[f"{name}={source}"],
            )


def test_consolidated_roster_duplicate_pr_number_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, source, carrier, merged, _ = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    row = _entry(1, "fix/constituent", source)
    monkeypatch.setattr(
        api,
        "_list_pages",
        lambda *a, **kw: [
            _entry(10, "fix/carrier", carrier, merged_sha=merged),
            row,
            row,
        ],
    )
    with pytest.raises(RuntimeError, match="duplicate.*pull request"):
        api.consolidated_pr_source_refs(
            (
                BranchInfo("main", merged, False),
                BranchInfo("fix/constituent", source, False),
            ),
            main_sha=merged,
        )


@pytest.mark.parametrize("select_both", [False, True])
def test_apply_requires_fresh_consolidated_proof_before_every_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, select_both: bool
) -> None:
    from tools.branch_hygiene import apply_merged_retirement, reachable_commits

    _, source, carrier, merged, _ = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    branches = [
        BranchInfo("main", merged, False),
        BranchInfo("fix/first", source, False),
        BranchInfo("fix/second", source, False),
        BranchInfo("fix/ordinary", carrier, False),
    ]
    records = [
        _entry(10, "fix/carrier", carrier, merged_sha=merged),
        _entry(1, "fix/first", source),
        _entry(2, "fix/second", source),
    ]
    deleted: list[str] = []
    monkeypatch.setattr(api, "_list_pages", lambda *a, **kw: records)
    monkeypatch.setattr(api, "branches", lambda: tuple(branches))
    monkeypatch.setattr(api, "open_pull_request_refs", lambda: ())
    monkeypatch.setattr(api, "active_workflow_branch_names", lambda: frozenset())
    ordinary = (MergedPullRequestSource("fix/ordinary", carrier),)
    monkeypatch.setattr(api, "merged_pr_source_refs", lambda: ordinary)
    proof = api.consolidated_pr_source_refs(branches, main_sha=merged)
    reachable = reachable_commits((merged,))
    decisions = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=reachable,
        consolidated_pr_sources=proof,
        merged_pr_sources=ordinary,
    )

    def delete(batch: tuple[BranchInfo, ...]) -> None:
        assert len(batch) == 1
        deleted.append(batch[0].name)
        branches.remove(batch[0])
        # The other exact source's closed evidence is no longer in the roster.
        records.pop()

    monkeypatch.setattr(api, "delete_branches_with_leases", delete)
    # Opt-in is mandatory even with a proof in the preview.
    with pytest.raises(RuntimeError, match="changed before retirement"):
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=merged,
            reachable_from_main=reachable,
            batch_size=1,
        )
    assert deleted == []
    with pytest.raises(ValueError, match="explicit exact ref"):
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=merged,
            reachable_from_main=reachable,
            batch_size=1,
            include_consolidated_prs=True,
        )
    assert deleted == []
    for invalid in (
        [f"fix/first={merged}"],
        [f"fix/unknown={source}"],
        [f"fix/ordinary={carrier}"],
        ["fix/first=bad-sha"],
        [f"fix/first={source}", f"fix/first={source}"],
    ):
        with pytest.raises(ValueError):
            apply_merged_retirement(
                api,
                decisions,
                default_branch="main",
                expected_main_sha=merged,
                reachable_from_main=reachable,
                include_consolidated_prs=True,
                approved_consolidated_refs=invalid,
            )
        assert deleted == []
    scope = [f"fix/first={source}"]
    if select_both:
        scope.append(f"fix/second={source}")
    kwargs = dict(
        default_branch="main",
        expected_main_sha=merged,
        reachable_from_main=reachable,
        batch_size=1,
        include_consolidated_prs=True,
        approved_consolidated_refs=scope,
    )
    if select_both:
        with pytest.raises(RuntimeError, match="changed before retirement"):
            apply_merged_retirement(api, decisions, **kwargs)
    else:
        assert apply_merged_retirement(api, decisions, **kwargs) == ("fix/first",)
    assert deleted == ["fix/first"]
    assert [x.name for x in branches] == ["main", "fix/second", "fix/ordinary"]


def test_carrier_uses_actual_second_parent_when_multiple_prs_share_merge_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, source, carrier, merged, _ = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    monkeypatch.setattr(
        api,
        "_list_pages",
        lambda *a, **kw: [
            _entry(4, "fix/redundant", source, merged_sha=merged),
            _entry(20, "fix/carrier", carrier, merged_sha=merged),
            _entry(21, "fix/carrier-alias", carrier, merged_sha=merged),
            _entry(1, "fix/constituent", source),
        ],
    )
    proof = api.consolidated_pr_source_refs(
        (
            BranchInfo("main", merged, False),
            BranchInfo("fix/constituent", source, False),
        ),
        main_sha=merged,
    )
    assert len(proof) == 1 and proof[0].carrier_pr_number == 20


def test_apply_refuses_main_change_during_consolidated_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.branch_hygiene import apply_merged_retirement, reachable_commits

    _, source, carrier, merged, divergent = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    branches = [
        BranchInfo("main", merged, False),
        BranchInfo("fix/constituent", source, False),
    ]
    monkeypatch.setattr(
        api,
        "_list_pages",
        lambda *a, **kw: [
            _entry(10, "fix/carrier", carrier, merged_sha=merged),
            _entry(1, "fix/constituent", source),
        ],
    )
    monkeypatch.setattr(api, "branches", lambda: tuple(branches))
    monkeypatch.setattr(api, "open_pull_request_refs", lambda: ())
    monkeypatch.setattr(api, "active_workflow_branch_names", lambda: frozenset())
    monkeypatch.setattr(api, "merged_pr_source_refs", lambda: ())
    original = api.consolidated_pr_source_refs
    proof = original(branches, main_sha=merged)
    reachable = reachable_commits((merged,))
    decisions = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=reachable,
        consolidated_pr_sources=proof,
    )

    def drift(entries, *, main_sha):
        result = original(entries, main_sha=main_sha)
        branches[0] = BranchInfo("main", divergent, False)
        return result

    monkeypatch.setattr(api, "consolidated_pr_source_refs", drift)
    monkeypatch.setattr(
        api,
        "delete_branches_with_leases",
        lambda *_: pytest.fail("drift reached deletion"),
    )
    with pytest.raises(RuntimeError, match="main changed during consolidated proof"):
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=merged,
            reachable_from_main=reachable,
            include_consolidated_prs=True,
            approved_consolidated_refs=[f"fix/constituent={source}"],
        )


def test_unscoped_consolidated_cli_apply_refuses_before_api() -> None:
    from tools.branch_hygiene import main

    with pytest.raises(ValueError, match="explicit exact ref"):
        main(
            [
                "--repository",
                "shuntatsu/trade_rl",
                "--retire-merged",
                "--apply",
                "--include-consolidated",
            ]
        )


def test_octopus_first_introduction_is_not_normal_carrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, source, carrier, _, divergent = _graph(tmp_path)
    _git(tmp_path, "reset", "--hard", base)
    # Independent third parent with a real commit. commit-tree makes the
    # parent-count oracle independent of git merge strategy selection.
    tree = _git(tmp_path, "rev-parse", f"{base}^{{tree}}")
    octopus = _git(
        tmp_path,
        "commit-tree",
        tree,
        "-p",
        base,
        "-p",
        carrier,
        "-p",
        divergent,
        "-m",
        "octopus",
    )
    assert len(_git(tmp_path, "show", "-s", "--format=%P", octopus).split()) == 3
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    monkeypatch.setattr(
        api,
        "_list_pages",
        lambda *a, **kw: [
            _entry(10, "fix/carrier", carrier, merged_sha=octopus),
            _entry(1, "fix/constituent", source),
        ],
    )
    assert (
        api.consolidated_pr_source_refs(
            (
                BranchInfo("main", octopus, False),
                BranchInfo("fix/constituent", source, False),
            ),
            main_sha=octopus,
        )
        == ()
    )


def test_later_authenticated_merge_cannot_relabel_earlier_introduction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, source, carrier, first, _ = _graph(tmp_path)
    _git(tmp_path, "switch", "-qc", "later", first)
    _git(tmp_path, "commit", "--allow-empty", "-qm", "later carrier")
    later = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "switch", "-q", "main")
    _git(tmp_path, "merge", "--no-ff", "-qm", "authenticated later merge", later)
    final = _git(tmp_path, "rev-parse", "HEAD")
    assert _git(tmp_path, "show", "-s", "--format=%P", final).split() == [first, later]
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    records = [
        _entry(10, "fix/later", later, merged_sha=final),
        _entry(1, "fix/constituent", source),
    ]

    def roster(path, **query):
        assert path == "pulls" and query == {"state": "closed"}
        return records

    monkeypatch.setattr(api, "_list_pages", roster)
    branches = (
        BranchInfo("main", final, False),
        BranchInfo("fix/constituent", source, False),
    )
    assert api.consolidated_pr_source_refs(branches, main_sha=final) == ()
    records.append(_entry(20, "fix/first-carrier", carrier, merged_sha=first))
    proof = api.consolidated_pr_source_refs(branches, main_sha=final)
    assert len(proof) == 1 and proof[0].carrier_pr_number == 20
    records[-1]["state"] = "open"
    with pytest.raises(RuntimeError, match="closed pull request roster"):
        api.consolidated_pr_source_refs(branches, main_sha=final)


@pytest.mark.parametrize(
    "extra",
    [
        ["--apply", "--consolidated-ref", "fix/x=" + "a" * 40],
        ["--include-consolidated", "--consolidated-ref", "fix/x=" + "a" * 40],
        ["--apply", "--include-consolidated", "--consolidated-ref", "fix/x=bad"],
        [
            "--apply",
            "--include-consolidated",
            "--consolidated-ref",
            "fix/x=" + "0" * 40,
        ],
    ],
)
def test_consolidated_cli_rejects_invalid_scope_before_api(
    extra: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.branch_hygiene import main

    def forbidden(*args, **kwargs):
        pytest.fail("invalid scope reached API construction")

    monkeypatch.setattr("tools.branch_hygiene.GitHubApi", forbidden)
    with pytest.raises(ValueError):
        main(
            [
                "--repository",
                "shuntatsu/trade_rl",
                "--retire-merged",
                "--token",
                "fake",
                *extra,
            ]
        )


@pytest.mark.parametrize("scope", ["direct", "nested", "consolidated", "constituent"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("head.ref", "bad ref"),
        ("head.ref", "bad/*"),
        ("head.ref", "bad/../ref"),
        ("head.ref", "bad/.lock"),
        ("head.sha", "0" * 40),
        ("base.ref", "bad ref"),
        ("base.ref", "bad/*"),
        ("base.ref", None),
        ("base.ref", 3),
        ("base.ref", []),
        ("head.ref", None),
        ("head.ref", 3),
        ("head.sha", None),
        ("head.sha", 3),
        ("head.sha", []),
        ("head.sha", "G" * 40),
        ("head.sha", "a" * 39),
    ],
)
def test_closed_pr_ref_identity_fail_closed(
    monkeypatch: pytest.MonkeyPatch, scope: str, field: str, value: object
) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    record = _entry(
        10,
        "fix/source",
        "a" * 40,
        merged_sha=None if scope == "constituent" else "b" * 40,
        base="fix/intermediate" if scope in {"nested", "constituent"} else "main",
    )
    side, key = field.split(".")
    record[side][key] = value
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: [record])
    monkeypatch.setattr(
        "tools.branch_hygiene._consolidated_source_proofs",
        lambda *a, **kw: pytest.fail("malformed identity reached carrier proof"),
    )
    with pytest.raises(RuntimeError, match="ref is malformed"):
        if scope in {"consolidated", "constituent"}:
            api.consolidated_pr_source_refs(
                (BranchInfo("main", "b" * 40, False),), main_sha="b" * 40
            )
        else:
            api.merged_pr_source_refs(include_nested=scope == "nested")


def test_closed_pr_ref_identity_valid_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    records = [
        _entry(10, "fix/日本語", "a" * 40, merged_sha="b" * 40),
        _entry(11, "fix/nested", "c" * 40, merged_sha="d" * 40, base="fix/中間"),
        _entry(12, "fix/fork", "e" * 40, merged_sha="f" * 40, repo="other/repo"),
    ]
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: records)
    assert api.merged_pr_source_refs() == (
        MergedPullRequestSource("fix/日本語", "a" * 40),
    )
    assert api.merged_pr_source_refs(include_nested=True) == (
        MergedPullRequestSource("fix/日本語", "a" * 40),
        MergedPullRequestSource("fix/nested", "c" * 40),
    )


@pytest.mark.parametrize("scope", ["direct", "nested", "consolidated"])
@pytest.mark.parametrize("bad_repo", [None, 7, []])
def test_deleted_head_does_not_hide_malformed_base_repository(
    monkeypatch: pytest.MonkeyPatch, scope: str, bad_repo: object
) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    record = _entry(10, "fix/source", "a" * 40, merged_sha="b" * 40)
    record["head"]["repo"] = None
    record["base"]["repo"] = bad_repo
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: [record])
    monkeypatch.setattr(
        "tools.branch_hygiene._consolidated_source_proofs",
        lambda *a, **kw: pytest.fail("malformed base repository reached carrier proof"),
    )
    with pytest.raises(RuntimeError, match="repository"):
        if scope == "consolidated":
            api.consolidated_pr_source_refs(
                (BranchInfo("main", "b" * 40, False),), main_sha="b" * 40
            )
        else:
            api.merged_pr_source_refs(include_nested=scope == "nested")


@pytest.mark.parametrize("head_repo", [None, {"full_name": "other/repo"}])
@pytest.mark.parametrize("scope", ["direct", "nested", "consolidated"])
def test_out_of_scope_head_does_not_hide_malformed_local_base_ref(
    monkeypatch: pytest.MonkeyPatch, scope: str, head_repo: object
) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    record = _entry(10, "fix/source", "a" * 40, merged_sha="b" * 40, base="bad ref")
    record["head"]["repo"] = head_repo
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: [record])
    monkeypatch.setattr(
        "tools.branch_hygiene._consolidated_source_proofs",
        lambda *a, **kw: pytest.fail("malformed base ref reached carrier proof"),
    )
    with pytest.raises(RuntimeError, match="base ref is malformed"):
        if scope == "consolidated":
            api.consolidated_pr_source_refs(
                (BranchInfo("main", "b" * 40, False),), main_sha="b" * 40
            )
        else:
            api.merged_pr_source_refs(include_nested=scope == "nested")


@pytest.mark.parametrize("bad_sha", [None, 3, [], "0" * 40, "G" * 40])
def test_consolidated_malformed_carrier_merge_identity(
    monkeypatch: pytest.MonkeyPatch, bad_sha: object
) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    record = _entry(10, "fix/carrier", "a" * 40, merged_sha="b" * 40)
    record["merge_commit_sha"] = bad_sha
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: [record])
    monkeypatch.setattr(
        "tools.branch_hygiene._consolidated_source_proofs",
        lambda *a, **kw: pytest.fail("malformed carrier reached proof"),
    )
    with pytest.raises(RuntimeError, match="commit identity is malformed"):
        api.consolidated_pr_source_refs(
            (BranchInfo("main", "b" * 40, False),), main_sha="b" * 40
        )


@pytest.mark.parametrize("constituent", [False, True])
def test_consolidated_unicode_and_out_of_scope_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, constituent: bool
) -> None:
    _, source, carrier, merged, _ = _graph(tmp_path)
    monkeypatch.chdir(tmp_path)
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    shape = (
        {"merged_sha": None, "base": "fix/中間"}
        if constituent
        else {"merged_sha": merged}
    )
    deleted = _entry(4, "fix/deleted", source, **shape)
    deleted["head"]["repo"] = None
    foreign_base = _entry(5, "fix/foreign-base", source, **shape)
    foreign_base["base"]["repo"]["full_name"] = "other/repo"
    records = [
        _entry(10, "fix/carrier", carrier, merged_sha=merged),
        _entry(1, "fix/日本語", source, base="fix/中間"),
        _entry(3, "fix/fork", source, repo="other/repo", **shape),
        deleted,
        foreign_base,
    ]
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: records)
    expected = (MergedPullRequestSource("fix/carrier", carrier),)
    assert api.merged_pr_source_refs() == expected
    assert api.merged_pr_source_refs(include_nested=True) == expected
    branches = (
        BranchInfo("main", merged, False),
        *(
            BranchInfo(n, source, False)
            for n in ("fix/日本語", "fix/fork", "fix/deleted", "fix/foreign-base")
        ),
    )
    proof = api.consolidated_pr_source_refs(branches, main_sha=merged)
    assert [
        (x.name, x.sha, x.source_pr_number, x.carrier_pr_number) for x in proof
    ] == [("fix/日本語", source, 1, 10)]


@pytest.mark.parametrize("scope", ["direct", "nested", "carrier", "constituent"])
@pytest.mark.parametrize("side", ["base", "head"])
@pytest.mark.parametrize(
    "bad_repo",
    [
        {},
        {"full_name": None},
        {"full_name": 3},
        {"full_name": ""},
        {"full_name": []},
        {"full_name": "owner/../repo"},
        {"full_name": "owner/."},
        {"full_name": "owner /repo"},
    ],
)
def test_closed_pr_repository_identity_fail_closed(
    monkeypatch: pytest.MonkeyPatch, scope: str, side: str, bad_repo: object
) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    record = _entry(
        10,
        "fix/source",
        "a" * 40,
        merged_sha=None if scope == "constituent" else "b" * 40,
        base="fix/intermediate" if scope in {"nested", "constituent"} else "main",
    )
    record[side]["repo"] = bad_repo
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: [record])
    monkeypatch.setattr(
        "tools.branch_hygiene._consolidated_source_proofs",
        lambda *a, **kw: pytest.fail("malformed repository reached proof"),
    )
    with pytest.raises(RuntimeError, match="repository"):
        if scope in {"carrier", "constituent"}:
            api.consolidated_pr_source_refs(
                (BranchInfo("fix/source", "a" * 40, False),), main_sha="b" * 40
            )
        else:
            api.merged_pr_source_refs(include_nested=scope == "nested")


@pytest.mark.parametrize("scope", ["direct", "nested", "carrier", "constituent"])
def test_closed_pr_missing_head_repo_is_not_deleted(
    monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    record = _entry(
        10,
        "fix/source",
        "a" * 40,
        merged_sha=None if scope == "constituent" else "b" * 40,
        base="fix/intermediate" if scope in {"nested", "constituent"} else "main",
    )
    del record["head"]["repo"]
    monkeypatch.setattr(api, "_request_json", lambda *a, **kw: [record])
    monkeypatch.setattr(
        "tools.branch_hygiene._consolidated_source_proofs",
        lambda *a, **kw: pytest.fail("missing repository reached proof"),
    )
    with pytest.raises(RuntimeError, match="repository"):
        if scope in {"carrier", "constituent"}:
            api.consolidated_pr_source_refs(
                (BranchInfo("fix/source", "a" * 40, False),), main_sha="b" * 40
            )
        else:
            api.merged_pr_source_refs(include_nested=scope == "nested")
