"""Bulk inventory must be observationally equivalent and fail closed."""

from copy import deepcopy

import pytest

from tests.tools.test_github_work_inventory import FakeAllIssueApi, _closed_projection
from tools.agent_repo.coordination.github_state import render_status_comment
from tools.branch_hygiene import BranchInfo
from tools.github_work_inventory import build_inventory


class BulkWire(FakeAllIssueApi):
    def __init__(self):
        super().__init__()
        self.issue_rows = [
            {"number": n, "state": "closed" if n != 810 else "open"}
            for n in range(810, 850)
        ]
        status = _closed_projection()
        self.branch_rows += (BranchInfo(status.lease_branch, "f" * 40, False),)
        self.issue_comments_by_id = {
            810: [{"body": "one"}] * 98,
            811: [{"body": render_status_comment(status)}],
            812: [{"body": "other"}],
        }
        self.pr_rows = [
            {
                "number": 900,
                "pull_request": {},
                "comments": 1,
                "repository_url": f"https://api.github.com/repos/{self.repository}",
            }
        ]
        self.pr_comment = dict(
            id=1, issue_url=f"https://api.github.com/repos/{self.repository}/issues/900"
        )
        self.bulk_reads = []
        self.individual_reads = []
        self.fault = None
        self.scans = 0

    def all_issues(self):
        return super().all_issues() + self.pr_rows

    def issue_comments(self, issue_number):
        self.individual_reads.append(issue_number)
        return super().issue_comments(issue_number)

    def repository_comment_page(self, page):
        self.bulk_reads.append(page)
        if page == 1:
            self.scans += 1
        rows = []
        # Call the existing per-Issue fake directly, without counting those
        # synthetic payload construction operations as HTTP requests.
        for item in self.issue_rows:
            rows.extend(FakeAllIssueApi.issue_comments(self, item["number"]))
        if self.pr_comment is not None:
            rows.append(dict(self.pr_comment))
        rows = deepcopy(rows)
        if self.fault == "missing":
            rows.pop(0)
        elif self.fault == "duplicate":
            rows[-1]["id"] = rows[0]["id"]
        elif self.fault == "foreign":
            rows[-1]["issue_url"] = "https://api.github.com/repos/other/repo/issues/900"
        elif self.fault == "unknown":
            rows[-1]["issue_url"] = (
                f"https://api.github.com/repos/{self.repository}/issues/999"
            )
        elif self.fault == "late-body" and self.scans == 2:
            rows[0]["body"] = "different"
        elif self.fault == "late-author" and self.scans == 2:
            rows[0]["user"]["id"] += 1
        elif self.fault == "late-id" and self.scans == 2:
            rows[0]["id"] += 9999
        elif self.fault == "late-time" and self.scans == 2:
            rows[0]["updated_at"] = "2026-11-04T00:00:01Z"
        return rows[(page - 1) * 100 : page * 100]


def test_bulk_inventory_matches_per_issue_report_and_reads_all_bodies_twice():
    api = BulkWire()
    ordinary = build_inventory(api, include_closed_issues=True)
    assert len(api.individual_reads) == 80
    api.individual_reads.clear()
    bulk = build_inventory(api, include_closed_issues=True, bulk_comments=True)
    assert bulk == ordinary
    assert api.bulk_reads == [1, 2, 1, 2]
    assert not api.individual_reads
    assert bulk["task_projection_count"] == 1
    assert bulk["task_registry_complete"] is False


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "comments count differs"),
        ("duplicate", "duplicate repository comment ID"),
        ("foreign", "repository comment Issue identity differs"),
        ("unknown", "unknown Issue/PR"),
        ("late-body", "comments changed during inventory"),
        ("late-author", "comments changed during inventory"),
        ("late-id", "comments changed during inventory"),
        ("late-time", "comments changed during inventory"),
    ],
)
def test_bulk_inventory_rejects_count_identity_and_readback_drift(fault, reason):
    api = BulkWire()
    api.fault = fault
    with pytest.raises((ValueError, RuntimeError), match=reason):
        build_inventory(api, include_closed_issues=True, bulk_comments=True)
    assert not api.individual_reads


def test_bulk_exact_multiple_requires_empty_terminal_page():
    api = BulkWire()
    api.pr_rows[0]["comments"] = 0
    api.pr_comment = None
    # There are exactly 100 relevant Issue comments on page one; no PR row
    # is needed to claim the first short/empty terminal page.
    report = build_inventory(api, include_closed_issues=True, bulk_comments=True)
    assert api.bulk_reads == [1, 2, 1, 2]
    assert report["task_projection_count"] == 1


def test_bulk_falls_back_before_any_read_when_estimated_more_expensive():
    api = BulkWire()
    api.pr_rows[0]["comments"] = 10000
    report = build_inventory(api, include_closed_issues=True, bulk_comments=True)
    assert report["task_projection_count"] == 1
    assert len(api.individual_reads) == 80
    assert api.bulk_reads == []
