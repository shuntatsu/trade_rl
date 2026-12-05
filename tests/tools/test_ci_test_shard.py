"""The full suite may be split, but no collected item may disappear."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from tools.ci_test_shard import collection_digest, shard_index, verify_reports

ROOT = Path(__file__).resolve().parents[2]
HEAD = "a" * 40


def _reports(root: Path, items: list[str], count: int = 4) -> list[Path]:
    paths = []
    for index in range(count):
        directory = root / f"shard-{index}"
        directory.mkdir()
        path = directory / "core-shard.json"
        path.write_text(
            json.dumps(
                {
                    "schema": "ci_test_shard_v2",
                    "head": HEAD,
                    "index": index,
                    "count": count,
                    "collection_count": len(items),
                    "collection_digest": collection_digest(items),
                    "completed": sorted(
                        item for item in items if shard_index(item, count) == index
                    ),
                    "phase_reports": {
                        item: [
                            ["setup", "passed", None],
                            ["call", "passed", None],
                            ["teardown", "passed", None],
                        ]
                        for item in items
                        if shard_index(item, count) == index
                    },
                    "collection_skips": [],
                }
            )
        )
        paths.append(path)
    return paths


def test_partition_is_exhaustive_order_independent_and_stable(tmp_path: Path) -> None:
    items = [f"tests/test_example.py::test_cases[{i}]" for i in range(120)]
    assert collection_digest(items) == collection_digest(list(reversed(items)))
    assert [shard_index(item, 4) for item in items[:5]] == [1, 2, 0, 0, 2]
    _reports(tmp_path, items)
    assert verify_reports(tmp_path, count=4, head=HEAD, expected_items=items) == len(
        items
    )


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "duplicate_index",
        "wrong_head",
        "wrong_count",
        "omission",
        "duplicate_item",
        "wrong_shard",
        "collection_drift",
        "empty",
        "malformed",
    ],
)
def test_verifier_refuses_incomplete_or_inconsistent_reports(
    tmp_path: Path, case: str
) -> None:
    items = [f"tests/test_example.py::test_cases[{i}]" for i in range(120)]
    paths = _reports(tmp_path, items)
    path = paths[0]
    data = json.loads(path.read_text())
    if case == "missing":
        path.unlink()
    elif case == "malformed":
        path.write_text("not JSON")
    else:
        if case == "duplicate_index":
            data["index"] = 1
        elif case == "wrong_head":
            data["head"] = "b" * 40
        elif case == "wrong_count":
            data["count"] = 3
        elif case == "omission":
            data["completed"].pop()
        elif case == "duplicate_item":
            data["completed"].append(data["completed"][0])
        elif case == "wrong_shard":
            data["completed"].append(json.loads(paths[1].read_text())["completed"][0])
        elif case == "collection_drift":
            data["collection_digest"] = "0" * 64
        elif case == "empty":
            data["completed"] = []
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_reports(tmp_path, count=4, head=HEAD, expected_items=items)


@pytest.mark.parametrize("key", ["head", "index", "completed", "schema"])
def test_verifier_rejects_duplicate_receipt_keys(tmp_path: Path, key: str) -> None:
    items = [f"tests/test_example.py::test_cases[{i}]" for i in range(120)]
    path = _reports(tmp_path, items)[0]
    original = path.read_text()
    path.write_text("{" + json.dumps(key) + ": null, " + original[1:])
    with pytest.raises(ValueError, match="unreadable shard receipt"):
        verify_reports(tmp_path, count=4, head=HEAD, expected_items=items)


def _run_shard(
    root: Path, index: int, count: int, report: Path, *extra: str
) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tools.ci_test_shard",
            "--ci-shard-index",
            str(index),
            "--ci-shard-count",
            str(count),
            "--ci-shard-head",
            HEAD,
            "--ci-shard-report",
            str(report),
            *extra,
            "test_sample.py",
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )


def test_real_pytest_invocations_cover_skipped_and_passed_items(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n@pytest.mark.parametrize('i', range(24))\ndef test_items(i):\n    if i % 5 == 0: pytest.skip('control')\n    assert i >= 0\n"
    )
    root = tmp_path / "reports"
    root.mkdir()
    for index in range(4):
        directory = root / f"shard-{index}"
        directory.mkdir()
        run = _run_shard(tmp_path, index, 4, directory / "core-shard.json")
        assert run.returncode == 0, run.stdout + run.stderr
    assert (
        verify_reports(
            root,
            count=4,
            head=HEAD,
            expected_items=[f"test_sample.py::test_items[{i}]" for i in range(24)],
        )
        == 24
    )


@pytest.mark.parametrize("extra", [(), ("--collect-only",)])
def test_failed_or_collection_only_run_never_publishes_success(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    (tmp_path / "test_sample.py").write_text("def test_bad():\n    assert False\n")
    report = tmp_path / "core-shard.json"
    index = shard_index("test_sample.py::test_bad", 4)
    run = _run_shard(tmp_path, index, 4, report, *extra)
    assert run.returncode != 0
    assert not report.exists()


def test_invalid_shard_options_refused(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text("def test_ok(): pass\n")
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 4, 4, report)
    assert run.returncode != 0
    assert not report.exists()


def test_premature_success_exit_cannot_issue_receipt(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text(
        "import pytest\ndef test_early_exit(): pytest.exit('early', returncode=0)\ndef test_later(): pass\n"
    )
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report)
    assert run.returncode != 0
    assert not report.exists()


def test_filtered_or_stale_receipt_cannot_claim_completion(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text("def test_ok(): pass\n")
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report, "-k", "test_ok")
    assert run.returncode != 0
    assert not report.exists()
    report.write_text("prior attempt")
    run = _run_shard(tmp_path, 0, 1, report)
    assert run.returncode != 0
    assert report.read_text() == "prior attempt"


def test_all_shards_agreeing_on_incomplete_collection_is_rejected(
    tmp_path: Path,
) -> None:
    items = [f"tests/test_example.py::test_cases[{i}]" for i in range(120)]
    _reports(tmp_path, items[:-1])
    with pytest.raises(ValueError, match="independent full collection"):
        verify_reports(tmp_path, count=4, head=HEAD, expected_items=items)


@pytest.mark.parametrize("mode", ["--setup-only", "--setup-plan"])
def test_nonexecuting_setup_modes_cannot_issue_receipt(
    tmp_path: Path, mode: str
) -> None:
    (tmp_path / "test_sample.py").write_text("def test_must_execute(): assert False\n")
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report, mode)
    assert run.returncode != 0
    assert not report.exists()


def test_logfinish_without_execution_phases_is_not_completion(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text("def test_must_execute(): assert False\n")
    (tmp_path / "conftest.py").write_text(
        "import pytest\n"
        "@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_runtest_protocol(item, nextitem):\n"
        "    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)\n"
        "    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)\n"
        "    return True\n"
    )
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report)
    assert run.returncode != 0
    assert not report.exists()


def test_real_setup_skip_call_skip_and_xfail_keep_valid_completion(
    tmp_path: Path,
) -> None:
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n"
        "def test_pass(): pass\n"
        "@pytest.mark.skip(reason='setup skip')\n"
        "def test_setup_skip(): assert False\n"
        "def test_call_skip(): pytest.skip('call skip')\n"
        "@pytest.mark.xfail(run=False, reason='expected no call')\n"
        "def test_no_run_xfail(): assert False\n"
        "@pytest.mark.xfail(reason='expected call failure')\n"
        "def test_call_xfail(): assert False\n"
    )
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report)
    assert run.returncode == 0, run.stdout + run.stderr
    assert len(json.loads(report.read_text())["completed"]) == 5


# These are the five module placements derived from the ordinary CI trace;
# include parameterized and class-based node IDs, and avoid prefix matching.
_AFFINITY_CASES = (("tests/tools/tier_d_nonrl/test_task18_native_artifact.py", 3),)


@pytest.mark.parametrize("module,expected", _AFFINITY_CASES)
def test_measured_module_fixture_affinity(module: str, expected: int) -> None:
    nodes = [f"{module}::TestShared::test_work[{i}]" for i in range(16)]
    assert {shard_index(node, 4) for node in nodes} == {expected}
    # Other shard counts keep the prior deterministic hash contract.
    assert [shard_index(node, 3) for node in nodes] == [
        int.from_bytes(sha256(node.encode()).digest()[:8], "big") % 3 for node in nodes
    ]
    similar = [f"{module}.copy.py::test_work[{i}]" for i in range(16)]
    assert [shard_index(node, 4) for node in similar] == [
        int.from_bytes(sha256(node.encode()).digest()[:8], "big") % 4
        for node in similar
    ]


def test_affinity_receipts_cover_whole_roster_and_reject_old_assignment(
    tmp_path: Path,
) -> None:
    items = [f"tests/test_example.py::test_cases[{i}]" for i in range(120)]
    items += [
        f"{module}::test_group[{i}]" for module, _ in _AFFINITY_CASES for i in range(8)
    ]
    paths = _reports(tmp_path, items)
    assert verify_reports(tmp_path, count=4, head=HEAD, expected_items=items) == len(
        items
    )
    # Even a complete receipt union cannot be reused under an old placement.
    for index, path in enumerate(paths):
        record = json.loads(path.read_text())
        record["completed"] = sorted(
            node
            for node in items
            if int.from_bytes(sha256(node.encode()).digest()[:8], "big") % 4 == index
        )
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="wrong shard"):
        verify_reports(tmp_path, count=4, head=HEAD, expected_items=items)


def test_measured_module_fixture_runs_once_in_real_shards(tmp_path: Path) -> None:
    module, expected = _AFFINITY_CASES[0]
    path = tmp_path / module
    path.parent.mkdir(parents=True)
    path.write_text(
        "from pathlib import Path\nimport pytest\n"
        "@pytest.fixture(scope='module')\n"
        "def shared():\n"
        "    with Path('fixture-count.txt').open('a') as log: log.write('setup\\n')\n"
        "    return 7\n"
        "@pytest.mark.parametrize('i', range(16))\n"
        "def test_work(shared, i): assert shared == 7 and i >= 0\n"
    )
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n@pytest.mark.parametrize('i', range(24))\n"
        "def test_items(i): assert i >= 0\n"
    )
    root = tmp_path / "reports"
    root.mkdir()
    for index in range(4):
        directory = root / f"shard-{index}"
        directory.mkdir()
        report = directory / "core-shard.json"
        run = _run_shard(tmp_path, index, 4, report, module)
        assert run.returncode == 0, run.stdout + run.stderr
        nodes = json.loads(report.read_text())["completed"]
        assert sum(node.startswith(module + "::") for node in nodes) == (
            16 if index == expected else 0
        )
    assert (tmp_path / "fixture-count.txt").read_text().splitlines() == ["setup"]
    items = [f"{module}::test_work[{i}]" for i in range(16)]
    items += [f"test_sample.py::test_items[{i}]" for i in range(24)]
    assert verify_reports(root, count=4, head=HEAD, expected_items=items) == 40


# Candidate eight-way placements are derived from the recorded slow-test
# durations; each expensive module's fixture remains in one pytest process.
_EIGHT_AFFINITY_CASES = (
    ("tests/tools/tier_d_nonrl/test_task18_native_recovery.py", 3),
    ("tests/tools/tier_d_nonrl/test_task18_native_artifact.py", 1),
)


@pytest.mark.parametrize("module,expected", _EIGHT_AFFINITY_CASES)
def test_eight_way_fixture_affinity(module: str, expected: int) -> None:
    nodes = [f"{module}::TestShared::test_work[{i}]" for i in range(16)]
    assert {shard_index(node, 8) for node in nodes} == {expected}
    for count in (1, 2, 3, 5, 6, 16):
        assert [shard_index(node, count) for node in nodes] == [
            int.from_bytes(sha256(node.encode()).digest()[:8], "big") % count
            for node in nodes
        ]
    similar = [f"{module}.copy.py::test_work[{i}]" for i in range(16)]
    assert [shard_index(node, 8) for node in similar] == [
        int.from_bytes(sha256(node.encode()).digest()[:8], "big") % 8
        for node in similar
    ]


def test_eight_way_real_shards_reuse_each_fixture_and_verify_all_nodes(
    tmp_path: Path,
) -> None:
    modules = [module for module, _ in _EIGHT_AFFINITY_CASES]
    items = []
    for module in modules:
        path = tmp_path / module
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "from pathlib import Path\nimport pytest\n"
            "@pytest.fixture(scope='module')\n"
            "def shared():\n"
            f"    with Path('fixture-count.txt').open('a') as log: log.write({(module + chr(10))!r})\n"
            "    return 7\n"
            "@pytest.mark.parametrize('i', range(16))\n"
            "def test_work(shared, i): assert shared == 7 and i >= 0\n"
        )
        items.extend(f"{module}::test_work[{i}]" for i in range(16))
    (tmp_path / "test_sample.py").write_text(
        "import pytest\n@pytest.mark.parametrize('i', range(120))\n"
        "def test_items(i): assert i >= 0\n"
    )
    items.extend(f"test_sample.py::test_items[{i}]" for i in range(120))
    root = tmp_path / "reports"
    root.mkdir()
    paths = []
    for index in range(8):
        directory = root / f"shard-{index}"
        directory.mkdir()
        report = directory / "core-shard.json"
        run = _run_shard(tmp_path, index, 8, report, *modules)
        assert run.returncode == 0, run.stdout + run.stderr
        paths.append(report)
        nodes = json.loads(report.read_text())["completed"]
        for module, expected in _EIGHT_AFFINITY_CASES:
            assert sum(node.startswith(module + "::") for node in nodes) == (
                16 if index == expected else 0
            )
    assert sorted((tmp_path / "fixture-count.txt").read_text().splitlines()) == sorted(
        modules
    )
    assert verify_reports(root, count=8, head=HEAD, expected_items=items) == len(items)
    with pytest.raises(ValueError, match="missing or extra shard receipts"):
        verify_reports(root, count=4, head=HEAD, expected_items=items)
    # A missing eighth receipt must not be accepted as a successful run.
    last = paths[-1]
    moved = last.with_name("withheld.json")
    last.rename(moved)
    with pytest.raises(ValueError, match="missing or extra shard receipts"):
        verify_reports(root, count=8, head=HEAD, expected_items=items)
    moved.rename(last)
    # No acceptance of a previous placement even when the union is complete.
    for index, path in enumerate(paths):
        record = json.loads(path.read_text())
        record["completed"] = sorted(
            node
            for node in items
            if int.from_bytes(sha256(node.encode()).digest()[:8], "big") % 8 == index
        )
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="wrong shard"):
        verify_reports(root, count=8, head=HEAD, expected_items=items)


def test_explicit_deselection_cannot_issue_shard_receipt(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text(
        "def test_keep(): pass\ndef test_omitted(): assert False\n"
    )
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report, "--deselect=test_sample.py::test_omitted")
    assert run.returncode != 0
    assert "cannot use selection filters" in run.stderr
    assert not report.exists()


@pytest.mark.parametrize(
    "addopts",
    ["--deselect=tests/test_sample.py::test_omitted", "-k test_keep", "-m usefixtures"],
)
def test_inherited_selection_cannot_validate_incomplete_shard_receipt(
    tmp_path: Path,
    addopts: str,
) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_sample.py").write_text(
        "import pytest\n"
        "@pytest.fixture\ndef control(): pass\n"
        "@pytest.mark.usefixtures('control')\n"
        "def test_keep(): pass\ndef test_omitted(): assert False\n"
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    _reports(reports, ["tests/test_sample.py::test_keep"], count=1)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS=addopts,
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.ci_test_shard",
            "--directory",
            str(reports),
            "--count",
            "1",
            "--head",
            HEAD,
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert run.returncode != 0, run.stdout + run.stderr
    assert "cannot use selection filters" in run.stderr

    # Without a filter, the ordinary independent collection still rejects
    # the incomplete receipt.
    env["PYTEST_ADDOPTS"] = ""
    unfiltered = subprocess.run(
        run.args,
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert unfiltered.returncode != 0
    assert "independent full collection" in unfiltered.stderr


@pytest.mark.parametrize(
    "addopts",
    [
        "--ignore=tests/test_bad.py",
        "--ignore-glob=tests/test_bad*",
        "--lf",
    ],
)
@pytest.mark.parametrize("origin", ["env", "ini"])
@pytest.mark.parametrize("stage", ["shard", "aggregate"])
def test_file_or_cache_filter_cannot_certify_partial_suite(
    tmp_path: Path, addopts: str, origin: str, stage: str
) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_keep.py").write_text("def test_keep(): pass\n")
    (tests / "test_bad.py").write_text("def test_bad(): assert False\n")
    cache = tmp_path / ".pytest_cache" / "v" / "cache"
    cache.mkdir(parents=True)
    (cache / "lastfailed").write_text(
        json.dumps({"tests/test_keep.py::test_keep": True})
    )
    if origin == "ini":
        (tmp_path / "pytest.ini").write_text(f"[pytest]\naddopts = {addopts}\n")
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS=addopts if origin == "env" else "",
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    report = reports / "shard-0" / "core-shard.json"
    report.parent.mkdir()
    if stage == "shard":
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "tools.ci_test_shard",
                "--ci-shard-index",
                "0",
                "--ci-shard-count",
                "1",
                "--ci-shard-head",
                HEAD,
                "--ci-shard-report",
                str(report),
                "tests",
            ],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        assert run.returncode != 0, run.stdout + run.stderr
        assert "cannot use selection filters" in run.stderr
        assert not report.exists()
    else:
        report.parent.rmdir()
        _reports(reports, ["tests/test_keep.py::test_keep"], count=1)
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.ci_test_shard",
                "--directory",
                str(reports),
                "--count",
                "1",
                "--head",
                HEAD,
            ],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        assert run.returncode != 0, run.stdout + run.stderr
        assert "cannot use selection filters" in run.stderr


@pytest.mark.parametrize("mode", ["--sw", "--sw-skip", "--sw-reset"])
def test_stepwise_modes_cannot_issue_shard_receipt(tmp_path: Path, mode: str) -> None:
    (tmp_path / "test_sample.py").write_text("def test_ok(): pass\n")
    report = tmp_path / "core-shard.json"
    run = _run_shard(tmp_path, 0, 1, report, mode)
    assert run.returncode != 0, run.stdout + run.stderr
    assert "cannot use selection filters" in run.stderr
    assert not report.exists()


@pytest.mark.parametrize(
    "addopts",
    [
        "-o python_files=test_keep.py",
        "-o python_classes=TestKeep",
        "-o python_functions=test_keep",
        "-o norecursedirs=omitted",
        "-o collect_imported_tests=false",
        "-c custom.ini",
        "--noconftest",
        "--confcutdir=tests",
    ],
)
@pytest.mark.parametrize("stage", ["shard", "aggregate"])
def test_collection_ini_override_cannot_certify_partial_suite(
    tmp_path: Path, addopts: str, stage: str
) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_keep.py").write_text(
        "class TestKeep:\n    def test_keep(self): pass\n"
    )
    omitted = tests / "omitted"
    omitted.mkdir()
    (omitted / "test_bad.py").write_text(
        "class TestBad:\n    def test_bad(self): assert False\n"
    )
    if addopts == "-o collect_imported_tests=false":
        (omitted / "helper.py").write_text("def test_bad(): assert False\n")
        (omitted / "test_bad.py").write_text("from helper import test_bad\n")
    elif addopts == "-c custom.ini":
        (tmp_path / "custom.ini").write_text("[pytest]\npython_files=test_keep.py\n")
    elif addopts in {"--noconftest", "--confcutdir=tests"}:
        (omitted / "test_bad.py").write_text("def check_test_bad(): assert False\n")
        (tmp_path / "conftest.py").write_text(
            "import pytest\n"
            "def pytest_pycollect_makeitem(collector, name, obj):\n"
            "    if name == 'check_test_bad':\n"
            "        return pytest.Function.from_parent(collector, name=name)\n"
        )
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    report = reports / "shard-0" / "core-shard.json"
    if stage == "shard":
        report.parent.mkdir()
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "tools.ci_test_shard",
            "--ci-shard-index",
            "0",
            "--ci-shard-count",
            "1",
            "--ci-shard-head",
            HEAD,
            "--ci-shard-report",
            str(report),
            "tests",
        ]
        expected = "test_bad"
    else:
        _reports(reports, ["tests/test_keep.py::TestKeep::test_keep"], count=1)
        command = [
            sys.executable,
            "-m",
            "tools.ci_test_shard",
            "--directory",
            str(reports),
            "--count",
            "1",
            "--head",
            HEAD,
        ]
        expected = "independent full collection"

    # Independently prove the fixture really includes the bad test.
    unfiltered = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert unfiltered.returncode != 0
    assert expected in unfiltered.stdout + unfiltered.stderr
    if stage == "shard":
        assert not report.exists()

    env["PYTEST_ADDOPTS"] = addopts
    run = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert run.returncode != 0, run.stdout + run.stderr
    assert "cannot use selection filters" in run.stderr
    if stage == "shard":
        assert not report.exists()
