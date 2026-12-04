from __future__ import annotations

import importlib.util
import os
import stat
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only acceptance")

PATH = (
    Path(__file__).resolve().parents[2]
    / "deploy/m2-publication/full_study_acceptance.py"
)
SPEC = importlib.util.spec_from_file_location("m2_full_study_acceptance", PATH)
assert SPEC is not None and SPEC.loader is not None
acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acceptance)


def private_tree(tmp_path):
    root = tmp_path / "m2-full-synthetic-test"
    root.mkdir(mode=0o700)
    child = root / "sub"
    child.mkdir(mode=0o700)
    data = child / "data"
    data.write_bytes(b"fixed synthetic payload")
    data.chmod(0o600)
    return root, data


@pytest.mark.parametrize(
    "kind",
    ["symlink", "hardlink", "group-write", "executable", "already-released", "fifo"],
)
def test_release_rejects_unsafe_inventory_before_root_release(tmp_path, kind):
    root, data = private_tree(tmp_path)
    if kind == "symlink":
        (root / "linked").symlink_to(data)
    elif kind == "hardlink":
        os.link(data, root / "linked")
    elif kind == "group-write":
        data.chmod(0o660)
    elif kind == "executable":
        data.chmod(0o700)
    elif kind == "already-released":
        root.chmod(0o750)
    else:
        os.mkfifo(root / "fifo", 0o600)
    before = stat.S_IMODE(root.stat().st_mode)
    with pytest.raises(RuntimeError):
        acceptance.release_fresh(root)
    assert stat.S_IMODE(root.stat().st_mode) == before
    assert data.read_bytes() == b"fixed synthetic payload"


def test_release_keeps_bytes_and_inode_and_releases_root_last(tmp_path, monkeypatch):
    root, data = private_tree(tmp_path)
    before = acceptance.inventory(root)
    real_chmod = os.fchmod
    order = []

    def record(fd, mode):
        order.append(os.fstat(fd).st_ino)
        if os.fstat(fd).st_ino != root.stat().st_ino:
            assert stat.S_IMODE(root.stat().st_mode) & 0o777 == 0o700
        real_chmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", record)
    result = acceptance.release_fresh(root)
    assert result == {
        "directories": 2,
        "files": 1,
        "bytes_unchanged": True,
        "root_released_last": True,
    }
    assert order[-1] == root.stat().st_ino
    assert acceptance.inventory(root, phase="released") == before
    assert data.read_bytes() == b"fixed synthetic payload"


def test_pre_release_drift_never_opens_root(tmp_path, monkeypatch):
    root, data = private_tree(tmp_path)
    original = acceptance.inventory

    def drift(path, *, phase="private"):
        if phase == "ready":
            data.write_bytes(b"synthetic changed bytes")
        return original(path, phase=phase)

    monkeypatch.setattr(acceptance, "inventory", drift)
    with pytest.raises(RuntimeError, match="private pre-release inventory changed"):
        acceptance.release_fresh(root)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/m2-full-synthetic-example",
        "/var/lib/trade-rl-m2/probes/m2-full-synthetic-",
        "/var/lib/trade-rl-m2/probes/m2-full-synthetic-a b",
        "/var/lib/trade-rl-m2/probes/m2-full-synthetic-a/../m2-full-synthetic-b",
    ],
)
def test_cli_rejects_noncanonical_workspace_before_identity_or_data_io(
    path, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("identity or data IO was reached")

    monkeypatch.setattr(acceptance, "target_identity", forbidden)
    monkeypatch.setattr(acceptance, "publish", forbidden)
    monkeypatch.setattr(sys, "argv", ["acceptance", "publisher", path, "--target-host"])
    monkeypatch.setattr(os, "geteuid", lambda: 960)
    with pytest.raises(RuntimeError, match="workspace"):
        acceptance.main()


def test_worker_validates_boundary_before_artifact_read(monkeypatch):
    path = Path("/var/lib/trade-rl-m2/probes/m2-full-synthetic-test")
    monkeypatch.setattr(acceptance, "target_identity", lambda *a: {"uid": 959})

    def reject(*args, **kwargs):
        raise RuntimeError("untrusted worker tree")

    def forbidden(*args, **kwargs):
        pytest.fail("artifact read before boundary check")

    monkeypatch.setattr(acceptance, "worker_verify", reject)
    monkeypatch.setattr(acceptance, "inspect", forbidden)
    monkeypatch.setattr(os, "geteuid", lambda: 959)
    monkeypatch.setattr(
        sys, "argv", ["acceptance", "worker", str(path), "--target-host"]
    )
    with pytest.raises(RuntimeError, match="untrusted worker tree"):
        acceptance.main()


def test_inventory_limits_before_release(tmp_path):
    root, _ = private_tree(tmp_path)
    for i in range(256):
        (root / f"extra-{i}").touch(mode=0o600)
    with pytest.raises(RuntimeError, match="entry limit"):
        acceptance.release_fresh(root)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


def test_main_never_dispatches_as_root(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "acceptance",
            "publisher",
            "/var/lib/trade-rl-m2/probes/m2-full-synthetic-test",
            "--target-host",
        ],
    )
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        acceptance,
        "target_identity",
        lambda *a: pytest.fail("identity check under root"),
    )
    monkeypatch.setattr(
        acceptance, "publish", lambda *a: pytest.fail("root publication")
    )
    with pytest.raises(RuntimeError, match="never execute as root"):
        acceptance.main()


def test_worker_rejects_symlink_root_before_inventory(tmp_path, monkeypatch):
    root, _ = private_tree(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    monkeypatch.setattr(
        acceptance,
        "inventory",
        lambda *a, **kw: pytest.fail("inventory of linked root"),
    )
    with pytest.raises(RuntimeError, match="publisher ownership"):
        acceptance.worker_verify(
            alias,
            {"publisher_uid": root.stat().st_uid, "reader_gid": root.stat().st_gid},
        )
