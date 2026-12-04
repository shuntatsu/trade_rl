#!/usr/bin/env python3
"""Fixed synthetic-only acceptance of the installed M2 Study workflow.

No caller-supplied Python object, code, config, market input, callback or
credentials. The sole argument is a fresh administrator-selected workspace
for publication, or that same workspace for read-only inspection.
This is a bounded operator acceptance tool, not a production service.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def fixture():
    import numpy as np

    from trade_rl.data.build import MarketDatasetBuilder
    from trade_rl.data.contracts import (
        FeatureKind,
        FeatureSpec,
        InstrumentContract,
        MarketBuildConfig,
    )
    from trade_rl.data.source import InMemoryMarketDataSource, RawMarketSeries
    from trade_rl.evaluation.runs.config import CandidateRunConfig

    periods = 160
    origin = np.datetime64("2000-01-01T00:00:00", "ns")
    timestamps = origin + np.arange(periods) * np.timedelta64(1, "h")
    t = np.arange(periods, dtype=np.float64)
    raw = {}
    symbols = ("BTCUSDT", "ETHUSDT")
    for offset, symbol in enumerate(symbols):
        close = 100.0 + offset * 15 + t * 0.02 + np.sin(t / 4 + offset) * 2
        opens = np.concatenate([close[:1], close[:-1]])
        raw[symbol] = RawMarketSeries(
            timestamps=timestamps,
            open=opens,
            high=np.maximum(opens, close) + 0.5,
            low=np.minimum(opens, close) - 0.5,
            close=close,
            volume=np.full(periods, 1_000_000.0),
            funding_rate=np.zeros(periods),
            tradable=np.ones(periods, dtype=np.bool_),
        )
    contracts = tuple(
        InstrumentContract(symbol=symbol, listed_at=datetime(2000, 1, 1, tzinfo=UTC))
        for symbol in symbols
    )
    dataset = MarketDatasetBuilder(
        MarketBuildConfig(
            base_timeframe="1h",
            features=(FeatureSpec(name="signal", kind=FeatureKind.LOG_RETURN),),
        )
    ).build(InMemoryMarketDataSource(raw), contracts)
    config = CandidateRunConfig(
        signal_name="signal",
        feature_names=("signal",),
        fit_symbol_names=symbols,
        fit_cutoff=timestamps[112],
        evaluation_start=timestamps[112],
        evaluation_stop_exclusive=timestamps[144],
        rule_entry_threshold=0.10,
        rule_exit_threshold=0.02,
        forecast_entry_threshold=0.01,
        forecast_exit_threshold=0.002,
        ppo_total_timesteps=64,
        ppo_seed=2,
        ppo_training_layout="interleaved",
        ppo_rollout_steps_per_env=32,
        gross_budget=0.5,
        initial_capital=1000.0,
    )
    return dataset, config


def inventory(workspace: Path, *, phase: str = "private"):
    """Inspect a single trusted publisher's fresh private synthetic tree."""
    require(phase in ("private", "ready", "released"), "invalid inventory phase")
    root_stat = workspace.lstat()
    require(stat.S_ISDIR(root_stat.st_mode), "workspace is not a plain directory")
    group = workspace.parent.stat().st_gid
    entries = {}
    pending = [workspace]
    total_bytes = 0
    while pending:
        path = pending.pop()
        require(len(entries) < 256, "synthetic inventory entry limit")
        st = path.lstat()
        is_dir = stat.S_ISDIR(st.st_mode)
        require(is_dir or stat.S_ISREG(st.st_mode), "nonregular entry")
        require(
            st.st_uid == root_stat.st_uid and st.st_gid == group, "foreign owner/group"
        )
        require(st.st_dev == root_stat.st_dev, "mount boundary")
        require(
            not (
                {"system.posix_acl_access", "system.posix_acl_default"}
                & set(os.listxattr(path, follow_symlinks=False))
            ),
            "unexpected ACL",
        )
        mode = stat.S_IMODE(st.st_mode)
        require((mode & 0o027) == 0, "unexpected group/world access")
        require(not mode & (0o5000 if is_dir else 0o7000), "unsafe special mode")
        if not is_dir:
            require(st.st_nlink == 1, "shared file inode")
        if path == workspace:
            require(
                (mode & 0o777) == (0o750 if phase == "released" else 0o700),
                "root mode mismatch",
            )
        elif phase in ("ready", "released"):
            require(
                (mode & 0o777) == (0o750 if is_dir else 0o640),
                "released child mode mismatch",
            )
        else:
            require(
                (mode & 0o777) in ((0o700, 0o750) if is_dir else (0o600, 0o640)),
                "unexpected initial mode",
            )
        digest = None
        if is_dir:
            with os.scandir(path) as iterator:
                for child in iterator:
                    require(
                        len(pending) + len(entries) < 256,
                        "synthetic inventory entry limit",
                    )
                    pending.append(path / child.name)
        else:
            total_bytes += st.st_size
            require(total_bytes <= 128 * 1024 * 1024, "synthetic inventory byte limit")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as handle:
                opened = os.fstat(handle.fileno())
                require(
                    (opened.st_dev, opened.st_ino, opened.st_size)
                    == (st.st_dev, st.st_ino, st.st_size),
                    "file changed before hash",
                )
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
                after = os.fstat(handle.fileno())
                require(
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                    == (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns),
                    "file changed during hash",
                )
        entries[str(path.relative_to(workspace))] = (
            st.st_dev,
            st.st_ino,
            st.st_uid,
            st.st_gid,
            is_dir,
            digest,
        )
    return entries


def release_fresh(workspace: Path):
    """Grant group read/traverse only after the fixed synthetic Study is frozen.
    Trust model: one trusted publisher owns this newly created private tree.
    Never adopt a historical tree or change payload bytes.
    """
    before = inventory(workspace)
    require(workspace.stat().st_uid == os.geteuid(), "not publisher-owned")

    def grant(name, entry):
        path = workspace / name
        is_dir = entry[4]
        fd = os.open(
            path, os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if is_dir else 0)
        )
        try:
            opened = os.fstat(fd)
            require(
                (opened.st_dev, opened.st_ino, opened.st_uid, opened.st_gid)
                == entry[:4],
                "entry changed before mode grant",
            )
            mode = (
                (0o750 | (stat.S_IMODE(opened.st_mode) & stat.S_ISGID))
                if is_dir
                else 0o640
            )
            os.fchmod(fd, mode)
            require(
                stat.S_IMODE(os.fstat(fd).st_mode) == mode, "mode readback mismatch"
            )
        finally:
            os.close(fd)

    for name, entry in sorted(before.items()):
        if name != ".":
            grant(name, entry)
    require(
        inventory(workspace, phase="ready") == before,
        "private pre-release inventory changed",
    )
    grant(".", before["."])
    after = inventory(workspace, phase="released")
    require(before == after, "payload or identity changed on release")
    return {
        "directories": sum(e[4] for e in after.values()),
        "files": sum(not e[4] for e in after.values()),
        "bytes_unchanged": True,
        "root_released_last": True,
    }


def publish(workspace: Path):
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.experiments import (
        ControlledFactor,
        ControlledVerificationStatus,
        ExperimentDecisionKind,
        StudyOutcome,
        compare_experiment,
        create_study,
        decide_experiment,
        define_experiment,
        freeze_study,
        run_baseline,
        run_experiment,
        verify_experiment,
    )

    require(
        not workspace.exists() and not workspace.is_symlink(), "workspace must be new"
    )
    workspace.mkdir(mode=0o700)
    dataset, config = fixture()
    dsroot, study = workspace / "dataset", workspace / "study"
    artifact = publish_market_dataset_artifact(dsroot, dataset)
    snapshot = create_study(
        study,
        dataset_root=dsroot,
        research_question="Synthetic permission and workflow acceptance only",
        baseline_config=config,
        ppo_seeds=(2, 5),
        allowed_factors=(ControlledFactor.PPO_TRAINING_BUDGET,),
        max_experiments=1,
        n_bootstrap=16,
        bootstrap_seed=17,
    )
    require(
        snapshot.plan.dataset_artifact_digest == artifact.artifact_digest,
        "created plan dataset binding",
    )
    print("STAGE create", flush=True)
    snapshot = run_baseline(study, dataset_root=dsroot)
    require(snapshot.baseline is not None, "baseline absent")
    print("STAGE baseline", flush=True)
    definition = define_experiment(
        study,
        dataset_root=dsroot,
        hypothesis="Synthetic controlled budget change; no economic claim",
        factor=ControlledFactor.PPO_TRAINING_BUDGET,
        candidate_config=replace(config, ppo_total_timesteps=128),
        baseline_evidence_digest=snapshot.baseline.fingerprint,
    )
    require(definition.sequence == 1, "unexpected sequence")
    run_experiment(study, 1, dataset_root=dsroot)
    print("STAGE candidate", flush=True)
    verification = verify_experiment(study, 1)
    require(
        verification.status is ControlledVerificationStatus.CONTROLLED,
        "delta not controlled",
    )
    comparison = compare_experiment(study, 1)
    decision = decide_experiment(
        study,
        1,
        decision=ExperimentDecisionKind.KEEP_BASELINE,
        rationale="Fixed synthetic acceptance decision; not selected from returns",
        decided_by="synthetic-acceptance",
        decided_at=datetime(2000, 2, 1, tzinfo=UTC),
    )
    require(decision.comparison_digest == comparison.digest, "comparison binding")
    frozen = freeze_study(
        study,
        outcome=StudyOutcome.NO_WINNER,
        rationale="No economic claim in a synthetic acceptance",
        frozen_by="synthetic-acceptance",
        frozen_at=datetime(2000, 2, 2, tzinfo=UTC),
    )
    print("STAGE frozen", flush=True)
    result = inspect(workspace)
    require(result["freeze_digest"] == frozen.digest, "freeze return binding")
    result["readonly_release"] = release_fresh(workspace)
    released = inventory(workspace, phase="released")
    require(
        inspect(workspace)
        == {k: v for k, v in result.items() if k != "readonly_release"},
        "post-release verification differs",
    )
    require(
        inventory(workspace, phase="released") == released,
        "post-release inventory changed",
    )
    return result


def inspect(workspace: Path):
    from trade_rl.data import load_published_market_dataset_artifact
    from trade_rl.evaluation.experiments import StudyOutcome, inspect_study
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance

    artifact, dataset = load_published_market_dataset_artifact(workspace / "dataset")
    snapshot = inspect_study(workspace / "study")
    require(snapshot.baseline is not None, "baseline missing")
    require(snapshot.experiment_sequences == (1,), "sequence mismatch")
    require(snapshot.freeze is not None, "freeze missing")
    require(
        snapshot.freeze.outcome is StudyOutcome.NO_WINNER, "unexpected freeze outcome"
    )
    require(
        snapshot.plan.dataset_artifact_digest == artifact.artifact_digest,
        "dataset binding",
    )
    require(snapshot.plan.dataset_id == dataset.dataset_id, "dataset identity")
    provenance = build_candidate_run_provenance()
    require(
        provenance["implementation_digest"] == snapshot.plan.implementation_digest,
        "source drift",
    )
    require(
        provenance["runtime_environment_digest"]
        == snapshot.plan.runtime_environment_digest,
        "runtime drift",
    )
    return {
        "status": "PASS_SYNTHETIC_FULL_STUDY",
        "dataset_digest": artifact.artifact_digest,
        "study_digest": snapshot.plan.digest,
        "baseline_digest": snapshot.baseline.fingerprint,
        "freeze_digest": snapshot.freeze.digest,
        "implementation_digest": provenance["implementation_digest"],
        "runtime_environment_digest": provenance["runtime_environment_digest"],
        "uid": os.geteuid(),
        "gid": os.getegid(),
        "groups": os.getgroups(),
        "synthetic_only": True,
        "economic_authority": False,
        "deployment_certified": False,
    }


def _role_identity(role: str):
    import grp
    import pwd

    require(sys.platform == "linux", "Linux target required")
    require(role in ("publisher", "worker"), "unknown role")
    publisher = pwd.getpwnam("trade-rl-m2-publisher")
    worker = pwd.getpwnam("trade-rl-m2-worker")
    reader = grp.getgrnam("trade-rl-m2-read")
    require(
        publisher.pw_uid > 0
        and worker.pw_uid > 0
        and publisher.pw_uid != worker.pw_uid,
        "distinct nonroot UIDs required",
    )
    require(
        len({publisher.pw_gid, worker.pw_gid, reader.gr_gid}) == 3
        and min(publisher.pw_gid, worker.pw_gid, reader.gr_gid) > 0,
        "distinct nonroot GIDs required",
    )
    require(
        set(reader.gr_mem) == {publisher.pw_name, worker.pw_name}, "reader group roster"
    )
    account = publisher if role == "publisher" else worker
    status = dict(
        line.split(":", 1)
        for line in Path("/proc/self/status").read_text().splitlines()
        if ":" in line
    )
    require(
        [int(x) for x in status["Uid"].split()] == [account.pw_uid] * 4,
        "wrong target UID",
    )
    require(
        [int(x) for x in status["Gid"].split()] == [account.pw_gid] * 4,
        "wrong target GID",
    )
    require(
        set(os.getgroups()) == {account.pw_gid, reader.gr_gid}, "wrong target groups"
    )
    capabilities = {
        n: status[n].strip() for n in ("CapAmb", "CapBnd", "CapEff", "CapInh", "CapPrm")
    }
    require(
        all(int(value, 16) == 0 for value in capabilities.values()),
        "unexpected capability",
    )
    require(status["NoNewPrivs"].strip() == "1", "NoNewPrivs required")
    require(sys.flags.isolated and sys.dont_write_bytecode, "isolated Python required")
    return {
        "uid": account.pw_uid,
        "gid": account.pw_gid,
        "publisher_uid": publisher.pw_uid,
        "reader_gid": reader.gr_gid,
        "capabilities": capabilities,
        "no_new_privs": 1,
        "namespaces": {n: os.readlink("/proc/self/ns/" + n) for n in ("user", "mnt")},
    }


def target_identity(role: str, workspace: Path):
    identity = _role_identity(role)
    require(
        workspace.parent.resolve(strict=True) == workspace.parent,
        "linked target parent",
    )
    parent = workspace.parent.lstat()
    require(
        stat.S_ISDIR(parent.st_mode)
        and (parent.st_uid, parent.st_gid, stat.S_IMODE(parent.st_mode))
        == (identity["publisher_uid"], identity["reader_gid"], 0o2750),
        "target parent policy",
    )
    require(
        not (
            {"system.posix_acl_access", "system.posix_acl_default"}
            & set(os.listxattr(workspace.parent, follow_symlinks=False))
        ),
        "target parent ACL",
    )
    prefix = Path(sys.prefix)
    code = Path(__file__)
    require(
        prefix.parent == workspace.parent.parent
        and re.fullmatch(r"runtime-[0-9a-f]{8,64}", prefix.name) is not None
        and prefix.resolve(strict=True) == prefix,
        "fixed protected runtime required",
    )
    require(
        code == workspace.parent.parent / "code/full_study_acceptance.py"
        and code.resolve(strict=True) == code,
        "fixed protected launcher required",
    )
    # Root-owned protected executable, complete dependency closure, and clean
    # environment must have been authenticated by the administrator BEFORE
    # Python starts. These runtime checks are only supplementary.
    executable = Path(sys.executable)
    site = prefix / "lib/python3.12/site-packages"
    require(
        executable.parent == prefix / "bin",
        "runtime executable must be in protected bin",
    )
    require(
        site.resolve(strict=True) == site and site.is_dir(),
        "protected site-packages required",
    )
    require(executable.lstat().st_uid == 0, "runtime executable owner")
    for path in (
        Path(__file__).resolve(),
        executable.parent,
        site,
        Path(sys.executable).resolve(),
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        workspace.parent.parent,
    ):
        for item in (path, *path.parents):
            st = item.lstat()
            require(
                st.st_uid == 0 and not st.st_mode & 0o022, "runtime path not protected"
            )
            require(
                not (
                    {"system.posix_acl_access", "system.posix_acl_default"}
                    & set(os.listxattr(item, follow_symlinks=False))
                ),
                "runtime path ACL",
            )
    return identity


def worker_verify(workspace: Path, identity):
    owner = workspace.lstat()
    require(
        stat.S_ISDIR(owner.st_mode)
        and owner.st_uid == identity["publisher_uid"]
        and owner.st_gid == identity["reader_gid"],
        "publisher ownership",
    )
    entries = inventory(workspace, phase="released")
    require(
        not os.access(workspace.parent, os.W_OK, effective_ids=True),
        "worker has parent write access",
    )
    for name in entries:
        require(
            not os.access(workspace / name, os.W_OK, effective_ids=True),
            "worker has write access",
        )
    denied = {}
    for name in ("study/plan.json", "study/.mutation.lock", "dataset/arrays.npz"):
        try:
            fd = os.open(workspace / name, os.O_WRONLY | os.O_NOFOLLOW)
        except OSError as e:
            require(
                e.errno in (errno.EACCES, errno.EPERM, errno.EROFS), "unexpected errno"
            )
            denied[name] = e.errno
        else:
            os.close(fd)
            raise RuntimeError("worker could open protected file for write")
    return denied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("publisher", "worker"))
    parser.add_argument("workspace")
    parser.add_argument("--target-host", action="store_true", required=True)
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 12), "CPython 3.12 required")
    workspace = Path(args.workspace)
    require(
        str(workspace) == args.workspace
        and workspace.is_absolute()
        and ".." not in workspace.parts
        and workspace.parent == Path("/var/lib/trade-rl-m2/probes")
        and re.fullmatch(r"m2-full-synthetic-[A-Za-z0-9_-]{1,80}", workspace.name)
        is not None,
        "invalid target workspace",
    )
    require(os.geteuid() != 0, "never execute as root")
    identity = target_identity(args.role, workspace)
    os.umask(0o027)
    if args.role == "publisher":
        result = publish(workspace)
    else:
        denials = worker_verify(workspace, identity)
        result = inspect(workspace)
        result["write_open_denials"] = denials
    result.update(
        role=args.role,
        execution_scope="actual_target_host_synthetic",
        identity=identity,
    )
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
