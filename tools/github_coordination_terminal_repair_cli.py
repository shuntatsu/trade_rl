"""Noninteractive exact terminal projection repair with provisioned owner auth.

No new approval comment, credential discovery, Registry mutation, retry, or
Issue closure. The reviewed transaction owns all identity, material and
journal gates. Use inspect/readback rather than repeating an uncertain apply.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from tools import github_coordination_terminal_transaction as terminal
from tools.github_coordination_lease_history import _reject_duplicate_keys
from tools.github_coordination_production_workflow_history import (
    production_conditional_reads,
)
from tools.github_coordination_terminal_repair_refresh import (
    observe_terminal_repair_refresh,
)


def _implementation(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("implementation pins exceed bound")
    value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    if type(value) is not dict:
        raise ValueError("implementation pins require an object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--observe", action="store_true")
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--record-readback", action="store_true")
    mode.add_argument("--record-terminal-ack", action="store_true")
    mode.add_argument("--record-terminal-outcome", action="store_true")
    parser.add_argument("--before-oid", required=True)
    parser.add_argument("--candidate-oid", required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--journal-sha256", required=True)
    parser.add_argument("--main-sha", required=True)
    parser.add_argument("--source-repository", type=Path, required=True)
    parser.add_argument("--journal-directory", type=Path, required=True)
    parser.add_argument("--implementation-json", type=Path)
    parser.add_argument("--repair-sha256")
    parser.add_argument("--repair-stage", choices=terminal._REPAIR_STAGES[1:3])
    args = parser.parse_args(argv)
    if args.apply != (args.implementation_json is not None):
        parser.error("--implementation-json is required only for --apply")
    if args.record_readback:
        if not args.repair_sha256 or not args.repair_stage:
            parser.error("readback requires exact repair SHA256 and stage")
    elif args.repair_sha256 is not None or args.repair_stage is not None:
        parser.error("repair pins are only for readback")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("provision an authenticated owner GH_TOKEN or GITHUB_TOKEN")
    pins = dict(
        expected_before_oid=args.before_oid,
        expected_candidate_oid=args.candidate_oid,
        expected_evidence_sha256=args.evidence_sha256,
        expected_main_sha=args.main_sha,
        source_repository=args.source_repository,
        journal_directory=args.journal_directory,
    )
    try:
        pins["source_repository"] = args.source_repository.resolve(strict=True)
        with production_conditional_reads(token):
            if args.apply or args.observe:
                implementation = (
                    _implementation(args.implementation_json) if args.apply else None
                )
                observed = observe_terminal_repair_refresh(
                    token,
                    **pins,
                    expected_journal_sha256=args.journal_sha256,
                    refresh_integration_evidence=True,
                )
                result = (
                    terminal.execute_refreshed_terminal_projection_repair(
                        token,
                        observation=observed,
                        implementation=implementation,
                        source_repository=pins["source_repository"],
                        journal_directory=args.journal_directory,
                        apply=True,
                    )
                    if implementation is not None
                    else observed
                )
            else:
                # Validate the local pins before selecting the readback mode.
                # The transaction repeats these checks under its exclusive lock.
                before = terminal._sha(args.before_oid, "repair CLI before")
                directory = terminal._open_journal_directory(
                    args.journal_directory, exclusive=False
                )
                try:
                    original = terminal._read_terminal_journal(
                        directory, f"terminal-{before}.jsonl"
                    )
                    intent = original[0][0]["intent"]
                    if (
                        original[1] != args.journal_sha256
                        or intent["candidate_oid"] != args.candidate_oid
                        or intent["evidence_sha256"] != args.evidence_sha256
                    ):
                        raise ValueError("repair CLI original journal pins differ")
                    if args.record_readback:
                        repair = terminal._read_terminal_repair(
                            directory, original, require_verified=False
                        )
                        manifest = repair[0][0]["intent"]["manifest"]
                        if (
                            manifest["schema"] != terminal._AUTONOMOUS_REPAIR_SCHEMA
                            or manifest["main_sha"] != args.main_sha
                            or repair[1] != args.repair_sha256
                            or repair[0][-1]["stage"] != args.repair_stage
                        ):
                            raise ValueError("repair CLI interrupted v4 pins differ")
                finally:
                    os.close(directory)
                if args.record_readback:
                    assert isinstance(args.repair_sha256, str)
                    assert isinstance(args.repair_stage, str)
                    result = terminal.record_refreshed_terminal_repair_readback(
                        token,
                        manifest=manifest,
                        expected_repair_sha256=args.repair_sha256,
                        expected_repair_stage=args.repair_stage,
                        source_repository=pins["source_repository"],
                        journal_directory=args.journal_directory,
                        record=True,
                    )
                elif args.record_terminal_ack or args.record_terminal_outcome:
                    record = (
                        terminal.record_acknowledged_terminal_readback
                        if args.record_terminal_ack
                        else terminal.record_observed_terminal_outcome
                    )
                    result = record(
                        token,
                        **pins,
                        expected_journal_sha256=args.journal_sha256,
                        record=True,
                    )
                else:
                    result = terminal.inspect_cooperative_terminal_task(token, **pins)
        print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        # Never print arbitrary HTTP bodies or credentials. A failed apply
        # may have reached the server; no retry or success is inferred.
        print(
            json.dumps(
                {
                    "result": "TERMINAL_REPAIR_HOLD",
                    "error_type": type(exc).__name__,
                    "retry_authorized": False,
                    "inspect_required": (
                        args.apply
                        or args.record_readback
                        or args.record_terminal_ack
                        or args.record_terminal_outcome
                    ),
                }
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
