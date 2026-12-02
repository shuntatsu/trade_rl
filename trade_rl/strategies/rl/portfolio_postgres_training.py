"""Explicit PostgreSQL-backed joint PPO training evidence.

Only high-frequency event/sample/join bytes live in PostgreSQL. Checkpoints,
control metadata and versioned completion remain local immutable artifacts.
The caller must retain the returned receipt independently of the attempt.
This is not an inference bundle, economic authorization, or a live trader.
"""

from __future__ import annotations

import hashlib
import math
import os
import stat
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from trade_rl._validation import require_sha256
from trade_rl.artifacts.atomic_write import _fsync_directory, atomic_write_bytes
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.verified_file import (
    _open_directory_descriptor_nofollow,
    open_regular_binary,
    read_regular_file_snapshot,
    read_verified_bytes,
)
from trade_rl.strategies.rl import _portfolio_postgres_store as store
from trade_rl.strategies.rl.portfolio_env import SharedPortfolioGymEnv
from trade_rl.strategies.rl.portfolio_inference_bundle import (
    _validate_completion,
    _validate_training_manifest,
    _validated_training_context,
)
from trade_rl.strategies.rl.portfolio_training import (
    SharedPortfolioPPOConfig,
    SharedPortfolioPPOTrainingResult,
    _fit_shared_portfolio_ppo,
)
from trade_rl.strategies.rl.portfolio_transform import PortfolioObservationTransform

_MANIFEST = "shared_portfolio_ppo_postgres_attempt_v1"
_COMPLETION = "shared_portfolio_ppo_postgres_completion_v1"
_FAILURE = "shared_portfolio_ppo_postgres_failure_v1"
_REFERENCE = "portfolio_postgres_record_ref_v1"
_MAX_STEPS = 2048
_MAX_ROLLOUTS = 128
_MAX_META = 16 * 1024 * 1024
_MAX_ZIP = 64 * 1024 * 1024
_MAX_CONTROL_BYTES = 512 * 1024 * 1024


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: Any, field: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{field} must be a digest string")
    return require_sha256(value, field=field)


def _object(value: object, keys: set[str] | None = None) -> dict[str, Any]:
    if type(value) is not dict or (keys is not None and set(value) != keys):
        raise ValueError("invalid PPO evidence object fields")
    return value


def _decode(raw: bytes) -> dict[str, Any]:
    if not 0 < len(raw) <= _MAX_META:
        raise ValueError("PPO evidence metadata budget")
    try:
        value = _object(strict_json_loads(raw.decode("utf-8")))
        if canonical_json_bytes(value) != raw:
            raise ValueError("noncanonical PPO evidence")
        return value
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid PPO evidence encoding") from error


def _integer(value: object, low: int, high: int, field: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} integer or range differs")
    return value


def _index(value: object, expected: int, field: str) -> None:
    _integer(value, expected, expected, field)


def _budget(total: int, steps: int) -> int:
    _integer(total, 1, _MAX_STEPS, "total timesteps")
    _integer(steps, 2, total, "rollout steps")
    if total % steps:
        raise ValueError("PPO rollout budget does not divide")
    return _integer(total // steps, 1, _MAX_ROLLOUTS, "rollout count")


def _control_names(manifest: dict[str, Any]) -> set[str]:
    _validate_training_manifest(manifest)
    n = _budget(
        manifest["requested_timesteps"], manifest["effective_config"]["n_steps"]
    )
    names = {
        "training_context.json",
        "native/manifest.json",
        "joins/manifest.json",
        "checkpoints/initial.zip",
    }
    for i in range(1, n + 1):
        prefix = f"rollouts/rollout-{i:06d}"
        names.update(
            {
                prefix + "/rollout_started.json",
                prefix + "/rollout_completed.json",
                prefix + "/policy-samples/manifest.json",
                f"checkpoints/after-rollout-{i:06d}.zip",
            }
        )
    return names


def _roster(root: Path) -> set[str]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("PPO evidence root must be a regular directory")
    names: set[str] = set()
    count = 0

    def onerror(error: OSError) -> None:
        raise error

    for parent, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
        count += len(dirs) + len(files)
        if count > store.MAX_RECORDS or len(Path(parent).relative_to(root).parts) > 8:
            raise ValueError("physical evidence roster budget")
        for name in dirs:
            if not stat.S_ISDIR((Path(parent) / name).lstat().st_mode):
                raise ValueError("non-directory evidence member")
        for name in files:
            path = Path(parent) / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("non-regular evidence member")
            names.add(path.relative_to(root).as_posix())
    return names


def _source_declaration() -> dict[str, Any]:
    import psycopg

    owners = (Path(__file__), Path(store.__file__))
    return {
        "psycopg": psycopg.__version__,
        "owners": [
            {
                "name": p.name,
                "sha256": _sha(
                    read_regular_file_snapshot(
                        p, field="evidence source", max_bytes=_MAX_META
                    )
                ),
            }
            for p in owners
        ],
    }


def _validate_source_declaration(value: object) -> None:
    declaration = _object(value, {"psycopg", "owners"})
    if type(declaration["psycopg"]) is not str or not declaration["psycopg"]:
        raise ValueError("missing psycopg runtime declaration")
    owners = declaration["owners"]
    if type(owners) is not list or len(owners) != 2:
        raise ValueError("evidence source owner roster")
    for item, name in zip(
        owners,
        ("portfolio_postgres_training.py", "_portfolio_postgres_store.py"),
        strict=True,
    ):
        record = _object(item, {"name", "sha256"})
        if record["name"] != name:
            raise ValueError("evidence source owner")
        _digest(record["sha256"], name)


@dataclass(frozen=True, slots=True)
class PostgresPPOReceipt:
    attempt_id: str
    manifest_sha256: str
    completion_sha256: str

    def __post_init__(self) -> None:
        store._require_run(self.attempt_id)
        _digest(self.manifest_sha256, "manifest")
        _digest(self.completion_sha256, "completion")


@dataclass(frozen=True, slots=True)
class PostgresPPORecordRef:
    schema: str
    attempt_id: str
    completion_sha256: str
    path: str
    ordinal: int
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.schema) is not str
            or self.schema != _REFERENCE
            or not store._is_hot_record(self.path)
        ):
            raise ValueError("PPO evidence reference schema/path")
        store._require_run(self.attempt_id)
        _digest(self.completion_sha256, "reference completion")
        _digest(self.sha256, "reference payload")
        _integer(self.ordinal, 0, store.MAX_RECORDS - 1, "record ordinal")
        _integer(self.size_bytes, 1, store.MAX_PAYLOAD, "record size")


@dataclass(frozen=True, slots=True)
class VerifiedPostgresPPOAttempt:
    receipt: PostgresPPOReceipt
    references: Mapping[str, PostgresPPORecordRef]
    _records: Mapping[str, bytes]

    def read(self, reference: PostgresPPORecordRef) -> bytes:
        if (
            type(reference) is not PostgresPPORecordRef
            or self.references.get(reference.path) != reference
        ):
            raise ValueError("unbound PostgreSQL PPO record reference")
        return self._records[reference.path]


def _verify_records(
    root: Path,
    manifest: dict[str, Any],
    completion: dict[str, Any],
    records: Mapping[str, bytes],
) -> None:
    """Check the complete journal roster, joins and recorded lifecycle; not replay."""
    context = _decode((root / "training_context.json").read_bytes())
    _validated_training_context(context, manifest)
    _validate_completion(
        completion,
        manifest=manifest,
        expected_checkpoint_sha256=_digest(
            completion["final_checkpoint_sha256"], "checkpoint"
        ),
        attempt_root=root,
    )
    total = manifest["requested_timesteps"]
    steps = manifest["effective_config"]["n_steps"]
    n = _budget(total, steps)
    context_digest = manifest["context_digest"]
    transform_digest = context["transform_digest"]
    symbols = manifest["context"]["symbols"]
    counts = context["policy_layout"]["action_space"]["nvec"]
    if (
        type(symbols) is not list
        or type(counts) is not list
        or len(symbols) != len(counts)
    ):
        raise ValueError("action space")
    for count in counts:
        _integer(count, 4, 66, "action count")

    def actions(value: Any) -> list[int]:
        if type(value) is not list or len(value) != len(counts):
            raise ValueError("action roster")
        return [
            _integer(code, 0, count - 1, "action code")
            for code, count in zip(value, counts, strict=True)
        ]

    native_manifest = _decode((root / "native/manifest.json").read_bytes())
    join_manifest = _decode((root / "joins/manifest.json").read_bytes())
    if (
        native_manifest.get("schema") != "shared_portfolio_episode_journal_v2"
        or native_manifest.get("declared_context_digest") != context_digest
        or join_manifest.get("schema") != "joint_portfolio_actor_native_join_v1"
        or join_manifest.get("context_digest") != context_digest
    ):
        raise ValueError("journal manifest context")
    versions: dict[int, str] = {}
    for rollout in range(1, n + 1):
        prefix = root / f"rollouts/rollout-{rollout:06d}"
        started = _decode((prefix / "rollout_started.json").read_bytes())
        sample = _decode((prefix / "policy-samples/manifest.json").read_bytes())
        if (
            sample.get("schema") != "portfolio_policy_sample_journal_v1"
            or sample.get("sample_schema") != "portfolio_policy_sample_v2"
            or sample.get("symbols") != symbols
            or sample.get("context_digest") != context_digest
            or sample.get("transform_digest") != transform_digest
            or sample.get("policy_version") != started["policy_version"]
        ):
            raise ValueError("policy sample manifest context")
        versions[rollout] = _digest(started["policy_version"], "policy version")

    order = {name: index for index, name in enumerate(records)}
    native_names = sorted(name for name in records if name.startswith("native/events/"))
    native_results: dict[str, tuple[dict[str, Any], str]] = {}
    episode: int | None = None
    next_episode = step = 0
    reset = False
    started_step: tuple[dict[str, Any], str] | None = None
    previous_native_ordinal = -1
    for seq, name in enumerate(native_names):
        if order[name] <= previous_native_ordinal:
            raise ValueError("native event storage order")
        previous_native_ordinal = order[name]
        if name != f"native/events/event-{seq:08d}.json":
            raise ValueError("native sequence roster")
        event = _object(
            _decode(records[name]),
            {"schema", "sequence", "episode_index", "event", "data"},
        )
        if event["schema"] != "shared_portfolio_episode_journal_v2":
            raise ValueError("native schema")
        _index(event["sequence"], seq, "native sequence")
        idx = _integer(event["episode_index"], 0, store.MAX_RECORDS, "episode index")
        facts = _object(event["data"])
        kind = event["event"]
        if kind == "episode_started":
            if episode is not None or idx != next_episode:
                raise ValueError("episode start")
            episode = idx
            next_episode += 1
            step = 0
            reset = False
        elif kind == "episode_reset":
            if episode != idx or reset:
                raise ValueError("episode reset")
            reset = True
        elif kind == "step_started":
            if episode != idx or not reset or started_step is not None:
                raise ValueError("step start")
            _index(facts["step_index"], step, "step index")
            started_step = (facts, name)
        elif kind == "step_result":
            if episode != idx or started_step is None:
                raise ValueError("step result lifecycle")
            _index(facts["step_index"], step, "step index")
            if canonical_json_bytes(facts["submitted_action"]) != canonical_json_bytes(
                started_step[0]["submitted_action"]
            ):
                raise ValueError("submitted action mismatch")
            trace = _object(facts["decision_trace"])
            if trace["schema"] != "shared_portfolio_decision_trace_v1" or actions(
                trace["raw_action_codes"]
            ) != actions(facts["raw_action_codes"]):
                raise ValueError("native trace actions")
            if (
                type(facts["reward"]) is not float
                or not math.isfinite(facts["reward"])
                or type(facts["terminated"]) is not bool
                or type(facts["truncated"]) is not bool
            ):
                raise ValueError("native reward/flags")
            native_results[name] = (event, started_step[1])
            started_step = None
            step += 1
            if facts["terminated"] or facts["truncated"]:
                episode = None
                reset = False
        elif kind == "episode_interrupted":
            if (
                episode != idx
                or started_step is not None
                or facts["completed"] is not False
                or facts["settlement_claimed"] is not False
                or facts["reason"] not in ("close", "manual_reset")
            ):
                raise ValueError("episode cutoff")
            episode = None
            reset = False
        else:
            raise ValueError("unexpected native event in completed attempt")
    if episode is not None or started_step is not None or len(native_results) != total:
        raise ValueError("native lifecycle incomplete")

    expected = set(native_names)
    seen: set[str] = set()
    previous_native = -1
    previous_join_ordinal = -1
    for i in range(total):
        rollout, sample_id = i // steps + 1, i % steps + 1
        actor_name = f"rollouts/rollout-{rollout:06d}/policy-samples/samples/sample-{sample_id:012d}.json"
        join_name = f"joins/events/transition-{i:012d}.json"
        expected.update((actor_name, join_name))
        actor = _object(
            _decode(records[actor_name]),
            {
                "schema",
                "batch_index",
                "forward_batch_size",
                "forward_output_metadata",
                "symbols",
                "inputs",
                "raw_action_codes",
                "joint_log_probability",
                "value_prediction",
                "policy_version",
                "policy_version_semantics",
                "context_digest",
                "transform_digest",
                "sample_id",
            },
        )
        join = _object(
            _decode(records[join_name]),
            {
                "schema",
                "sequence",
                "rollout_index",
                "actor_sample",
                "native_event",
                "raw_action_codes",
                "terminated",
                "truncated",
            },
        )
        _index(join["sequence"], i, "join sequence")
        _index(join["rollout_index"], rollout, "join rollout")
        _index(actor["sample_id"], sample_id, "actor sample ID")
        _index(actor["batch_index"], 0, "actor batch index")
        _index(actor["forward_batch_size"], 1, "actor batch size")
        if (
            join["schema"] != "joint_portfolio_actor_native_join_v1"
            or actor["schema"] != "portfolio_policy_sample_v2"
            or actor["symbols"] != symbols
            or actor["context_digest"] != context_digest
            or actor["transform_digest"] != transform_digest
            or actor["policy_version"] != versions[rollout]
            or actor["policy_version_semantics"] != manifest["policy_version_semantics"]
        ):
            raise ValueError("actor/join context")
        for key in ("joint_log_probability", "value_prediction"):
            if type(actor[key]) is not float or not math.isfinite(actor[key]):
                raise ValueError("actor numeric facts")
        ref = _object(join["actor_sample"], {"sample_id", "path", "sha256"})
        _index(ref["sample_id"], sample_id, "actor reference ID")
        if ref["path"] != actor_name or ref["sha256"] != _sha(records[actor_name]):
            raise ValueError("actor SHA reference")
        ref = _object(join["native_event"], {"sequence", "path", "sha256"})
        name = ref["path"]
        if type(name) is not str or name not in native_results or name in seen:
            raise ValueError("native join roster")
        native, step_name = native_results[name]
        _index(ref["sequence"], native["sequence"], "native reference sequence")
        if (
            ref["sequence"] <= previous_native
            or ref["sha256"] != _sha(records[name])
            or not order[actor_name] < order[step_name] < order[name] < order[join_name]
        ):
            raise ValueError("native SHA/order reference")
        facts = native["data"]
        if (
            actions(join["raw_action_codes"]) != actions(actor["raw_action_codes"])
            or actions(actor["raw_action_codes"]) != actions(facts["raw_action_codes"])
            or join["terminated"] is not facts["terminated"]
            or join["truncated"] is not facts["truncated"]
        ):
            raise ValueError("joined action or terminal parity")
        if order[actor_name] <= previous_join_ordinal:
            raise ValueError("native SHA/order reference")
        previous_join_ordinal = order[join_name]
        previous_native = ref["sequence"]
        seen.add(name)
    if expected != set(records) or seen != set(native_results):
        raise ValueError("PPO evidence roster closure")


def _read_envelopes(
    root: Path, receipt: PostgresPPOReceipt
) -> tuple[dict[str, Any], dict[str, Any]]:
    m = read_regular_file_snapshot(
        root / "manifest.json", field="PPO manifest", max_bytes=_MAX_META
    )
    f = read_regular_file_snapshot(
        root / "completion.json", field="PPO completion", max_bytes=_MAX_META
    )
    if _sha(m) != receipt.manifest_sha256 or _sha(f) != receipt.completion_sha256:
        raise ValueError("external PostgreSQL PPO receipt digest differs")
    manifest = _object(
        _decode(m), {"schema", "attempt_id", "storage", "source", "trainer"}
    )
    completion = _object(
        _decode(f),
        {"schema", "attempt_id", "manifest_sha256", "store", "controls", "trainer"},
    )
    if (
        manifest["schema"] != _MANIFEST
        or completion["schema"] != _COMPLETION
        or manifest["storage"] != store.SCHEMA
        or manifest["attempt_id"] != receipt.attempt_id
        or completion["attempt_id"] != receipt.attempt_id
        or completion["manifest_sha256"] != receipt.manifest_sha256
    ):
        raise ValueError("PostgreSQL attempt schema or binding differs")
    _validate_source_declaration(manifest["source"])
    return manifest, completion


def verify_postgres_ppo_attempt(
    root: str | Path, *, receipt: PostgresPPOReceipt, url: str | None = None
) -> VerifiedPostgresPPOAttempt:
    """Read the exact pinned DB snapshot and pinned local controls; no model deserialization."""
    if type(receipt) is not PostgresPPOReceipt:
        raise TypeError("independently retained PostgresPPOReceipt required")
    root = Path(root).absolute()
    found = _roster(root)
    if "failure.json" in found:
        raise ValueError("failed PPO attempt")
    m, f = _read_envelopes(root, receipt)
    names = _control_names(m["trainer"])
    pins = _object(f["controls"])
    if "sb3-logs/progress.csv" in pins:
        names.add("sb3-logs/progress.csv")
    if set(pins) != names or found != names | {"manifest.json", "completion.json"}:
        raise ValueError("PPO control roster differs")
    storage_pin = store.StorePin(
        **_object(f["store"], {"attempt_id", "count", "chain_sha256", "total_bytes"})
    )
    if storage_pin.attempt_id != receipt.attempt_id:
        raise ValueError("PPO storage attempt differs")
    records = store.read_closed_store(url, storage_pin)
    total_bytes = 0
    # Validate control digests against exact private copies, not later reads
    # of mutable producer paths.
    with tempfile.TemporaryDirectory(prefix="trade-rl-ppo-evidence-") as tmp:
        private = Path(tmp)
        for name in sorted(names):
            spec = _object(pins[name], {"size", "sha256"})
            limit = _MAX_ZIP if name.endswith(".zip") else _MAX_META
            size = _integer(spec["size"], 1, limit, "control size")
            total_bytes += size
            if total_bytes > _MAX_CONTROL_BYTES:
                raise ValueError("control aggregate budget")
            raw = read_verified_bytes(
                root / name,
                expected_digest=_digest(spec["sha256"], name),
                expected_size_bytes=size,
                field=name,
            )
            path = private / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        try:
            _verify_records(private, m["trainer"], f["trainer"], records)
        except (KeyError, TypeError, RecursionError) as error:
            raise ValueError("malformed PostgreSQL PPO evidence") from error
    if _roster(root) != found:
        raise ValueError("observed PPO roster drift")
    refs = {
        name: PostgresPPORecordRef(
            _REFERENCE,
            receipt.attempt_id,
            receipt.completion_sha256,
            name,
            i,
            len(raw),
            _sha(raw),
        )
        for i, (name, raw) in enumerate(records.items())
    }
    return VerifiedPostgresPPOAttempt(receipt, MappingProxyType(refs), records)


def fit_shared_portfolio_ppo_postgres(
    env: SharedPortfolioGymEnv,
    *,
    transform: PortfolioObservationTransform,
    output_root: str | Path,
    config: SharedPortfolioPPOConfig,
    url: str | None = None,
) -> PostgresPPOReceipt:
    """Opt-in native fit with PostgreSQL evidence and distinct versioned receipts.

    Initialize the dedicated service explicitly first. Never fall back to market
    data or the legacy backend. Failed/uncertain attempts are not resumable.
    """
    _budget(config.total_timesteps, config.n_steps)
    root = Path(output_root).expanduser().absolute()
    parent = _open_directory_descriptor_nofollow(root.parent)
    os.close(parent)
    if root.exists() or root.is_symlink():
        raise FileExistsError("PPO evidence attempt already exists")
    # Preflight only; no attempt is reserved until the trainer writes manifest.
    with store._connect(url) as c:
        store._check_schema(c)
    source = _source_declaration()
    attempt = uuid.uuid4().hex
    writer: store.PostgresRecordStore | None = None
    manifest_raw: bytes | None = None
    inner_manifest: dict[str, Any] | None = None
    inner_completion: dict[str, Any] | None = None
    failed = False

    def write(path: Path, payload: bytes) -> Path:
        nonlocal writer, manifest_raw, inner_manifest, inner_completion, failed
        name = path.relative_to(root).as_posix()
        if name == "failure.json":
            return atomic_write_bytes(
                path,
                canonical_json_bytes(
                    {
                        "schema": _FAILURE,
                        "attempt_id": attempt,
                        "trainer": _decode(payload),
                    }
                ),
            )
        if failed:
            raise RuntimeError("PostgreSQL PPO writer poisoned")
        try:
            if name == "manifest.json":
                if writer is not None or manifest_raw is not None:
                    raise ValueError("PPO manifest already written")
                inner_manifest = _decode(payload)
                _control_names(inner_manifest)
                manifest_raw = canonical_json_bytes(
                    {
                        "schema": _MANIFEST,
                        "attempt_id": attempt,
                        "storage": store.SCHEMA,
                        "source": source,
                        "trainer": inner_manifest,
                    }
                )
                atomic_write_bytes(path, manifest_raw)
                writer = store.PostgresRecordStore(url, attempt)
                return path
            if name == "completion.json":
                if writer is None or inner_completion is not None:
                    raise ValueError("PPO completion boundary")
                inner_completion = _decode(payload)
                return path
            if store._is_hot_record(name):
                if (
                    writer is None
                    or inner_completion is not None
                    or path.exists()
                    or path.is_symlink()
                ):
                    raise ValueError("PPO hot-record write boundary")
                writer.append(name, payload)
                return path
            return atomic_write_bytes(path, payload)
        except BaseException:
            failed = True
            raise

    primary: BaseException | None = None
    try:
        result: SharedPortfolioPPOTrainingResult = _fit_shared_portfolio_ppo(
            env,
            transform=transform,
            output_root=root,
            config=config,
            record_writer=write,
        )
        if (
            failed
            or writer is None
            or inner_manifest is None
            or manifest_raw is None
            or inner_completion is None
        ):
            raise ValueError("incomplete PostgreSQL trainer receipt")
        if (
            _sha(canonical_json_bytes(inner_manifest)) != result.manifest_sha256
            or _sha(canonical_json_bytes(inner_completion)) != result.completion_sha256
        ):
            raise ValueError("trainer receipt differs")
        snapshot = writer.snapshot()
        _verify_records(root, inner_manifest, inner_completion, snapshot.records)
        names = _control_names(inner_manifest)
        if (root / "sb3-logs/progress.csv").is_file():
            names.add("sb3-logs/progress.csv")
        if _roster(root) != names | {"manifest.json"}:
            raise ValueError("unexpected pre-completion control roster")
        controls: dict[str, dict[str, object]] = {}
        size = 0
        for name in sorted(names):
            if name.endswith(".zip"):
                with open_regular_binary(root / name, field="PPO checkpoint") as handle:
                    os.fsync(handle.fileno())
                _fsync_directory((root / name).parent)
            raw = read_regular_file_snapshot(
                root / name,
                field=name,
                max_bytes=_MAX_ZIP if name.endswith(".zip") else _MAX_META,
            )
            size += len(raw)
            if size > _MAX_CONTROL_BYTES:
                raise ValueError("PPO control budget")
            controls[name] = {"size": len(raw), "sha256": _sha(raw)}
        if (
            controls["training_context.json"]["sha256"]
            != result.training_context_sha256
        ):
            raise ValueError("trainer context pin differs")
        pin = writer.seal(snapshot)
        writer.close()
        writer = None
        # Flush the directory creation chain before announcing completion.
        # No production claim of power-loss durability follows from this.
        for directory, _, _ in os.walk(root, topdown=False, followlinks=False):
            _fsync_directory(Path(directory))
        _fsync_directory(root.parent)
        completion = canonical_json_bytes(
            {
                "schema": _COMPLETION,
                "attempt_id": attempt,
                "manifest_sha256": _sha(manifest_raw),
                "store": asdict(pin),
                "controls": controls,
                "trainer": inner_completion,
            }
        )
        receipt = PostgresPPOReceipt(attempt, _sha(manifest_raw), _sha(completion))
        atomic_write_bytes(root / "completion.json", completion)
        verify_postgres_ppo_attempt(root, receipt=receipt, url=url)
        return receipt
    except BaseException as error:
        primary = error
        if (
            root.is_dir()
            and manifest_raw is not None
            and not (root / "failure.json").exists()
        ):
            try:
                atomic_write_bytes(
                    root / "failure.json",
                    canonical_json_bytes(
                        {
                            "schema": _FAILURE,
                            "attempt_id": attempt,
                            "phase": "postgres-evidence",
                            "error_type": type(error).__name__,
                        }
                    ),
                )
            except BaseException as secondary:
                error.add_note(
                    f"PPO failure receipt also failed: {type(secondary).__name__}"
                )
        raise
    finally:
        if writer is not None:
            try:
                writer.close()
            except BaseException as error:
                if primary is None:
                    raise
                primary.add_note(f"PPO store close also failed: {type(error).__name__}")


initialize_postgres_ppo_evidence = store.initialize_postgres_ppo_evidence
__all__ = [
    "PostgresPPOReceipt",
    "PostgresPPORecordRef",
    "VerifiedPostgresPPOAttempt",
    "fit_shared_portfolio_ppo_postgres",
    "verify_postgres_ppo_attempt",
    "initialize_postgres_ppo_evidence",
]
