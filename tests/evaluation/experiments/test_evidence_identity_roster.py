"""EvidenceSet identity must not erase unbound or mutable roster members."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_evidence_identity import _published_evidence
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.evidence import (
    EvidenceSet,
    load_evidence_set,
)


@pytest.mark.parametrize("location", ["manifest", "run_entry"])
def test_public_loader_refuses_unbound_evidence_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    store, plan, evidence = _published_evidence(tmp_path, monkeypatch)
    root = store.root / "evidence" / "baseline"
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    target = manifest if location == "manifest" else manifest["run_digests"][0]
    target["unbound_status"] = "approved"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # The existing fingerprint did not include the additional member at all.
    assert manifest["fingerprint"] == evidence.fingerprint
    with pytest.raises(ArtifactIntegrityError, match="fields"):
        load_evidence_set(root, expected_plan=plan)


def _identity() -> EvidenceSet:
    body = {
        "schema_version": "controlled_evidence_set_v1",
        "semantic_config_digest": "a" * 64,
        "ppo_seeds": [1, 2],
        "run_digests": [
            {"ppo_seed": 1, "artifact_digest": "b" * 64},
            {"ppo_seed": 2, "artifact_digest": "c" * 64},
        ],
        "research_context_digest": "d" * 64,
    }
    return EvidenceSet(
        fingerprint=content_digest(body),
        semantic_config_digest="a" * 64,
        ppo_seeds=(1, 2),
        run_digests=((1, "b" * 64), (2, "c" * 64)),
        research_context_digest="d" * 64,
    )


@pytest.mark.parametrize("location", ["outer", "row"])
def test_evidence_identity_refuses_mutable_run_roster(location: str) -> None:
    evidence = _identity()
    roster = (
        list(evidence.run_digests)
        if location == "outer"
        else tuple(list(row) for row in evidence.run_digests)
    )
    with pytest.raises(ArtifactIntegrityError, match="roster"):
        replace(evidence, run_digests=roster)


@pytest.mark.parametrize("seed", [True, 1.0])
def test_evidence_identity_refuses_equal_but_noninteger_run_seed(seed) -> None:
    evidence = _identity()
    roster = ((seed, "b" * 64), (2, "c" * 64))
    body = evidence.to_payload()
    body.pop("fingerprint")
    body["run_digests"][0]["ppo_seed"] = seed
    with pytest.raises(ArtifactIntegrityError, match="seed|roster"):
        replace(evidence, run_digests=roster, fingerprint=content_digest(body))


def test_evidence_identity_keeps_existing_fingerprint_and_payload() -> None:
    evidence = _identity()
    body = evidence.to_payload()
    assert body.pop("fingerprint") == content_digest(body)
    assert type(evidence.ppo_seeds) is tuple
    assert type(evidence.run_digests) is tuple
    assert all(type(row) is tuple for row in evidence.run_digests)
