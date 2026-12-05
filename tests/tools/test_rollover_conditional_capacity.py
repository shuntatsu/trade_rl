"""Server-revalidated reads preserve the actual native-Git rollover oracle."""

import hashlib
import io
import json
import urllib.error
import urllib.parse
from collections import Counter
from email.message import Message

from tests.tools import test_rollover_scaled_capacity as scaled
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tools import github_coordination_production_workflow_history as history


def test_epoch3_conditional_capacity(tmp_path, monkeypatch):
    # The fake server evaluates each real fixture request, including all
    # mutations and fault injections. It never trusts a client validator
    # to decide whether a response changed.
    original = scaled.ScaledWire.open
    total = Counter()
    charged = Counter()
    not_modified = Counter()
    entered_epoch3 = False

    def conditional_response(wire, request, timeout):
        nonlocal entered_epoch3
        stage = wire.stage
        if stage == "epoch3_prepare" and not entered_epoch3:
            # Do not credit cache warmth from creating or repairing epoch 2.
            session = history._CONDITIONAL_SESSION.get()
            assert session is not None
            for url in tuple(session.entries):
                session.forget(url)
            entered_epoch3 = True
        result = original(wire, request, timeout)
        u = urllib.parse.urlsplit(request.full_url)
        if u.path == "/graphql":
            return result
        total[stage] += 1
        if request.get_method() == "GET":
            with result:
                raw = result.read()
            etag = '"' + hashlib.sha256(raw).hexdigest() + '"'
            headers = Message()
            headers["ETag"] = etag
            if request.get_header("If-none-match") == etag:
                not_modified[stage] += 1
                raise urllib.error.HTTPError(
                    request.full_url, 304, "Not Modified", headers, io.BytesIO()
                )
            result = io.BytesIO(raw)
            result.headers = headers
        charged[stage] += 1
        return result

    monkeypatch.setattr(scaled.ScaledWire, "open", conditional_response)
    with history.production_conditional_reads(TOKEN) as stats:
        scaled.test_epoch3_capacity_at_observed_roster(tmp_path, monkeypatch, True)
        assert stats.not_modified == sum(not_modified.values())
    assert entered_epoch3
    for stage in ("epoch3_prepare", "epoch3_execute"):
        assert total[stage] == charged[stage] + not_modified[stage]
        assert not_modified[stage] > 0
    # 3000 is an engineering target for the primary REST charge, not
    # a weakened transaction cap. Both phases and the intentional drift
    # rejection in preparation are included. All original assertions
    # (including final durable VERIFIED) execute above.
    assert charged["epoch3_prepare"] + charged["epoch3_execute"] < 3000
    print(
        "CONDITIONAL_CAPACITY",
        json.dumps(
            {
                stage: {
                    "rest_requests": total[stage],
                    "simulated_primary_charges": charged[stage],
                    "server_304": not_modified[stage],
                }
                for stage in ("epoch3_prepare", "epoch3_execute")
            },
            sort_keys=True,
        ),
        flush=True,
    )
