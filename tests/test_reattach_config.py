"""A failed config read must not turn a reattached session into an unconfigured one."""
import json

import pytest
from sandbox_fakes import FakeSandboxProvider, make_engine

from harness_run.runtime.sandbox import handoff


class Store:
    def __init__(self, outcome):
        self.outcome = outcome

    def get_bytes(self, key):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("outcome", [
    PermissionError("dummy secret must not be echoed"), TimeoutError("temporary"),
    b"invalid-json", b"[]", b"null",
])
def test_read_or_decode_failure_is_not_absence(outcome):
    with pytest.raises(RuntimeError, match="refusing fallback") as error:
        handoff.load_session_config("gs://audit-bucket", "audit", store=Store(outcome))
    assert "dummy secret" not in str(error.value)


def test_known_absence_still_supports_an_unconfigured_session():
    assert handoff.load_session_config("gs://audit-bucket", "audit",
                                       store=Store(KeyError("absent"))) is None


def test_failed_reattach_does_not_dispatch_or_cache_fallback(monkeypatch):
    store = Store(PermissionError("denied"))
    monkeypatch.setattr(handoff, "GcsBlobStore", lambda *a, **kw: store)
    provider = FakeSandboxProvider()
    engine = make_engine(provider, output_bucket="gs://audit-bucket")
    session = engine.get_session("0b6e1c5e-6a0f-4a5e-9d1b-3f1f6d1c2a01")
    with pytest.raises(RuntimeError, match="refusing fallback"):
        session.run("dummy")
    assert not session._session_config_resolved
    assert session._session_config_uri is None
    assert provider.calls == []  # never reached the platform
    store.outcome = json.dumps({"permission_mode": "default"}).encode()
    assert session._client_spec().permission_mode == "default"
    assert session._session_config_resolved


@pytest.mark.parametrize("session_id", [
    "audit",                                       # not an id start_session issues
    "0b6e1c5e",                                    # a prefix of a real id
    "0b6e1c5e-6a0f-4a5e-9d1b-3f1f6d1c2a01-x",      # a real id with a suffix
    "0B6E1C5E-6A0F-4A5E-9D1B-3F1F6D1C2A01",        # not the canonical spelling
    "0b6e1c5e6a0f4a5e9d1b3f1f6d1c2a01",            # ditto (no dashes)
    "", None,
])
def test_get_session_accepts_only_ids_start_session_issues(session_id):
    engine = make_engine(FakeSandboxProvider(), output_bucket="gs://audit-bucket")
    with pytest.raises(ValueError, match="canonical UUID"):
        engine.get_session(session_id)


def test_get_session_accepts_a_started_session_id():
    engine = make_engine(FakeSandboxProvider(), output_bucket="gs://audit-bucket")
    sid = engine.start_session().session_id
    assert engine.get_session(sid).session_id == sid
    other = make_engine(FakeSandboxProvider(), output_bucket="gs://audit-bucket")
    assert other.get_session(sid).session_id == sid  # another process: no in-memory record
