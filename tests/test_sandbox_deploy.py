"""Offline tests for the sandbox deploy path: the image builder and ``deploy`` / ``get_engine``.

No Docker, no GCP: the registry check is stubbed, the platform is ``FakeSandboxProvider``,
the deploy record goes to a ``LocalBlobStore``.
"""

from __future__ import annotations

from pathlib import Path

import time

import pytest
from sandbox_fakes import FakeSandboxProvider

from harness_run.ports.blobstore import LocalBlobStore
from harness_run.runtime.sandbox import _image, backend, handoff
from harness_run.spec import AgentSpec, SkillSource


def _spec(**overrides) -> AgentSpec:
    base = {"name": "test-agent", "model": "claude-sonnet-4-6", "harness": "claude-code"}
    base.update(overrides)
    return AgentSpec(**base)


# -- the image ---------------------------------------------------------------------------


def test_build_requirements_includes_base_and_spec_packages() -> None:
    reqs = _image.build_requirements(_spec(packages=["pandas==2.2.*"]))
    assert "claude-agent-sdk==0.2.184" in reqs
    assert "uv>=0.5" in reqs and "google-cloud-storage" in reqs
    assert "pandas==2.2.*" in reqs
    assert not any("harness-run" in r for r in reqs)  # the toolkit is COPYed, not installed
    assert not any(r.startswith(("google-adk", "google-cloud-aiplatform", "a2a-sdk", "cloudpickle")) for r in reqs)


def test_build_requirements_spec_repin_merges_into_one_line() -> None:
    reqs = _image.build_requirements(_spec(packages=["jsonschema>=4"]))
    assert [r for r in reqs if r.startswith("jsonschema")] == ["jsonschema>=4"]


def test_build_requirements_conflicting_spec_pin_raises() -> None:
    with pytest.raises(ValueError, match="unsatisfiable"):
        _image.build_requirements(_spec(packages=["claude-agent-sdk==0.1.0"]))


def test_build_requirements_url_requirement_passes_through() -> None:
    url = "mypkg @ https://example.com/mypkg-1.0-py3-none-any.whl"
    assert url in _image.build_requirements(_spec(packages=[url]))


def test_build_requirements_codex_bakes_the_sdk_only_when_baked() -> None:
    assert _image.CODEX_REQUIREMENT not in _image.build_requirements(_spec())
    assert _image.CODEX_REQUIREMENT in _image.build_requirements(_spec(harness="codex"))
    assert _image.CODEX_REQUIREMENT in _image.build_requirements(_spec(harnesses=("claude-code", "codex")))


def test_render_dockerfile_contract() -> None:
    text = _image.render_dockerfile(_spec(), has_skills=True)
    assert text.startswith("# Generated")
    assert "FROM python:3.12-slim-bookworm" in text
    assert "COPY skills /opt/toolkit/skills" in text
    assert "USER agent" in text and "EXPOSE 8080" in text
    # -P keeps the agent-writable working directory off the worker's import path.
    assert 'CMD ["python", "-P", "-m", "harness_run.runtime.sandbox.worker"]' in text
    assert "WORKDIR /workspace" in text
    assert "HARNESS_RUN_BAKED_SPEC=/opt/toolkit/spec.json" in text
    assert "COPY skills" not in _image.render_dockerfile(_spec(), has_skills=False)


def test_stage_skills_local(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "my-skill").mkdir(parents=True)
    (src / "my-skill" / "SKILL.md").write_text("hello skill")
    names = _image.stage_skills(_spec(skills=(SkillSource.local(str(src)),)), str(tmp_path / "dest"))
    assert names == ["my-skill"]
    assert (tmp_path / "dest" / "my-skill" / "SKILL.md").read_text() == "hello skill"


def test_stage_build_context_is_complete_and_content_addressed(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "sk").mkdir(parents=True)
    (src / "sk" / "SKILL.md").write_text("s")
    spec = _spec(skills=(SkillSource.local(str(src)),), packages=("httpx",))
    ctx, digest = _image.stage_build_context(spec)
    assert (ctx / "Dockerfile").is_file() and (ctx / "requirements.txt").is_file()
    assert (ctx / "harness_run" / "runtime" / "sandbox" / "worker.py").is_file()
    assert (ctx / "skills" / "sk" / "SKILL.md").is_file()
    import json
    assert json.loads((ctx / "spec.json").read_text())["name"] == "test-agent"
    assert "httpx" in (ctx / "requirements.txt").read_text()
    assert len(digest) == 16
    # Deterministic: the same spec from the same toolkit hashes the same; a change does not.
    _, again = _image.stage_build_context(spec)
    assert again == digest
    _, other = _image.stage_build_context(_spec(packages=("httpx", "rich")))
    assert other != digest
    # No skills: no skills/ dir in the context and no COPY line.
    ctx2, _ = _image.stage_build_context(_spec())
    assert not (ctx2 / "skills").exists() and "COPY skills" not in (ctx2 / "Dockerfile").read_text()


def _restricted_toolkit(tmp_path: Path, name: str) -> Path:
    """A copy of the toolkit package as a 077 umask leaves it: files 0600, dirs 0700."""
    import shutil

    pkg = tmp_path / name / "harness_run"
    shutil.copytree(_image._toolkit_package_dir(), pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in [pkg, *pkg.rglob("*")]:
        path.chmod(0o700 if path.is_dir() else 0o600)
    return pkg


def test_a_context_staged_under_a_restrictive_umask_is_readable_by_the_image_user(
        tmp_path: Path, monkeypatch) -> None:
    import os
    import stat

    pkg = _restricted_toolkit(tmp_path, "tk")
    (pkg / "tool.sh").write_text("#!/bin/sh\n")
    (pkg / "tool.sh").chmod(0o700)
    monkeypatch.setattr(_image, "_toolkit_package_dir", lambda: pkg)
    src = tmp_path / "src"
    old = os.umask(0o077)
    try:
        (src / "sk").mkdir(parents=True)
        (src / "sk" / "SKILL.md").write_text("s")
        ctx, _ = _image.stage_build_context(_spec(skills=(SkillSource.local(str(src)),)))
    finally:
        os.umask(old)
    modes = {p.relative_to(ctx).as_posix(): stat.S_IMODE(p.stat().st_mode)
             for p in [ctx, *ctx.rglob("*")]}
    for rel, mode in modes.items():
        if (ctx / rel).is_dir():
            assert mode == 0o755, rel
        elif rel == "harness_run/tool.sh":
            assert mode == 0o755, rel
        else:
            assert mode == 0o644, rel
    assert {"spec.json", "requirements.txt", "Dockerfile", "skills/sk/SKILL.md"} <= modes.keys()


def test_the_image_tag_covers_modes_but_not_the_umask(tmp_path: Path, monkeypatch) -> None:
    import shutil

    restricted = _restricted_toolkit(tmp_path, "a")
    open_pkg = tmp_path / "b" / "harness_run"
    shutil.copytree(restricted, open_pkg)
    for path in [open_pkg, *open_pkg.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    monkeypatch.setattr(_image, "_toolkit_package_dir", lambda: restricted)
    _, digest = _image.stage_build_context(_spec())
    monkeypatch.setattr(_image, "_toolkit_package_dir", lambda: open_pkg)
    _, same = _image.stage_build_context(_spec())
    assert same == digest  # normalized: the installing umask does not change the image
    (open_pkg / "__init__.py").chmod(0o755)
    _, executable = _image.stage_build_context(_spec())
    assert executable != digest  # a real mode difference is another image

    import hashlib
    ctx, _ = _image.stage_build_context(_spec())
    before = hashlib.sha256()
    _image._tree_digest(ctx, before)
    (ctx / "spec.json").chmod(0o600)
    after = hashlib.sha256()
    _image._tree_digest(ctx, after)
    assert before.hexdigest() != after.hexdigest()


def test_build_and_push_refuses_an_image_whose_worker_cannot_start(monkeypatch, tmp_path) -> None:
    calls: list[list[str]] = []

    def run(cmd, capture=False):
        calls.append(cmd)
        failed = cmd[1] == "run"
        return _image.subprocess.CompletedProcess(
            cmd, 1 if failed else 0, "", "PermissionError: [Errno 13] harness_run/__init__.py")

    monkeypatch.setattr(_image.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(_image, "_run", run)
    with pytest.raises(RuntimeError, match="cannot start as agent .*PermissionError"):
        _image.build_and_push(tmp_path, "r/x:1")
    assert [c[1] for c in calls] == ["build", "run"]  # never pushed
    check = calls[1]
    assert "--entrypoint" in check and check[check.index("r/x:1") + 1:check.index("r/x:1") + 3] == ["-P", "-c"]
    assert "--user" not in check  # as the image's own USER


def test_build_and_push_checks_the_image_before_pushing(monkeypatch, tmp_path) -> None:
    calls: list[str] = []
    monkeypatch.setattr(_image.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(_image, "_run", lambda cmd, capture=False: calls.append(cmd[1])
                        or _image.subprocess.CompletedProcess(cmd, 0, "", ""))
    assert _image.build_and_push(tmp_path, "r/x:1") == "r/x:1"
    assert calls == ["build", "run", "push"]


def test_image_self_check_compiles() -> None:
    compile(_image.IMAGE_SELF_CHECK, "<self-check>", "exec")


def test_image_uri_and_default_repo() -> None:
    assert _image.default_image_repo("proj", "us-central1") == "us-central1-docker.pkg.dev/proj/harness-run"
    assert _image.image_uri("r/repo/", "My Agent_1", "abc") == "r/repo/harness-run-my-agent_1:abc"
    assert _image.image_uri("r/repo", "harness-run-smoke", "abc") == "r/repo/harness-run-smoke:abc"  # no double prefix


def test_validate_resource_limits_rejects_malformed() -> None:
    _image.validate_resource_limits({"cpu": "8", "memory": "16Gi"})
    for bad in ({"cpu": "4"}, {"cpu": "16", "memory": "8Gi"}, {"cpu": "4", "memory": "8G"},
                {"cpu": "4", "memory": "8Gi", "gpu": "1"}, {"cpu": "0", "memory": "8Gi"}):
        with pytest.raises(ValueError):
            _image.validate_resource_limits(bad)


def test_build_and_push_needs_docker(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(_image.shutil, "which", lambda name: None)
    assert _image.image_exists("r/x:1") is False
    with pytest.raises(RuntimeError, match="Docker CLI"):
        _image.build_and_push(tmp_path, "r/x:1")


# -- deploy / get_engine / list_engines -------------------------------------------------------


@pytest.fixture
def records(tmp_path, monkeypatch):
    store = LocalBlobStore(str(tmp_path / "blobs"))
    monkeypatch.setattr(handoff, "GcsBlobStore", lambda bucket, *a, **kw: store)
    monkeypatch.setattr(handoff, "ensure_handoff_lifecycle", lambda *a, **kw: True)
    return store


@pytest.fixture
def no_docker(monkeypatch):
    """The image is 'already in the registry', so deploy never shells out."""
    built = []
    monkeypatch.setattr(_image, "image_exists", lambda uri: True)
    monkeypatch.setattr(_image, "build_and_push", lambda ctx, uri, log=None: built.append(uri) or uri)
    return built


def test_deploy_creates_a_template_writes_the_record_and_returns_a_handle(records, no_docker):
    provider = FakeSandboxProvider()
    spec = _spec(packages=("httpx",))
    log = []
    engine = backend.deploy(spec, "proj", "us-central1", output_bucket="gs://out", provider=provider,
                            resource_limits={"cpu": "8", "memory": "16Gi"}, log=log.append)
    assert no_docker == []  # image existed: no build
    (tpl,) = provider.list_templates()
    assert tpl["display_name"] == "test-agent" and tpl["cpu"] == "8" and tpl["memory"] == "16Gi"
    assert tpl["image_uri"].startswith("us-central1-docker.pkg.dev/proj/harness-run/harness-run-test-agent:")
    assert engine.resource == tpl["name"] and engine.version == "t1" and engine.name == "test-agent"
    assert engine.spec == spec and engine._spec_known and engine._use_vertex
    assert engine._model_service_account == "harness-run-model@proj.iam.gserviceaccount.com"
    record = handoff.load_deploy_record("gs://out", "test-agent", "t1", store=records)
    assert record["spec"] == spec.to_dict() and record["image"] == tpl["image_uri"]
    assert record["resource_limits"] == {"cpu": "8", "memory": "16Gi"} and record["warm_pool"] is False
    assert any("creating template" in line for line in log)


def test_deploy_builds_when_the_image_is_missing_and_reuses_a_matching_template(records, no_docker, monkeypatch):
    provider = FakeSandboxProvider()
    monkeypatch.setattr(_image, "image_exists", lambda uri: False)
    first = backend.deploy(_spec(), "proj", "us-central1", output_bucket="gs://out", provider=provider)
    assert len(no_docker) == 1 and no_docker[0].startswith("us-central1-docker.pkg.dev/proj/harness-run/")
    # Same spec, same toolkit: same image, and the newest template already serves it.
    second = backend.deploy(_spec(), "proj", "us-central1", output_bucket="gs://out", provider=provider)
    assert second.resource == first.resource and len(provider.list_templates()) == 1
    # A different image (a new spec) mints a new version; the previous one is retired.
    third = backend.deploy(_spec(packages=("rich",)), "proj", "us-central1", output_bucket="gs://out",
                           provider=provider)
    third._join_background()
    assert third.resource != first.resource
    assert provider.deleted_templates == [first.resource]
    assert [t["name"] for t in provider.list_templates()] == [third.resource]


def test_deploy_rejects_removed_and_unknown_kwargs_before_any_side_effect(records, no_docker):
    # PR #84 review, E2: deploy() swallowed **kwargs while get_engine() rejected them, so a
    # migrated deploy script passing service_account= or new_engine= believed it set something.
    provider = FakeSandboxProvider()
    with pytest.raises(TypeError, match=r"service_account=.*removed with the sandbox runtime"):
        backend.deploy(_spec(), "proj", "l", image="img:1", provider=provider, service_account="x@p.iam")
    with pytest.raises(TypeError, match=r"new_engine=.*removed"):
        backend.deploy(_spec(), "proj", "l", image="img:1", provider=provider, new_engine=True)
    with pytest.raises(TypeError, match=r"unexpected keyword argument\(s\) \['pool_sizee'\]"):
        backend.deploy(_spec(), "proj", "l", image="img:1", provider=provider, pool_sizee=3)
    assert provider.list_templates() == [] and no_docker == []


def test_deploy_reuses_a_template_only_when_its_egress_flag_matches(records, no_docker):
    # PR #84 review, C: redeploying the same image with internet_access=False used to return
    # the existing template with egress on and report a no-op.
    provider = FakeSandboxProvider()
    on = backend.deploy(_spec(), "proj", "l", image="img:1", output_bucket="gs://out", provider=provider,
                        internet_access=True)
    off = backend.deploy(_spec(), "proj", "l", image="img:1", output_bucket="gs://out", provider=provider,
                         internet_access=False)
    off._join_background()
    assert off.resource != on.resource
    assert provider.templates[off.resource]["internet_access"] is False
    record = handoff.load_deploy_record("gs://out", "test-agent", off.version, store=records)
    assert record["internet_access"] is False  # the deploy record says what was asked
    again = backend.deploy(_spec(), "proj", "l", image="img:1", output_bucket="gs://out", provider=provider,
                           internet_access=False)
    assert again.resource == off.resource  # a matching flag is a no-op again
    # A listing that does not report the flag is trusted for the default (on) only.
    provider.templates[again.resource]["internet_access"] = None
    assert backend.deploy(_spec(), "proj", "l", image="img:1", output_bucket="gs://out", provider=provider,
                          internet_access=False).resource != again.resource


def test_deploy_with_image_skips_the_build_and_fills_the_pool(records, no_docker, monkeypatch):
    from harness_run.runtime.sandbox import roster as roster_mod

    monkeypatch.setattr(_image, "image_exists", lambda uri: pytest.fail("no registry check with image="))
    monkeypatch.setattr(roster_mod, "GcsRosterStore",
                        lambda bucket, credentials=None: roster_mod.InMemoryRosterStore())
    provider = FakeSandboxProvider()
    engine = backend.deploy(_spec(), "proj", "l", warm_pool=True, pool_size=2, pool_max_wait_s=600,
                            output_bucket="gs://out", provider=provider, image="r/harness-run-x:custom")
    assert provider.list_templates()[0]["image_uri"] == "r/harness-run-x:custom"
    assert len(provider.live()) == 2 and engine.wait_until_warm(timeout=1)
    for sb in provider.list():
        assert sb["ttl_s"] == 600 + backend.DEFAULT_MAX_TURN_S  # idle life + room for a turn
    assert handoff.load_deploy_record("gs://out", "test-agent", "t1", store=records)["pool_max_wait_s"] == 600


def test_deploy_validation_happens_before_any_side_effect(records, no_docker):
    provider = FakeSandboxProvider()
    with pytest.raises(ValueError, match="warm_pool=True"):
        backend.deploy(_spec(), "p", "l", pool_max_wait_s=10, provider=provider)
    with pytest.raises(ValueError, match="positive, finite"):
        backend.deploy(_spec(), "p", "l", warm_pool=True, pool_max_wait_s=float("nan"), provider=provider)
    with pytest.raises(ValueError, match="resource_limits"):
        backend.deploy(_spec(), "p", "l", resource_limits={"cpu": "32", "memory": "8Gi"}, provider=provider)
    assert provider.list_templates() == [] and no_docker == []


def test_deploy_api_key_mode_records_no_model_account(records, no_docker):
    provider = FakeSandboxProvider()
    engine = backend.deploy(_spec(), "proj", "l", output_bucket="gs://out", provider=provider, use_vertex=False)
    assert engine._use_vertex is False and engine._model_service_account is None
    assert handoff.load_deploy_record("gs://out", "test-agent", "t1", store=records)["model_service_account"] is None


def test_get_engine_resolves_the_newest_template_and_reads_the_record(records, no_docker):
    provider = FakeSandboxProvider()
    backend.deploy(_spec(max_turns=7), "proj", "l", output_bucket="gs://out", provider=provider,
                   warm_pool=True, pool_size=0, model_service_account="custom@proj.iam.gserviceaccount.com")
    engine = backend.get_engine("test-agent", "proj", "l", output_bucket="gs://out", provider=provider)
    assert engine._spec_known and engine.spec.max_turns == 7 and engine.version == "t1"
    assert engine._warm is True and engine._model_service_account == "custom@proj.iam.gserviceaccount.com"
    assert backend.get_engine("test-agent", "proj", "l", output_bucket="gs://out", provider=provider,
                              warm_pool=False)._warm is False


def test_get_engine_without_a_record_is_addressing_only(no_docker, monkeypatch):
    monkeypatch.setattr(handoff, "load_deploy_record", lambda *a, **kw: None)
    provider = FakeSandboxProvider()
    old = provider.add_template("test-agent", create_time=1.0)
    new = provider.add_template("test-agent", create_time=2.0)
    # The gap is announced at lookup, where the operator looks (field report on #84: a deploy
    # interrupted mid-poll left an ACTIVE template with no record; turns failed days later).
    with pytest.warns(UserWarning, match="version t2 has no deploy record under gs://proj-agent-output.*re-run sandbox.deploy"):
        engine = backend.get_engine("test-agent", "proj", "l", provider=provider)
    assert engine.resource == new and not engine._spec_known and engine.spec.model == ""
    assert engine.versions() == ["t2", "t1"]
    assert [r["current"] for r in engine.revisions()] == [True, False]
    with pytest.warns(UserWarning, match="version t1 has no deploy record"):
        pinned = backend.get_engine("test-agent", "proj", "l", version="t1", provider=provider)
    assert pinned.resource == old and pinned.version == "t1"
    with pytest.raises(LookupError, match="no version"):
        backend.get_engine("test-agent", "proj", "l", version="t9", provider=provider)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no bucket to look in: nothing to warn about
        backend.get_engine("test-agent", provider=provider)
    with pytest.raises(LookupError, match="no deployed engine"):
        backend.get_engine("other", "proj", "l", provider=provider)


def test_get_engine_rejects_removed_kwargs():
    with pytest.raises(TypeError, match="SessionConfig"):
        backend.get_engine("n", "p", "l", spec=_spec())
    with pytest.raises(TypeError, match="deploy-time"):
        backend.get_engine("n", "p", "l", scoped_gcs=False)
    with pytest.raises(TypeError, match="unexpected"):
        backend.get_engine("n", "p", "l", bogus=1)


def test_list_engines_groups_templates_by_name():
    provider = FakeSandboxProvider()
    provider.add_template("a", create_time=1.0)
    newest = provider.add_template("a", create_time=2.0)
    provider.add_template("b")
    rows = {r["name"]: r for r in backend.list_engines("p", "l", provider=provider)}
    assert rows["a"]["versions"] == 2 and rows["a"]["resource"] == newest and rows["b"]["versions"] == 1


def test_get_engine_skips_failed_and_provisioning_templates(records, no_docker):
    # A deploy whose template ended FAILED (field note on #84) must not become "the newest version".
    provider = FakeSandboxProvider()
    backend.deploy(_spec(), "proj", "l", output_bucket="gs://out", provider=provider)
    failed = provider.add_template("test-agent", image="img:2", create_time=time.time() + 100)
    provider.templates[failed]["state"] = "FAILED"
    with pytest.warns(UserWarning, match="not ACTIVE; resolving to t1"):
        engine = backend.get_engine("test-agent", "proj", "l", output_bucket="gs://out", provider=provider)
    assert engine.version == "t1" and engine._spec_known
    assert [r["state"] for r in engine.revisions()] == ["FAILED", "ACTIVE"]
    provider.templates[engine.resource]["state"] = "FAILED"
    with pytest.raises(LookupError, match="no ACTIVE version: t2 is FAILED, t1 is FAILED"):
        backend.get_engine("test-agent", "proj", "l", output_bucket="gs://out", provider=provider)


def test_deploy_reports_template_progress_and_retires_failed_versions(records, no_docker, monkeypatch):
    provider = FakeSandboxProvider()
    failed = provider.add_template("test-agent", image="img:0", create_time=1.0)
    provider.templates[failed]["state"] = "FAILED"
    lines = []
    monkeypatch.setattr(backend.time, "sleep", lambda s: None)
    engine = backend.deploy(_spec(), "proj", "l", output_bucket="gs://out", provider=provider, log=lines.append)
    engine._join_background()
    assert any("PROVISIONING" in line for line in lines) and any("is ACTIVE" in line for line in lines)
    assert failed in provider.deleted_templates  # the failed attempt is retired with the previous versions


def test_session_skills_resolution_bakes_no_skills(tmp_path: Path) -> None:
    """``skills_resolution="session"``: the image carries no skills, so a skill change is no redeploy."""
    import json

    spec = _spec(skills=(SkillSource.git("https://h/skills.git", ref="main", auth="SKILLS_TOKEN"),),
                 skills_resolution="session")
    assert _image.stage_skills(spec, str(tmp_path / "dest")) == [] and not (tmp_path / "dest").exists()
    ctx, digest = _image.stage_build_context(spec)  # no clone attempted: nothing to resolve at deploy
    assert not (ctx / "skills").exists() and "COPY skills" not in (ctx / "Dockerfile").read_text()
    assert json.loads((ctx / "spec.json").read_text())["skills_resolution"] == "session"
    # The sources ride the baked spec, so the worker knows what to resolve (the token's name only).
    baked_skills = json.loads((ctx / "spec.json").read_text())["skills"]
    assert baked_skills == [{"kind": "git", "subdir": "skills", "url": "https://h/skills.git", "ref": "main",
                             "auth": "SKILLS_TOKEN"}]
    # A different ref is a different spec, but the image contents do not depend on the repository.
    _, other = _image.stage_build_context(_spec(skills=(SkillSource.git("https://h/skills.git", ref="v2"),),
                                                skills_resolution="session"))
    assert other != digest


def test_deploy_rejects_session_resolution_of_a_local_source_before_any_side_effect(records, no_docker, tmp_path):
    provider = FakeSandboxProvider()
    spec = _spec(skills=(SkillSource.local(str(tmp_path)),), skills_resolution="session")
    with pytest.raises(ValueError, match="must be a git repository"):
        backend.deploy(spec, "p", "l", provider=provider)
    with pytest.raises(ValueError, match="must be a git repository"):
        backend.deploy(spec, "p", "l", provider=provider, image="repo/img@sha256:" + "0" * 64)  # no build either
    assert provider.list_templates() == [] and no_docker == []


def test_stage_skills_records_the_deploy_time_provenance(tmp_path: Path) -> None:
    from harness_run.skills import read_sources

    src = tmp_path / "src"
    (src / "my-skill").mkdir(parents=True)
    (src / "my-skill" / "SKILL.md").write_text("hello skill")
    _image.stage_skills(_spec(skills=(SkillSource.local(str(src)),)), str(tmp_path / "dest"))
    assert read_sources(tmp_path / "dest") == [{"kind": "local", "path": str(src), "skills": ["my-skill"]}]
    # The record is a file next to the folders: the context's mode normalisation and the
    # worker's folder discovery both leave it alone.
    ctx, _ = _image.stage_build_context(_spec(skills=(SkillSource.local(str(src)),)))
    assert (ctx / "skills" / ".harness-run-sources.json").is_file()
    from harness_run.skills import discover_skill_names

    assert discover_skill_names(ctx / "skills") == ["my-skill"]
