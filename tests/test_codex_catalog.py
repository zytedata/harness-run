"""The context-window catalog against the real, pinned codex binary (offline).

``context_window`` must change the model's window and nothing else the model sees. These
tests run ``codex exec`` against a local capture server (``codex_capture.py``) with the
overrides the harness builds, with and without the catalog, and compare the requests.
"""

from __future__ import annotations

import subprocess

import pytest
from codex_capture import capture_request, stable

from harness_run import AgentSpec
from harness_run.harness._codex_catalog import codex_binary, unknown_model_template
from harness_run.harness.codex import CodexHarness
from harness_run.harness.context import RunContext

_MODEL = "openrouter/some-vendor/brand-new-model"


def _codex_version() -> str:
    out = subprocess.run(
        [str(codex_binary()), "--version"], capture_output=True, text=True, check=True
    )
    return out.stdout.split()[-1]


def _request(tmp_path, name: str, **spec_kw) -> dict:
    spec = AgentSpec(name="a", model=_MODEL, harness="codex", **spec_kw)
    ctx = RunContext(
        spec=spec, prompt="go", job_dir=tmp_path / name / "job", session_id="sid",
        secrets={"OPENROUTER_API_KEY": "unused"},
    )
    ctx.workspace.mkdir(parents=True, exist_ok=True)
    # "{base_url}" is filled in with the capture server's address.
    opts = CodexHarness().build_options(spec, ctx, openrouter_base_url="{base_url}")
    overrides = [
        *opts.codex_config.config_overrides,
        "model_providers.openrouter.request_max_retries=0",
        "model_providers.openrouter.stream_max_retries=0",
    ]
    env = {k: v for k, v in opts.codex_config.env.items() if k != "CODEX_HOME"}
    return capture_request(
        codex_binary(), tmp_path / name, opts.thread_args["model"], overrides, env
    )


def test_template_matches_the_pinned_codex():
    """Regenerate with ``dev/gen_codex_unknown_model.py`` after bumping openai-codex."""
    assert unknown_model_template()["codex_version"] == _codex_version()


def test_context_window_changes_nothing_the_model_sees(tmp_path):
    plain = _request(tmp_path, "plain")
    windowed = _request(tmp_path, "windowed", context_window=1_048_576)
    # Instructions, tools, input, reasoning, everything but per-request ids.
    assert stable(windowed) == stable(plain)


def test_a_copied_catalog_entry_would_be_caught(tmp_path):
    """The comparison is sharp enough to see a catalog that is not the fallback copy."""
    plain = _request(tmp_path, "plain")
    other = _request(
        tmp_path,
        "other",
        context_window=1_048_576,
        # A catalog without the bundled models changes the subagent tool's description.
        codex_config={"model_catalog_json": str(_lone_entry_catalog(tmp_path))},
    )
    assert stable(other) != stable(plain)


def _lone_entry_catalog(tmp_path):
    import json

    entry = dict(unknown_model_template()["model"], slug="some-vendor/brand-new-model")
    path = tmp_path / "lone.json"
    path.write_text(json.dumps({"models": [entry]}))
    return path


@pytest.mark.parametrize("window", [1_048_576])
def test_catalog_is_rewritten_each_turn(tmp_path, window):
    """Codex reads the catalog at startup only, so every turn (resume included) writes it."""
    spec = AgentSpec(name="a", model=_MODEL, harness="codex", context_window=window)
    ctx = RunContext(
        spec=spec, prompt="go", job_dir=tmp_path / "job", session_id="sid",
        secrets={"OPENROUTER_API_KEY": "unused"},
    )
    ctx.workspace.mkdir(parents=True, exist_ok=True)
    first = CodexHarness().build_options(spec, ctx)
    catalog = first.codex_home / "harness-run-model-catalog.json"
    catalog.unlink()
    CodexHarness().build_options(spec, ctx)
    assert catalog.exists()
