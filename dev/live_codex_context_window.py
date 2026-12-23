"""Paid check that ``context_window`` really sets Codex's window for an OpenRouter model.

Runs one tiny ``codex exec`` turn with the overrides the harness builds, with and without
``context_window``, and reads the window Codex reports in its ``token_count`` events
(``info.model_context_window``, which is 95% of the configured window). Never run in CI::

    OPENROUTER_API_KEY=... .venv/bin/python dev/live_codex_context_window.py

``MODEL`` picks the model (default below) and ``WINDOW`` the window to ask for.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from harness_run import AgentSpec
from harness_run.harness._codex_catalog import codex_binary
from harness_run.harness.codex import CodexHarness
from harness_run.harness.context import RunContext

MODEL = os.environ.get("MODEL", "openrouter/deepseek/deepseek-v4-flash")
WINDOW = int(os.environ.get("WINDOW", "1048576"))


def reported_window(root: Path, **spec_kw) -> int | None:
    spec = AgentSpec(name="probe", model=MODEL, harness="codex", **spec_kw)
    ctx = RunContext(
        spec=spec, prompt="go", job_dir=root / "job", session_id="probe",
        secrets={"OPENROUTER_API_KEY": os.environ["OPENROUTER_API_KEY"]},
    )
    ctx.workspace.mkdir(parents=True, exist_ok=True)
    opts = CodexHarness().build_options(spec, ctx)
    cmd = [str(codex_binary()), "exec", "--skip-git-repo-check",
           "-c", f"model={json.dumps(opts.thread_args['model'])}"]
    for override in opts.codex_config.config_overrides:
        cmd += ["-c", override]
    cmd += ["-c", 'model_reasoning_effort="low"', "Reply with just: hi"]
    subprocess.run(
        cmd, cwd=ctx.workspace, env={**os.environ, **opts.codex_config.env},
        stdin=subprocess.DEVNULL, capture_output=True, timeout=300, check=False,
    )
    windows = set()
    for rollout in (opts.codex_home / "sessions").rglob("*.jsonl"):
        for line in rollout.read_text().splitlines():
            payload = json.loads(line).get("payload") or {}
            info = payload.get("info") if payload.get("type") == "token_count" else None
            if info and info.get("model_context_window"):
                windows.add(info["model_context_window"])
    return max(windows) if windows else None


def main() -> int:
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        default = reported_window(Path(tmp) / "default")
        windowed = reported_window(Path(tmp) / "windowed", context_window=WINDOW)
    expected = WINDOW * 95 // 100
    print(f"{MODEL}: default {default}, context_window={WINDOW} -> {windowed} "
          f"(expected {expected})")
    return 0 if windowed == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
