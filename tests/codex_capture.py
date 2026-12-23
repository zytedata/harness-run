"""Record the first Responses request the real codex binary sends, without a model.

A local HTTP server stands in for the provider: it stores the request body and answers with
an error, so ``codex exec`` gives up after one request. No credentials, no network.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

# Per-request ids and timestamps; everything else must match between two captures.
VOLATILE_KEYS = frozenset({"id", "create_time", "prompt_cache_key", "client_metadata"})


def _server(bodies: list[bytes]) -> http.server.HTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 — http.server's naming
            bodies.append(self.rfile.read(int(self.headers.get("content-length", 0))))
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"captured","type":"invalid_request_error"}}')

        def log_message(self, *args: Any) -> None:
            pass

    return http.server.HTTPServer(("127.0.0.1", 0), Handler)


def provider_overrides(base_url: str) -> list[str]:
    """A Responses provider at ``base_url`` that codex tries exactly once."""
    return [
        'model_provider="capture"',
        'model_providers.capture.name="capture"',
        f"model_providers.capture.base_url={json.dumps(base_url)}",
        'model_providers.capture.env_key="CAPTURE_API_KEY"',
        'model_providers.capture.wire_api="responses"',
        "model_providers.capture.request_max_retries=0",
        "model_providers.capture.stream_max_retries=0",
        'web_search="disabled"',
    ]


def capture_request(
    codex: Path,
    workdir: Path,
    model: str,
    overrides: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``codex exec`` once against the capture server; return the request body.

    Paths under ``workdir`` read ``<RUN>`` in the returned body.

    ``overrides`` replaces :func:`provider_overrides` when given; it may contain
    ``{base_url}``, which is filled in with the capture server's URL.
    """
    bodies: list[bytes] = []
    server = _server(bodies)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        args = (
            provider_overrides(base_url)
            if overrides is None
            else [o.replace("{base_url}", base_url) for o in overrides]
        )
        home = workdir / "codex_home"
        cwd = workdir / "cwd"
        home.mkdir(parents=True, exist_ok=True)
        cwd.mkdir(parents=True, exist_ok=True)
        cmd = [str(codex), "exec", "--skip-git-repo-check", "-c", f"model={json.dumps(model)}",
               "-c", 'model_reasoning_effort="low"']
        for override in args:
            cmd += ["-c", override]
        cmd.append("say hi")
        subprocess.run(
            cmd,
            cwd=cwd,
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(workdir),
                "CAPTURE_API_KEY": "unused",
                **(env or {}),
                "CODEX_HOME": str(home),
            },
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
    if not bodies:
        raise RuntimeError("codex sent no request to the capture server")
    # The run's own directory (cwd, skill paths under CODEX_HOME) differs between runs.
    return json.loads(bodies[0].replace(str(workdir).encode(), b"<RUN>"))


def stable(value: Any) -> Any:
    """``value`` without :data:`VOLATILE_KEYS`, at any depth."""
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value
