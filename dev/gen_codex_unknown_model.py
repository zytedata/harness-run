"""Regenerate ``harness_run/harness/codex_unknown_model.json`` for the pinned Codex.

Run after bumping ``openai-codex``, then run ``tests/test_codex_catalog.py``::

    .venv/bin/python dev/gen_codex_unknown_model.py

The template is Codex's fallback metadata for a model it has no catalog entry for
(``model_info_from_slug`` in ``codex-rs/models-manager/src/model_info.rs`` of the matching
``rust-vX.Y.Z`` tag of https://github.com/openai/codex, Apache-2.0). The binary does not print
that metadata, so the fields below are copied from the source: compare them with that function
when Codex changes, because the test only catches differences that reach the request. The base
instructions are taken from a request the binary really sends for an unknown model, so they are
already rendered the way Codex renders its own (without the ``update_plan`` sections).

Needs no credentials and makes no network calls: the request goes to a local server that records
it and answers with an error.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_run.harness._codex_catalog import TEMPLATE_PATH, codex_binary  # noqa: E402
from tests.codex_capture import capture_request  # noqa: E402

PROBE_SLUG = "harness-run/unknown-model-probe"


def fallback_model(instructions: str) -> dict:
    """``model_info_from_slug`` (codex 0.170.0) as catalog JSON, minus slug and windows."""
    return {
        "slug": PROBE_SLUG,
        "display_name": PROBE_SLUG,
        "description": None,
        "default_reasoning_level": None,
        "supported_reasoning_levels": [],
        "shell_type": "unified_exec",
        "visibility": "none",
        "supported_in_api": True,
        "priority": 99,
        "additional_speed_tiers": [],
        "service_tiers": [],
        "default_service_tier": None,
        "available_access_programs": None,
        "availability_nux": None,
        "upgrade": None,
        "base_instructions": instructions,
        "model_messages": {"instructions_template": instructions},
        "include_skills_usage_instructions": False,
        "include_plugin_usage_instructions": False,
        "include_apps_usage_instructions": False,
        "supports_reasoning_summary_parameter": True,
        "default_reasoning_summary": "auto",
        "support_verbosity": False,
        "default_verbosity": None,
        "apply_patch_tool_type": None,
        "web_search_tool_type": "text",
        "web_search_provider": None,
        "truncation_policy": {"mode": "bytes", "limit": 10_000},
        "supports_image_detail_original": False,
        "context_window": 272_000,
        "max_context_window": 272_000,
        "auto_compact_token_limit": None,
        "comp_hash": None,
        "effective_context_window_percent": 95,
        "experimental_supported_tools": [],
        "input_modalities": ["text", "image"],
        "supports_search_tool": False,
        "supports_experimental_context": False,
        "use_responses_lite": False,
        "supports_reasoning_effort_updates": False,
        "guardian": None,
        "node_repl_auto_review_required": False,
        "node_repl_disabled": False,
        "auto_review_model_override": None,
        "model_specialty": None,
        "tool_mode": None,
        "multi_agent_version": None,
        "multi_agent_reasoning_effort": None,
    }


def main() -> None:
    codex = codex_binary()
    version = subprocess.run(
        [str(codex), "--version"], capture_output=True, text=True, check=True
    ).stdout.split()[-1]
    with tempfile.TemporaryDirectory() as tmp:
        body = capture_request(codex, Path(tmp), PROBE_SLUG)
    first = body["input"][0]
    if first.get("role") != "developer":
        raise SystemExit(f"expected the base instructions first, got {first.get('role')!r}")
    instructions = first["content"][0]["text"]
    TEMPLATE_PATH.write_text(
        json.dumps(
            {"codex_version": version, "model": fallback_model(instructions)},
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {TEMPLATE_PATH.relative_to(ROOT)} for codex {version}")


if __name__ == "__main__":
    main()
