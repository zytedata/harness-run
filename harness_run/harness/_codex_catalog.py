"""A Codex model catalog that only changes the context window of an unknown model.

Codex caps ``model_context_window`` at the model's ``max_context_window``. For a slug it has
no catalog entry for (every ``openrouter/*`` model), its fallback metadata sets both windows
to 272k, so asking for more has no effect: the agent is compacted at about 258k tokens.

The way past the cap is a catalog entry for the slug (``model_catalog_json``). A catalog
REPLACES the bundled one, and an entry copied from another model changes what the model sees
(instructions, tools, tool output truncation). So the catalog written here is the binary's
own bundled catalog plus ONE entry: a copy of Codex's fallback metadata for unknown models
(:data:`TEMPLATE_PATH`), with only the slug and the two window fields changed. The request
Codex sends is then the same as without the catalog, apart from the window;
``tests/test_codex_catalog.py`` checks that against the pinned binary.

The fallback metadata lives in Codex's source (``model_info_from_slug`` in
``codex-rs/models-manager/src/model_info.rs``), not in anything the binary prints, so the
template is generated per Codex version by ``dev/gen_codex_unknown_model.py``. Its base
instructions are stored as Codex renders them: Codex removes its ``update_plan`` sections from
instructions it owns, but not from instructions a catalog supplies.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

TEMPLATE_PATH = Path(__file__).with_name("codex_unknown_model.json")
CATALOG_FILENAME = "harness-run-model-catalog.json"


def unknown_model_template() -> dict[str, Any]:
    """The template file: ``{"codex_version": ..., "model": <ModelInfo>}``."""
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


def codex_binary() -> Path:
    """The codex CLI the SDK runs: the one bundled by ``openai-codex``."""
    from codex_cli_bin import bundled_codex_path

    return Path(bundled_codex_path())


def bundled_catalog(codex_home: Path, codex_bin: Path | None = None) -> dict[str, Any]:
    """The binary's bundled catalog, as ``codex debug models --bundled`` prints it."""
    proc = subprocess.run(
        [str(codex_bin or codex_binary()), "debug", "models", "--bundled"],
        # Only what the CLI needs to start: no credentials ever reach this subprocess.
        env={"CODEX_HOME": str(codex_home), "PATH": "/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-500:]
        raise RuntimeError(f"codex debug models --bundled failed ({proc.returncode}): {tail}")
    catalog = json.loads(proc.stdout)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("models"), list):
        raise RuntimeError("codex debug models --bundled printed no model list")
    return catalog


def unknown_model_entry(slug: str, window: int) -> dict[str, Any]:
    """Codex's fallback metadata for ``slug``, with both windows set to ``window``."""
    entry = dict(unknown_model_template()["model"])
    entry["slug"] = slug
    entry["display_name"] = slug
    entry["context_window"] = window
    entry["max_context_window"] = window
    return entry


def write_model_catalog(
    codex_home: Path, slug: str, window: int, codex_bin: Path | None = None
) -> Path:
    """Write the bundled catalog plus ``slug``'s entry into ``codex_home``; return the path.

    Rewritten on every turn: Codex reads the catalog once at startup, so a resumed
    session gets it from the turn that resumes it.
    """
    catalog = bundled_catalog(codex_home, codex_bin)
    models = [m for m in catalog["models"] if m.get("slug") != slug]
    models.append(unknown_model_entry(slug, window))
    path = codex_home / CATALOG_FILENAME
    path.write_text(json.dumps({**catalog, "models": models}), encoding="utf-8")
    return path
