# Changelog

All notable changes to `harness-run` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning is [SemVer](https://semver.org/)-style with the usual 0.x caveat:
**minor releases (0.X) may contain backwards-incompatible changes**; patch
releases (0.X.Y) do not. Every incompatible change is listed under a
**Backwards-incompatible** heading together with update notes describing how to
migrate.

Releases are git tags (`vX.Y.Z`) on `main`, published to [PyPI](https://pypi.org/project/harness-run/)
by `.github/workflows/publish.yml` through PyPI's Trusted Publishing; install a specific release with

```
pip install "harness-run==X.Y.Z"
```

Release checklist: update this file (move the `Unreleased` section into a new
version heading with the date), bump `version` in `pyproject.toml`, merge that
commit to `main` (PR), tag the merge commit `vX.Y.Z` and push the tag. The
publish workflow refuses a tag whose version differs from `pyproject.toml`; once
it has uploaded the release, create the GitHub Release for the tag with this
file's section as the notes.

The workflow needs no token: PyPI and TestPyPI trust `publish.yml` from this repository
running in the `pypi` and `testpypi` GitHub environments (Trusted Publishing, configured on
the PyPI side under the project's Publishing settings and on the GitHub side under Settings
→ Environments). To rehearse a release, run the workflow by hand from the Actions tab or with
`gh workflow run publish.yml`: it builds the checked-out version and uploads it to TestPyPI
only, where it can be checked with

```
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "harness-run==X.Y.Z"
```

TestPyPI never accepts the same version twice, so a second rehearsal needs a version bump.

## Unreleased

### Backwards-incompatible

- **OpenRouter models no longer get a built-in context window.** `pricing.OPENROUTER_CONTEXT_WINDOWS`
  is gone. It listed four models at 1,048,576 tokens, but only Claude Code used it: Codex caps
  `model_context_window` at 272k for a model it does not know, so on Codex those models were
  compacted at about 258k tokens all along. Every `openrouter/*` model now gets its harness's
  default unless the caller sets the new `context_window`. **Update:** to keep the 1M window
  for Kimi K3, GLM-5.3 or DeepSeek v4 on Claude Code, and to get it on Codex for the first time,
  set `context_window=1_048_576` on the spec, session or turn. ([#24])

### Added

- **`context_window` for `openrouter/` models, on both harnesses.** On `AgentSpec`,
  `SessionConfig` and `TurnConfig`. Claude Code gets it as `CLAUDE_CODE_MAX_CONTEXT_TOKENS`.
  Codex gets a model catalog entry that copies its own metadata for unknown models with only
  the window changed, so the instructions and tools the model sees stay the same (a test
  compares the request the pinned Codex binary sends with and without it). A
  `model_context_window` in `codex_config` now works the same way for these models. See
  [Context window](docs/openrouter.md#context-window). Takes effect on the engine, so a sandbox
  engine needs a redeploy. ([#24])

### Fixed

- **A sandbox whose worker died mid-turn ends the run within minutes, not an hour.** When an OOM
  kills the worker, the platform restarts its container, the sandbox answers again with a worker
  that knows no turn, and the client tailed the event mirror for up to an hour
  (`mirror_max_wait_s`) before giving up. Now a worker that answers without knowing the turn
  ends the run like a gone sandbox: the mirror gets `GONE_GRACE_S` (30 s) to show a result
  flushed just before, then the run ends with `sandbox_unreachable`, saying the worker
  restarted. A sandbox that only stops answering is asked again every minute while the mirror is
  tailed, and the run ends the same way once it turns out gone, restarted or done with the turn
  (its result never reached the mirror), or after ten minutes with neither an answer nor a new
  write to its event mirror (the worker's resource samples land every 20 s, so a proxy outage
  alone does not end a live turn). Client-side only: takes effect when the client is upgraded,
  no redeploy needed. ([#21])
- **`sandbox.deploy` builds a working image under a restrictive umask.** The build context kept
  the modes of the installed `harness_run` package and the umask of the deploying process, and
  the image's worker runs as a non-root user while root owns the copied files. Under umask 077
  (also inherited later through uv's cache, which keeps a wheel unpacked that way), the worker
  could not import itself. Every sandbox create then ran for many minutes and ended with
  *Error retrieving sandbox*. The build context is now world-readable (directories 0755,
  files 0644, or 0755 when executable), and the image tag covers file modes, so the first
  deploy after the upgrade builds a new image and cannot reuse a broken one with the same
  contents. Before the push, the deploy runs the new image once as its user and fails with
  the error when the worker cannot load. Every spec gets a new image tag with this release,
  so each engine's next deploy rebuilds once. Client-side: takes effect at the next deploy.
  ([#22])

[#21]: https://github.com/zytedata/harness-run/pull/21
[#22]: https://github.com/zytedata/harness-run/pull/22
[#24]: https://github.com/zytedata/harness-run/pull/24

## 0.5.0 — 2026-12-01

### Backwards-incompatible

- **`get_session()` on a sandbox engine accepts only ids `start_session()` issued.** Anything
  that is not a canonical UUID now raises `ValueError`. Update notes: none if you pass back the
  `session_id` of a session the library started; a hand-made id was never supported. ([#19])
- `harness_run.skills.provision()` returns a `StagedSkills` (`names`, `sources`) instead of
  the list of staged skill names, so the names come back as `.names`. A caller that iterated the
  return value (`for name in provision(...)`) reads `provision(...).names` now. ([#11])

[#11]: https://github.com/zytedata/harness-run/pull/11

### Added

- Skills can be resolved at session start instead of being baked into the sandbox image:
  `AgentSpec(skills_resolution="session")` bakes no skills, and every session's first turn resolves the
  effective sources (the spec's, or a `SessionConfig(skills=...)` override) on the worker, so a push to
  the skill repository changes what the next session runs with no redeploy; later turns of the session
  keep the first turn's resolution through the restored workspace. The default `"deploy"` keeps today's
  behaviour. `SkillSource.git(..., auth="SKILLS_TOKEN", auth_user=...)` names a per-invocation secret
  for a private skill repository, with the `RepoSource.auth` contract (the value comes from
  `run(secrets=...)`; a named secret a turn does not supply fails the turn), and the clone is discarded
  after staging so the token reaches neither the workspace nor the agent's environment. Every resolution
  records what each source resolved to, with the commit of a git source: `workspace_ready` gains
  `skill_sources`, the terminal result carries it as `RunResult.skill_sources` (also from
  `session.last_result` and `history()`), and `.harness-run-sources.json` next to the staged folders
  lets a restored workspace report it. A git `ref` may now be a commit id. ([#1])

- `AgentSpec.env` accepts `None` values, which remove the variable from the environment of the
  agent's shell commands, even when the host environment or a per-run secret sets it (Codex: shell
  environment policy `exclude`; Claude Code: a Bash tool wrapper). Useful to hide a variable, such as
  an API key, from the agent during an evaluation; it is not a security control, since the harness
  process still holds the value. ([#3])
- `Session.detach()` leaves a running turn to another process. The session's run ends at once, but
  the turn keeps running in its sandbox: the sandbox is not deleted and the token record stays, and a
  session re-attached by id (`engine.get_session`) adopts the turn on first access and deletes the
  sandbox at its result. Adopt it within about 35 minutes: nothing refreshes the turn's tokens until
  then, and once they expire the turn is lost while its sandbox bills until the platform TTL. For a
  process that has to stop while its turn runs, such as a worker shutting down whose job another
  worker takes over. Without it, a run ending in the process that started it still deletes the
  sandbox. Returns `False`, changing nothing, when there is no turn to leave (including while the
  turn is still being handed to a sandbox); `local` sessions always return `False`, since a local
  turn ends with its process. ([#5])
- Python 3.14 and 3.15 are supported and covered by CI. `requires-python` is unchanged (`>=3.12`);
  the new versions are now advertised in the package classifiers and run in the test matrix. This
  is the client-side range only — the sandbox engine image and the local `packages` venv still
  pin the engine contract's Python 3.12. ([#17])

[#1]: https://github.com/zytedata/harness-run/issues/1
[#3]: https://github.com/zytedata/harness-run/pull/3
[#5]: https://github.com/zytedata/harness-run/pull/5
[#17]: https://github.com/zytedata/harness-run/pull/17

### Changed

- **The sandbox worker no longer imports from its working directory.** The image started the
  worker with `python -m` in the workspace root, which the agent can write, so a module written
  there could be loaded by the worker. The image now starts it with `python -P`. Redeploy the
  engine to pick this up. ([#19])
- **The run's storage token no longer covers the session and turn config records.** The client
  writes `session-config/` and `turn-config/` with its own credentials and the worker never
  read them, so a turn can no longer change the config a re-attached session sends with its
  next turn. ([#19])
- **The Codex harness no longer gives the `OPENAI_API_KEY` to the CLI.** Codex keeps the key it
  is logged in with in `CODEX_HOME/auth.json`, which the agent's shell could read. Model calls
  now go through a local proxy the library runs for the turn: the key stays in the calling
  process and Codex is logged in with a random per-run token that is useless once the turn ends.
  The proxy serves only the endpoints Codex needs for a turn. A spec whose `codex_config` sets
  `openai_base_url` or `model_provider` is left alone and logs in with the key as before.
  Pass the key on every turn: a turn with no `OPENAI_API_KEY` now fails even when an earlier
  turn of the same session had one. See
  [Secrets and security](docs/secrets-and-security.md). ([#15])
- **The sandbox worker marks itself non-dumpable at startup.** The worker holds the secrets a
  turn does not give the agent, and the two run as the same user. The sandbox already refuses
  the agent's shell the worker's memory (it may inspect only its own descendants); the flag
  keeps that true without relying on the platform setting and also closes the worker's
  `/proc/<pid>/environ` and `maps`. `/health` reports the flag as `dumpable`. Takes effect on
  the next `deploy`. ([#15])
- **A turn gets the Vertex model token only when its model call goes to Vertex.** On a Vertex
  engine every turn used to be given the hourly model token and the Vertex environment,
  including turns on the `codex` harness and on `openrouter/` models, which never use them.
  The agent's shell could fetch that token and call Claude models on the project for up to an
  hour. Now the client mints and refreshes the token only for a turn whose effective harness and
  model call Claude through Vertex, and the worker drops one sent to any other turn. The worker
  half takes effect on the next `deploy`; the client half as soon as the client is upgraded. See
  [Secrets and security](docs/secrets-and-security.md). ([#18])
- The bundled harness CLIs move to their current releases: `openai-codex` 0.170.0 (codex-cli
  0.170.0) and `claude-agent-sdk` 0.2.184 (Claude Code 2.1.327), in the `local` extra, the dev
  group and the sandbox image's requirements. These versions know the models released through
  November 2026 (gpt-6.1-terra, gpt-6.2-sol, claude-fable-5-2), and the offline price table used
  to cost Codex turns when LiteLLM's dataset is unreachable now covers gpt-6.1-terra, gpt-6.1-sol
  and gpt-6.2-sol. ([#6], [#12])

[#6]: https://github.com/zytedata/harness-run/pull/6
[#12]: https://github.com/zytedata/harness-run/pull/12
[#15]: https://github.com/zytedata/harness-run/pull/15
[#18]: https://github.com/zytedata/harness-run/pull/18
[#19]: https://github.com/zytedata/harness-run/pull/19

### Fixed

- `harness-run-gcp-setup` sets up a project that has never used Agent Sandbox. Google creates
  the Agent Sandbox service agent lazily, so on such a project the read grant on the image repo
  failed with *Service account service-…@gcp-sa-vertex-sandbox… does not exist* once the retry
  window ran out. The tool now provisions the service agent first (Service Usage
  `generateServiceIdentity` for `aiplatform.googleapis.com`, what `gcloud beta services identity
  create` does), reported as its own row, `sandbox service agent`, a FIX item in `--check` while
  the grant is missing. Should the grant still fail, the error names the gcloud command to run,
  and a failing fix now ends the run with its message instead of a traceback. ([#8])
- The cost of a Codex turn counts OpenAI's long-context rates. OpenAI bills a model call whose
  input is above 272K tokens at higher rates for the whole call (on the GPT-6 models: 2x for
  input and cached input, 1.5x for output). Such a call was priced at the standard rates, so
  `cost_usd` came out low and `max_budget_usd` stopped the turn late. Each call of the turn is
  now priced by its own size, from LiteLLM's `*_above_272k_tokens` rates or, when its dataset is
  unreachable, from the offline price table (gpt-6.1-terra, gpt-6.1-sol, gpt-6.2-sol). This is
  a defensive fix: no run has been seen to make such a call. The CLI bump above made it possible:
  codex-cli 0.170.0 gives these three models a 500,000-token context window, where they ran
  with 272,000 on 0.159.2, below the threshold. A subagent thread's calls stay at the standard
  rates, because its usage is recovered as a total per thread, which does not say how large each
  call was. ([#13])

[#8]: https://github.com/zytedata/harness-run/pull/8
[#13]: https://github.com/zytedata/harness-run/pull/13

## 0.4.0 — 2026-09-23

First public release.

`harness-run` was developed at [Zyte](https://www.zyte.com) as an internal library
(`remote-agent-toolkit`, versions 0.1.0–0.3.1) and is released here under the Apache-2.0
license with a new name. It runs coding agents — Claude Code and Codex, with Anthropic, OpenAI,
Vertex AI and OpenRouter models — locally and in GCP Agent Sandbox through one API: declarative
`AgentSpec`s, multi-turn sessions with checkpoint/resume, streaming events, structured output,
skills, MCP servers, repository setup, per-run secrets and usage/cost reporting. The
[README](README.md) and [docs/](docs/) describe the release; the development history before it
is in the git log.
