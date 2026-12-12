"""Headless calls to the locally installed agent CLIs, with schema-enforced JSON answers.

Each call runs in a fresh empty directory, with the CLI's tools switched off or sandboxed, without
the user's hooks and MCP servers where the CLI allows (claude, codex), and
with API-key variables removed from the environment so the CLI uses its own login.
Answers are cached on disk by a hash of (agent, prompt, schema), so a rerun costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

AGENTS = ["claude", "codex", "agy"]
# Codex runs without the user's config (its hooks can replace the final message), so the model is pinned here.
CODEX_MODEL, CODEX_EFFORT = "gpt-6-astra", "high"
# Settings this module pins, per agent. They are stored with each cached answer and checked on reuse.
SETTINGS = {"codex": {"model": CODEX_MODEL, "effort": CODEX_EFFORT}}
_KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


def _run(cmd: list[str], cwd: str, timeout: int) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in _KEY_VARS}
    return subprocess.run(
        cmd, cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )


def _call(agent: str, prompt: str, schema: dict, timeout: int) -> tuple[dict, str]:
    """One call. Returns (answer, model name as the CLI reports it)."""
    with tempfile.TemporaryDirectory(prefix="nss-agent-") as cwd:
        schema_path = Path(cwd) / "schema.json"
        schema_path.write_text(json.dumps(schema))
        if agent == "claude":
            p = _run(
                ["claude", "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(schema),
                 "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"],
                cwd, timeout,
            )
            if p.returncode:
                raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-400:]}")
            d = json.loads(p.stdout)
            if d.get("is_error") or "structured_output" not in d:
                raise RuntimeError(f"claude gave no structured output: {p.stdout[-400:]}")
            return d["structured_output"], "+".join(sorted(d.get("modelUsage", {}))) or "unknown"
        if agent == "codex":
            out_path = Path(cwd) / "answer.json"
            p = _run(
                ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "-m", CODEX_MODEL,
                 "-c", f'model_reasoning_effort="{CODEX_EFFORT}"', "--sandbox", "read-only",
                 "--output-schema", str(schema_path), "-o", str(out_path), prompt],
                cwd, timeout,
            )
            if p.returncode or not out_path.exists():
                raise RuntimeError(f"codex exited {p.returncode}: {(p.stderr or p.stdout)[-400:]}")
            m = re.search(r"^model: (\S+)", p.stdout + "\n" + p.stderr, re.M)
            return json.loads(out_path.read_text()), m.group(1) if m else "unknown"
        if agent == "agy":
            p = _run(
                ["agy", "-p", prompt, "--output-format", "json", "--json-schema", str(schema_path), "--sandbox"],
                cwd, timeout,
            )
            if p.returncode:
                raise RuntimeError(f"agy exited {p.returncode}: {p.stderr[-400:]}")
            d = json.loads(p.stdout)
            if d.get("status") != "SUCCESS" or "structured_output" not in d:
                raise RuntimeError(f"agy gave no structured output: {p.stdout[-400:]}")
            return d["structured_output"], d.get("model") or "agy default"
    raise ValueError(f"unknown agent {agent}")


def ask(agent: str, prompt: str, schema: dict, cache: Path, check=None, timeout: int = 600, tries: int = 3) -> dict:
    """Schema-shaped answer from one agent; `{"answer": ..., "model": ...}`. Cached under `cache`.

    `check(answer)` may return a complaint; such an answer is not cached and the call is retried.
    (A CLI's own hooks can replace its final message, so the schema alone is not enough.)
    """
    key = hashlib.sha1(json.dumps([agent, prompt, schema], sort_keys=True).encode()).hexdigest()[:16]
    path = cache / f"{agent}-{key}.json"
    settings = SETTINGS.get(agent, {})
    if path.exists():
        hit = json.loads(path.read_text())
        if hit.get("settings", {}) == settings:  # an answer made under other settings is not reused
            return hit
    last: Exception | None = None
    for _ in range(tries):
        try:
            answer, model = _call(agent, prompt, schema, timeout)
            complaint = check(answer) if check else None
            if complaint:
                raise RuntimeError(complaint)
            out = {"agent": agent, "model": model, "settings": settings, "answer": answer}
            cache.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=1))
            return out
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            last = e
    raise RuntimeError(f"{agent} failed {tries} times: {last}")
