#!/usr/bin/env python3
"""Add one tenant app to harness-agent's SQLite database.

Usage:
    python3 scripts/add_app.py DB ID API_KEY BASE_URL MODEL [options]

Example:
    python3 scripts/add_app.py data/sessions.db local dev-api-key \
        https://api.deepseek.com/v1 deepseek-chat --llm-api-key sk-... \
        --context-json '{"modelWindow":131072,"maxOutputTokens":8192}'

The config stored in the `apps.config` column uses the same camelCase field
names as the wire format. `apiKey` is the auth secret sent in
`authenticate._meta.apiKey`; `llm.apiKey` is the provider Bearer key.
Omitted fields use server defaults:

  llm.timeoutSecs             120   overall LLM deadline (seconds)
  toolTimeoutSecs             120   per tool call deadline (seconds)
  maxToolIterations            32   LLM/tool round-trips per turn
  maxConcurrentToolCalls        4   simultaneous tool calls per app
  maxToolIterations > 0, maxConcurrentToolCalls > 0
  context.modelWindow       32768   model context window in tokens
  context.maxOutputTokens    4096   reserved for the reply
  context.safetyMarginTokens  512   headroom below the window
  context.tokenBudget        null   explicit soft history budget
  context.maxTurns             64   retained user turns
  context.compressAtRatio     0.8   compress when history reaches this fraction
  context.compressAtTokens    null   absolute compression trigger
  context.summaryTargetRatio  0.6   target fill after compression
  context.summaryMaxTokens   1024   generated summary cap
  context.tokenizer      cl100k_base  cl100k_base|o200k_base|p50k_base|r50k_base
  systemPrompt        built-in general-purpose agent prompt (bash only)

`--context-json` is merged into the context object; `--extra-json` is merged
into the top-level app object. Unknown keys are rejected by the server at load
time, so typos fail loudly at startup / next authenticate.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS apps (
    id TEXT PRIMARY KEY,
    api_key TEXT NOT NULL UNIQUE,
    config TEXT NOT NULL
);
"""


def merge_context(config: dict, raw: str | None) -> None:
    if raw is None:
        return
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--context-json must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit("--context-json must be a JSON object")
    config.setdefault("context", {}).update(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("db", type=Path, help="path to the server's SQLite file")
    parser.add_argument("id", help="unique app id; namespaces sessions")
    parser.add_argument("api_key", help="shared secret sent in authenticate _meta.apiKey")
    parser.add_argument("base_url", help="OpenAI-compatible base URL, without /chat/completions")
    parser.add_argument("model", help="model name passed to the provider")
    parser.add_argument("--llm-api-key", default=None, help="Bearer token for the LLM provider")
    parser.add_argument("--context-json", default=None, help="JSON object merged into context")
    parser.add_argument("--extra-json", default=None, help="JSON object merged into the app config")
    parser.add_argument("--system-prompt-file", type=Path, default=None)
    return parser.parse_args()


def merge(target: dict, raw: str | None, label: str) -> None:
    if raw is None:
        return
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{label} must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{label} must be a JSON object")
    target.update(value)


def main() -> int:
    args = parse_args()
    if not args.id or not args.api_key:
        raise SystemExit("id and API key must be non-empty")

    llm = {
        "baseUrl": args.base_url,
        "model": args.model,
    }
    if args.llm_api_key is not None:
        llm["apiKey"] = args.llm_api_key

    config: dict = {"id": args.id, "apiKey": args.api_key, "llm": llm}
    if args.system_prompt_file is not None:
        config["systemPrompt"] = args.system_prompt_file.read_text(encoding="utf-8")
    merge_context(config, args.context_json)
    merge(config, args.extra_json, "--extra-json")

    args.db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.db) as conn:
        conn.execute(SCHEMA)
        try:
            conn.execute(
                "INSERT INTO apps(id, api_key, config) VALUES (?, ?, ?)",
                (args.id, args.api_key, json.dumps(config, ensure_ascii=False)),
            )
        except sqlite3.IntegrityError as exc:
            raise SystemExit(f"app id or API key already exists: {exc}") from exc

    print(f"added app '{args.id}' to {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
