#!/usr/bin/env python3
"""Add one tenant app to harness-agent's SQLite database.

Usage:
    python3 scripts/add_app.py DB ID API_KEY BASE_URL MODEL [options]

Example:
    python3 scripts/add_app.py data/sessions.db local dev-api-key \\
        https://api.deepseek.com/v1 deepseek-chat --llm-api-key sk-... \\
        --model-window 131072 --max-output-tokens 8192

Only customer-chosen settings are stored in the `apps` table:

  id                  unique app id; namespaces sessions
  api_key             shared secret sent in authenticate _meta.apiKey
  llm_base_url        OpenAI-compatible base URL, without /chat/completions
  llm_model           model name passed to the provider
  llm_api_key         provider Bearer key (empty is allowed)
  system_prompt       NULL/empty means the built-in general-purpose prompt
  context_model_window       32768   model context window in tokens
  context_max_output_tokens   4096   tokens reserved for the reply

Budgets and limits are server-enforced constants, not app settings: LLM/tool
timeouts, tool iteration and concurrency caps, safety margin, retained turns,
compression thresholds and summary size. Unknown CLI options are rejected.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS apps (
    id TEXT PRIMARY KEY,
    api_key TEXT NOT NULL UNIQUE,
    llm_base_url TEXT NOT NULL,
    llm_model TEXT NOT NULL,
    llm_api_key TEXT NOT NULL,
    system_prompt TEXT,
    context_model_window INTEGER NOT NULL,
    context_max_output_tokens INTEGER NOT NULL
);
"""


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
    parser.add_argument("--llm-api-key", default="", help="Bearer token for the LLM provider")
    parser.add_argument("--system-prompt-file", type=Path, default=None)
    parser.add_argument("--model-window", type=int, default=32_768)
    parser.add_argument("--max-output-tokens", type=int, default=4_096)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.id or not args.api_key:
        raise SystemExit("id and API key must be non-empty")
    if not args.base_url.strip() or not args.model.strip():
        raise SystemExit("base URL and model must be non-empty")
    if args.model_window <= 0 or args.max_output_tokens <= 0:
        raise SystemExit("model window and max output tokens must be positive")
    if args.max_output_tokens >= args.model_window:
        raise SystemExit("max output tokens must be smaller than the model window")

    system_prompt = (
        args.system_prompt_file.read_text(encoding="utf-8")
        if args.system_prompt_file is not None
        else None
    )

    args.db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.db) as conn:
        conn.execute(SCHEMA)
        try:
            conn.execute(
                """INSERT INTO apps(id, api_key, llm_base_url, llm_model, llm_api_key,
                                    system_prompt, context_model_window, context_max_output_tokens)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    args.id,
                    args.api_key,
                    args.base_url,
                    args.model,
                    args.llm_api_key,
                    system_prompt,
                    args.model_window,
                    args.max_output_tokens,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise SystemExit(f"app id or API key already exists: {exc}") from exc

    print(f"added app '{args.id}' to {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
