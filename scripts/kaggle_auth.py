"""Kaggle authentication adapter for Qwen3.8-27B-akarui.

The repository secret is ``KAGGLE_TOKEN``. Kaggle's client tooling does not
all recognise that name, so this module translates it into the form the
supported clients expect:

* If ``KAGGLE_TOKEN`` parses as JSON with ``username``/``key`` fields, it is
  written to ``~/.kaggle/kaggle.json`` (mode 0600) and ``KAGGLE_USERNAME`` /
  ``KAGGLE_KEY`` are set in the process environment (legacy kaggle CLI).
* If ``KAGGLE_TOKEN`` holds a ``username:key`` pair, it is split into
  ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` (and also written to
  ``~/.kaggle/kaggle.json``).
* Otherwise a non-empty ``KAGGLE_TOKEN`` is treated as an API token and
  exposed as ``KAGGLE_API_TOKEN`` (kagglehub / current kaggle client).
* If ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` are already set in the
  environment, they are passed through unchanged.

The credential value is never printed, logged, or returned. Functions
return only a description of which mechanism was configured.

Cross-step persistence: a credential configured in one GitHub Actions
step does NOT survive into the next step — each step is a fresh process,
so ``os.environ`` writes are lost. When ``GITHUB_ENV`` is set (i.e. the
code is running inside a GitHub Actions step), the resolved credential
variables are also appended to that file, so every later step in the job
inherits them. Without this, a workflow that configures auth in one step
and calls the Kaggle CLI in a later step fails with "Authentication
required" even though the configure step passed. This was the cause of
the Check Akarui Training failures of 2026-11-25 (runs #7/#8).

No network calls are made at import time.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

KAGGLE_CONFIG_DIR = Path.home() / ".kaggle"
KAGGLE_JSON_PATH = KAGGLE_CONFIG_DIR / "kaggle.json"


def _write_kaggle_json(username: str, key: str) -> Path:
    """Write ``~/.kaggle/kaggle.json`` with mode 0600.

    Args:
        username: Kaggle username.
        key: Kaggle API key.

    Returns:
        The path written.
    """
    KAGGLE_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    KAGGLE_JSON_PATH.write_text(json.dumps({"username": username, "key": key}))
    os.chmod(KAGGLE_JSON_PATH, stat.S_IRUSR | stat.S_IWUSR)
    return KAGGLE_JSON_PATH


def _persist_to_github_env(pairs: dict[str, str]) -> None:
    """Append credential variables to ``$GITHUB_ENV`` (GitHub Actions).

    Each step in a workflow job is a fresh process, so ``os.environ``
    writes made here are lost when this step ends. Writing the resolved
    variables to the file named by ``GITHUB_ENV`` makes every later step
    in the job inherit them. No-op when ``GITHUB_ENV`` is unset (local
    runs, tests). Values are single-line credentials, so the plain
    ``KEY=value`` form is safe; a value containing a newline would need
    the heredoc form and is rejected rather than written half-broken.
    """
    path = os.environ.get("GITHUB_ENV")
    if not path:
        return
    lines = []
    for key, value in pairs.items():
        if "\n" in value or "\r" in value:
            raise RuntimeError(
                f"Refusing to persist {key} to GITHUB_ENV: value contains "
                "a newline."
            )
        lines.append(f"{key}={value}\n")
    with open(path, "a") as f:
        f.writelines(lines)


def configure_kaggle_auth() -> dict:
    """Configure Kaggle authentication from the environment.

    Reads ``KAGGLE_TOKEN`` (the repository secret) and translates it into
    the form Kaggle clients expect. Falls back to legacy
    ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` when those are already set.

    Besides setting the variables in this process, the resolved
    credentials are persisted to ``$GITHUB_ENV`` when running in GitHub
    Actions, so later steps in the same job (which run as fresh
    processes) inherit them. ``~/.kaggle/kaggle.json`` is also written
    whenever a username/key pair is resolved, so the file persists on
    the runner for any step that reads it directly.

    Returns:
        A dict describing the mechanism configured, e.g.
        ``{"method": "kaggle_json", "path": "~/.kaggle/kaggle.json"}``.
        The credential value is never included.

    Raises:
        RuntimeError: If no usable credential is available.
    """
    token = os.environ.get("KAGGLE_TOKEN", "").strip()
    if not token and not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        # Inside Kaggle notebooks, GitHub Secrets are absent; check Kaggle User Secrets.
        try:
            from kaggle_secrets import UserSecretsClient  # noqa: PLC0415

            client = UserSecretsClient()
            secret_token = (client.get_secret("KAGGLE_TOKEN") or "").strip()
            if secret_token:
                token = secret_token
            else:
                sec_user = (client.get_secret("KAGGLE_USERNAME") or "").strip()
                sec_key = (client.get_secret("KAGGLE_KEY") or "").strip()
                if sec_user and sec_key:
                    os.environ["KAGGLE_USERNAME"] = sec_user
                    os.environ["KAGGLE_KEY"] = sec_key
        except Exception:
            pass

    if token:
        parsed = None
        if token.startswith("{"):
            try:
                parsed = json.loads(token)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and parsed.get("username") and parsed.get("key"):
                username, key = str(parsed["username"]), str(parsed["key"])
                _write_kaggle_json(username, key)
                os.environ["KAGGLE_USERNAME"] = username
                os.environ["KAGGLE_KEY"] = key
                _persist_to_github_env(
                    {"KAGGLE_USERNAME": username, "KAGGLE_KEY": key}
                )
                return {"method": "kaggle_json", "path": str(KAGGLE_JSON_PATH)}
            # JSON-shaped but not a username/key pair: a bare token,
            # never a "username:key" pair (JSON itself contains colons).
            os.environ["KAGGLE_API_TOKEN"] = token
            _persist_to_github_env({"KAGGLE_API_TOKEN": token})
            return {"method": "api_token", "env_var": "KAGGLE_API_TOKEN"}
        if ":" in token:
            # "username:key" pair (the form kaggle_publisher.py also
            # accepts). Split on the first colon; both parts must be
            # non-empty, otherwise this is not a pair.
            username, key = token.split(":", 1)
            if username and key:
                _write_kaggle_json(username, key)
                os.environ["KAGGLE_USERNAME"] = username
                os.environ["KAGGLE_KEY"] = key
                _persist_to_github_env(
                    {"KAGGLE_USERNAME": username, "KAGGLE_KEY": key}
                )
                return {"method": "username_key", "path": str(KAGGLE_JSON_PATH)}
        os.environ["KAGGLE_API_TOKEN"] = token
        _persist_to_github_env({"KAGGLE_API_TOKEN": token})
        return {"method": "api_token", "env_var": "KAGGLE_API_TOKEN"}

    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        _persist_to_github_env(
            {
                "KAGGLE_USERNAME": os.environ["KAGGLE_USERNAME"],
                "KAGGLE_KEY": os.environ["KAGGLE_KEY"],
            }
        )
        return {"method": "legacy_env", "env_vars": ["KAGGLE_USERNAME", "KAGGLE_KEY"]}

    raise RuntimeError(
        "No Kaggle credential found. Set KAGGLE_TOKEN (repository secret), "
        "or KAGGLE_USERNAME and KAGGLE_KEY."
    )


def auth_status() -> dict:
    """Report which Kaggle auth mechanism is currently configured.

    Returns:
        A dict with the detected method, or ``{"method": "none"}``.
        No credential values are included.
    """
    if KAGGLE_JSON_PATH.exists():
        return {"method": "kaggle_json", "path": str(KAGGLE_JSON_PATH)}
    if os.environ.get("KAGGLE_API_TOKEN"):
        return {"method": "api_token", "env_var": "KAGGLE_API_TOKEN"}
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return {"method": "legacy_env", "env_vars": ["KAGGLE_USERNAME", "KAGGLE_KEY"]}
    return {"method": "none"}


if __name__ == "__main__":
    try:
        result = configure_kaggle_auth()
    except RuntimeError as exc:
        print(f"error: {exc}")
        raise SystemExit(1)
    print(f"Kaggle auth configured via {result['method']}")
