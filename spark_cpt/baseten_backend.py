"""Baseten backend for BFCL v4: sandboxes, inference, and hosted web search.

The module is import-safe without the Baseten SDK installed; the client classes
raise a clear error only when used. Credentials come from ``BASETEN_API_KEY``.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any


def _require_sdk():
    try:
        import baseten  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Baseten SDK is not installed. Run `pip install baseten` and set BASETEN_API_KEY."
        ) from exc


@dataclass
class SandboxConfig:
    name: str = "bfcl-v4"
    image: str | None = None
    team: str | None = None
    timeout_s: int = 600


class BasetenSandbox:
    """Thin wrapper around Baseten Sandboxes for command execution and files."""

    def __init__(self, config: SandboxConfig | None = None):
        _require_sdk()
        from baseten.sandbox import SandboxClient

        self.config = config or SandboxConfig()
        self._client = SandboxClient(api_key=os.environ["BASETEN_API_KEY"])
        self._sandbox = None

    def start(self):
        kwargs = {"name": self.config.name, "create_if_not_exists": True}
        if self.config.image:
            kwargs["image"] = self.config.image
        self._sandbox = self._client.create(**kwargs)
        return self

    def exec(self, command: str, timeout_s: int | None = None) -> dict:
        from datetime import timedelta

        if self._sandbox is None:
            self.start()
        result = self._sandbox.process.exec(
            command=command,
            wait_for_completion=True,
            timeout=timedelta(seconds=timeout_s or self.config.timeout_s),
        )
        return {
            "stdout": getattr(result, "stdout", ""),
            "stderr": getattr(result, "stderr", ""),
            "exit_code": getattr(result, "exit_code", 0),
        }

    def write_file(self, path: str, content: str) -> None:
        if self._sandbox is None:
            self.start()
        self._sandbox.fs.write(path=path, content=content)

    def read_file(self, path: str) -> str:
        if self._sandbox is None:
            self.start()
        return self._sandbox.fs.read(path=path)

    def stop(self) -> None:
        if self._sandbox is not None:
            try:
                self._client.delete(name=self.config.name)
            finally:
                self._sandbox = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


class BasetenInference:
    """OpenAI-compatible chat client for a Baseten model endpoint."""

    def __init__(self, endpoint: str | None = None, model: str | None = None):
        self.endpoint = endpoint or os.environ.get("BASETEN_MODEL_ENDPOINT", "")
        self.model = model or os.environ.get("BASETEN_MODEL_NAME", "terminus")
        if not self.endpoint:
            raise RuntimeError("Set BASETEN_MODEL_ENDPOINT to the deployed model URL.")

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0, max_tokens: int = 4096) -> dict:
        import urllib.request

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        request = urllib.request.Request(
            self.endpoint.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ['BASETEN_API_KEY']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))


class BasetenWebSearch:
    """Hosted Tools web search wrapper.

    Baseten exposes hosted tools through the model serving path. When a direct
    search endpoint is configured, this class calls it; otherwise it raises so
    the harness can fall back to the official BFCL ``WebSearchAPI``.
    """

    def __init__(self, endpoint: str | None = None):
        self.endpoint = endpoint or os.environ.get("BASETEN_WEB_SEARCH_ENDPOINT", "")
        if not self.endpoint:
            raise RuntimeError(
                "Set BASETEN_WEB_SEARCH_ENDPOINT or use the official BFCL WebSearchAPI."
            )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        import urllib.request

        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps({"query": query, "top_k": top_k}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ['BASETEN_API_KEY']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body.get("results", body if isinstance(body, list) else [])


def wait_for_sandbox(sandbox: BasetenSandbox, timeout_s: int = 120) -> None:
    """Poll until the sandbox is deployed."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            sandbox.exec("true", timeout_s=10)
            return
        except Exception:
            time.sleep(2)
    raise TimeoutError("sandbox did not become ready")
