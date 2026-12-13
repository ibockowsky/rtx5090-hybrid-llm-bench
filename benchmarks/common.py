"""Shared HTTP, llama.cpp router lifecycle, VRAM probing, and parsing helpers."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:9931"
DEFAULT_SEED = 42
DEFAULT_TIMEOUT_SECONDS = 300
LOAD_TIMEOUT_SECONDS = 240
POLL_INTERVAL_SECONDS = 0.5
REPO_ROOT = Path(__file__).resolve().parent.parent


class BenchmarkError(Exception):
    """Expected benchmark runtime or HTTP error."""


def normalize_url(url: str) -> str:
    cleaned = url.rstrip("/")
    return cleaned[:-3] if cleaned.endswith("/v1") else cleaned


def http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as err:
        raise BenchmarkError(f"{method} {base_url}{path} failed: {err}") from err


def list_models(base_url: str) -> list[dict[str, Any]]:
    for path in ("/models", "/v1/models"):
        try:
            payload = http_json(base_url, path, timeout=30)
            models = payload.get("data", [])
            if isinstance(models, list):
                return models
        except BenchmarkError:
            continue
    raise BenchmarkError(f"Could not list models from {base_url}/models or {base_url}/v1/models")


def unload_all(base_url: str) -> None:
    try:
        models = list_models(base_url)
    except BenchmarkError:
        return
    loaded = [m["id"] for m in models if isinstance(m.get("status"), dict) and m["status"].get("value") in ("loaded", "sleeping")]
    if not loaded:
        return
    for model_id in loaded:
        try:
            http_json(base_url, "/models/unload", method="POST", body={"model": model_id}, timeout=60)
        except BenchmarkError:
            return
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        current = list_models(base_url)
        if all((m.get("status") or {}).get("value") == "unloaded" for m in current if m["id"] in loaded):
            return
        time.sleep(POLL_INTERVAL_SECONDS)


def load_model(base_url: str, model_id: str) -> float:
    models = list_models(base_url)
    entry = next((m for m in models if m.get("id") == model_id), None)
    # Non-router OpenAI servers (Basalt, vLLM, SGLang) expose active models without a router status object
    if entry is not None and not isinstance(entry.get("status"), dict):
        return 0.0
    t0 = time.monotonic()
    try:
        http_json(base_url, "/models/load", method="POST", body={"model": model_id}, timeout=60)
    except BenchmarkError:
        if entry is not None:
            return 0.0
        raise
    deadline = time.monotonic() + LOAD_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        current = list_models(base_url)
        state = next(((m.get("status") or {}).get("value") for m in current if m["id"] == model_id), None)
        if state == "loaded":
            return round(time.monotonic() - t0, 1)
        if state == "unloaded":
            raise BenchmarkError(f"Model failed to load: {model_id}")
        time.sleep(POLL_INTERVAL_SECONDS)
    raise BenchmarkError(f"Timed out loading model: {model_id}")


def query_vram_mib(vram_cmd: str | None) -> tuple[int | None, int | None]:
    if not vram_cmd:
        return None, None
    try:
        proc = subprocess.run(vram_cmd, shell=True, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            return None, None
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])
    except (subprocess.SubprocessError, OSError):
        return None, None
    return None, None


def detect_hardware_label(base_url: str, explicit_label: str | None = None) -> str:
    if explicit_label:
        return explicit_label
    build = "llama.cpp"
    try:
        props = http_json(base_url, "/props", timeout=10)
        raw_build = str(props.get("build_info") or "").split("-")[0].strip()
        if raw_build:
            build = f"llama.cpp {raw_build}"
    except BenchmarkError:
        pass
    return f"{platform.system()} ({platform.machine()}) · {build}"


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def mtp_acceptance_pct(timings: dict[str, Any]) -> float:
    draft_n = timings.get("draft_n") or 0
    draft_acc = timings.get("draft_n_accepted") or 0
    return round((draft_acc / draft_n * 100.0) if draft_n else 0.0, 1)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
