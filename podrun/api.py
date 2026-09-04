"""Thin client for the RunPod REST API v2.

Stdlib only (urllib) so this tool needs no install step and no virtualenv --
`python3 run.py` works against the system Python on macOS.

Endpoints and field names here were taken from the live OpenAPI document at
https://api.runpod.io/v2/openapi.json (spec version 2.0.0). Two facts from it
shape this whole tool, so they are worth stating up front:

  * `startSsh: true` provisions the account's registered SSH public keys into
    the pod. With no keys registered (`GET /v2/account/ssh-keys`) the flag
    does nothing and the pod is unreachable -- so we check first, before
    spending money on a pod we could not use.

  * A pod's `ssh.proxy` endpoint carries an *interactive shell only*. SCP,
    SFTP, rsync and port forwarding require `ssh.direct`, which exists only
    when `22/tcp` is published in `ports`. Since this tool's entire job is
    moving files, it always requests `22/tcp` and always uses `direct`.

Note also that REST API v1 (`rest.runpod.io/v1`) is deprecated and retires on
2026-11-15; this client targets v2 only.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

BASE_URL = "https://api.runpod.io/v2"
USER_AGENT = "podrun/0.1 (decimate embedding orchestrator)"

# Statuses from the spec's PodStatus enum.
STATUS_PROVISIONING = "PROVISIONING"
STATUS_STARTING = "STARTING"
STATUS_RUNNING = "RUNNING"
STATUS_EXITED = "EXITED"
STATUS_ERROR = "ERROR"
STATUS_TERMINATED = "TERMINATED"

TERMINAL_BAD = (STATUS_ERROR, STATUS_TERMINATED)


class RunPodError(RuntimeError):
    """An API call failed. Carries the status code and the server's message."""

    def __init__(self, status: int, message: str, body: Any = None):
        super().__init__(f"RunPod API {status}: {message}")
        self.status = status
        self.body = body


class RunPodClient:
    def __init__(self, api_key: str, base_url: str = BASE_URL, timeout: int = 60):
        if not api_key:
            raise RunPodError(0, "No API key. Set RUNPOD_API_KEY or put api_key in the config.")
        self._key = api_key
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    # ---------------------------------------------------------------- transport

    def _request(self, method: str, path: str, body: Optional[dict] = None,
                 params: Optional[dict] = None, attempts: int = 4) -> Any:
        url = self._base + path
        if params:
            flat: List[tuple] = []
            for k, v in params.items():
                if v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    flat.extend((k, str(i)) for i in v)
                else:
                    flat.append((k, str(v)))
            if flat:
                url += "?" + urllib.parse.urlencode(flat)

        payload = json.dumps(body).encode() if body is not None else None
        last_err: Optional[Exception] = None

        for attempt in range(attempts):
            req = urllib.request.Request(url, data=payload, method=method)
            req.add_header("Authorization", "Bearer " + self._key)
            req.add_header("Accept", "application/json")
            # api.runpod.io sits behind Cloudflare, which bans urllib's default
            # "Python-urllib/x.y" agent outright (HTTP 403, error 1010
            # browser_signature_banned) before the request ever reaches RunPod.
            # Any ordinary agent string is accepted, so identify ourselves.
            req.add_header("User-Agent", USER_AGENT)
            if payload is not None:
                req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    raw = resp.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as exc:
                raw = exc.read()
                try:
                    parsed = json.loads(raw)
                    msg = parsed.get("message") or parsed.get("error") or str(parsed)
                except Exception:
                    parsed, msg = None, (raw.decode("utf-8", "replace") or exc.reason)
                # 429 and 5xx are worth retrying; 4xx is our fault and is not.
                if exc.code == 429 or (500 <= exc.code < 600):
                    last_err = RunPodError(exc.code, msg, parsed)
                    if attempt < attempts - 1:
                        time.sleep(2 ** attempt)
                        continue
                raise RunPodError(exc.code, msg, parsed) from None
            except urllib.error.URLError as exc:
                last_err = RunPodError(0, f"network error: {exc.reason}")
                if attempt < attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
        raise last_err  # type: ignore[misc]

    # ---------------------------------------------------------------- account

    def ssh_keys(self) -> List[str]:
        """The account's registered SSH public keys.

        These are what `startSsh` installs into a pod. An empty list means any
        pod we create would be unreachable.
        """
        data = self._request("GET", "/v2/account/ssh-keys") or {}
        return data.get("keys", [])

    # ---------------------------------------------------------------- catalog

    def gpus(self, product: str = "POD", cloud: Optional[str] = None,
             include_availability: bool = True) -> List[dict]:
        params: Dict[str, Any] = {"product": product}
        if include_availability:
            params["include"] = "AVAILABILITY"
        if cloud:
            params["cloud"] = cloud
        data = self._request("GET", "/v2/catalog/gpus", params=params)
        if isinstance(data, dict):
            return data.get("data") or data.get("gpus") or []
        return data or []

    # ---------------------------------------------------------------- pods

    def create_pod(self, spec: dict) -> dict:
        return self._request("POST", "/v2/pods", body=spec)

    def get_pod(self, pod_id: str) -> dict:
        return self._request("GET", "/v2/pods/" + pod_id)

    def list_pods(self) -> List[dict]:
        data = self._request("GET", "/v2/pods")
        if isinstance(data, dict):
            return data.get("data") or data.get("pods") or []
        return data or []

    def terminate_pod(self, pod_id: str) -> None:
        """Permanently delete a pod. Irreversible: per the spec this destroys
        any `mounts.persistent` storage with it (a network volume is only
        detached)."""
        self._request("DELETE", "/v2/pods/" + pod_id)

    def pod_action(self, pod_id: str, action: str) -> Any:
        if action not in ("start", "stop", "restart", "terminate"):
            raise ValueError("invalid pod action: " + action)
        return self._request("POST", f"/v2/pods/{pod_id}/action", body={"action": action})


def direct_ssh(pod: dict) -> Optional[dict]:
    """The pod's `ssh.direct` endpoint, or None if it is not ready yet.

    Only `direct` supports file transfer; `proxy` is an interactive shell.
    Returns the dict with host/port/username/command.
    """
    ssh = (pod or {}).get("ssh") or {}
    return ssh.get("direct") or None
