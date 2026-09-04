"""Shared urllib JSON client for providers.

Ported from the old `RunPodClient._request` and made generic: JSON in, JSON
out, list-valued params expand to repeated keys, and 429 / 5xx / network
errors are retried with exponential backoff. Anything else is the caller's
fault and surfaces immediately as `ProviderError` (or `NotFound` for 404).

`_urlopen` and `_sleep` are module attributes so tests can swap them for
fakes without touching the network or the clock.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from . import NotFound, ProviderError

DEFAULT_USER_AGENT = "podrun/0.2"

# Injectable seams for tests.
_urlopen = urllib.request.urlopen
_sleep = time.sleep


def _error_message(parsed: Any) -> str:
    """Best-effort human message from a JSON error body.

    RunPod uses `{"message": ...}` or `{"error": "..."}`; Lambda uses
    `{"error": {"code", "message", "suggestion"}}`. The raw body is kept on
    the exception so a provider can inspect provider-specific fields.
    """
    if isinstance(parsed, dict):
        msg = parsed.get("message")
        if msg:
            return str(msg)
        err = parsed.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or err)
        if err:
            return str(err)
    return str(parsed)


def _make_error(status: int, message: str, body: Any) -> ProviderError:
    if status == 404:
        return NotFound(status, message, body)
    return ProviderError(status, message, body)


def request(method: str, url: str, *, headers: Dict[str, str],
            body: Optional[Any] = None, params: Optional[Dict[str, Any]] = None,
            timeout: int = 60, attempts: int = 4,
            sleep: Optional[Callable[[float], None]] = None) -> Any:
    """Perform one JSON request, retrying transient failures.

    Returns the parsed JSON body (None for an empty body). Raises
    `NotFound` on 404 and `ProviderError` on any other failure.
    """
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
    do_sleep = sleep or _sleep
    last_err: Optional[ProviderError] = None

    for attempt in range(attempts):
        req = urllib.request.Request(url, data=payload, method=method)
        for k, v in headers.items():
            req.add_header(k, v)
        if not req.has_header("Accept"):
            req.add_header("Accept", "application/json")
        # api.runpod.io sits behind Cloudflare, which bans urllib's default
        # "Python-urllib/x.y" agent outright (HTTP 403, error 1010
        # browser_signature_banned) before the request ever reaches RunPod.
        # Any ordinary agent string is accepted, so identify ourselves.
        if not req.has_header("User-agent"):
            req.add_header("User-Agent", DEFAULT_USER_AGENT)
        if payload is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with _urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                parsed = json.loads(raw)
                msg = _error_message(parsed)
            except Exception:
                parsed, msg = None, (raw.decode("utf-8", "replace") or str(exc.reason))
            # 429 and 5xx are worth retrying; 4xx is our fault and is not.
            if exc.code == 429 or (500 <= exc.code < 600):
                last_err = _make_error(exc.code, msg, parsed)
                if attempt < attempts - 1:
                    do_sleep(2 ** attempt)
                    continue
            raise _make_error(exc.code, msg, parsed) from None
        except urllib.error.URLError as exc:
            last_err = ProviderError(0, f"network error: {exc.reason}")
            if attempt < attempts - 1:
                do_sleep(2 ** attempt)
                continue
    assert last_err is not None
    raise last_err


class Http:
    """Base-URL + auth-header wrapper around `request`.

    `get`/`post`/`delete` return parsed JSON and raise `NotFound` on 404.
    """

    def __init__(self, base_url: str, headers: Optional[Dict[str, str]] = None,
                 ua: str = DEFAULT_USER_AGENT, timeout: int = 60, attempts: int = 4,
                 sleep: Optional[Callable[[float], None]] = None):
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers or {})
        self.headers["User-Agent"] = ua
        self.timeout = timeout
        self.attempts = attempts
        self.sleep = sleep

    def _call(self, method: str, path: str, body: Optional[Any] = None,
              params: Optional[Dict[str, Any]] = None) -> Any:
        url = self.base_url + (path if path.startswith("/") else "/" + path)
        return request(method, url, headers=self.headers, body=body, params=params,
                       timeout=self.timeout, attempts=self.attempts, sleep=self.sleep)

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        return self._call("GET", path, params=params)

    def post(self, path: str, body: Optional[Any] = None,
             params: Optional[Dict[str, Any]] = None) -> Any:
        return self._call("POST", path, body=body, params=params)

    def delete(self, path: str) -> Any:
        return self._call("DELETE", path)
