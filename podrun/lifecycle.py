"""Pod lifecycle: create, wait until usable, always clean up.

The organising concern here is not correctness, it is billing. A pod bills
for as long as it exists, so every failure path must still reach a terminate.
Two mechanisms cover that:

  * `PodSession` is a context manager whose __exit__ terminates unless the
    caller explicitly asked to keep the pod.

  * Before creating anything, the pod id is written to a state file on disk.
    If this process is SIGKILLed between create and terminate -- the one case
    a context manager cannot cover -- `podrun orphans` finds the pod from
    that file and from the account's pod list, and can kill it.

Every pod this tool creates is tagged with an env var (`PODRUN_TAG`) and a
name prefix, so orphan detection never touches a pod you made by hand.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .api import (STATUS_RUNNING, TERMINAL_BAD, RunPodClient, RunPodError,
                  direct_ssh)
from .remote import Remote

STATE_DIR = Path.home() / ".cache" / "podrun"
STATE_FILE = STATE_DIR / "active-pods.json"
TAG_ENV = "PODRUN_TAG"
TAG_VALUE = "decimate-embed"
NAME_PREFIX = "podrun-decimate-"


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- state file


def _read_state() -> List[dict]:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return []


def _write_state(rows: List[dict]) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(rows, indent=2))
    except OSError:
        pass  # never let bookkeeping break the run


def record_pod(pod_id: str, name: str) -> None:
    rows = [r for r in _read_state() if r.get("id") != pod_id]
    rows.append({"id": pod_id, "name": name, "created": time.time(), "pid": os.getpid()})
    _write_state(rows)


def forget_pod(pod_id: str) -> None:
    _write_state([r for r in _read_state() if r.get("id") != pod_id])


def tracked_pod_ids() -> List[str]:
    return [r["id"] for r in _read_state() if r.get("id")]


# ---------------------------------------------------------------- spec


def build_spec(cfg: dict) -> dict:
    """Turn the config into a POST /v2/pods body.

    `22/tcp` and `startSsh` are not configurable: without both, the pod has no
    file transfer, which is this tool's whole purpose.
    """
    pod = cfg.get("pod", {})
    name = pod.get("name") or (NAME_PREFIX + time.strftime("%Y%m%d-%H%M%S"))

    ports = set(pod.get("ports") or [])
    ports.add("22/tcp")

    env = dict(pod.get("env") or {})
    env[TAG_ENV] = TAG_VALUE

    spec: Dict[str, Any] = {
        "name": name,
        "image": pod["image"],
        "gpu": {"id": pod["gpu_type_id"], "count": int(pod.get("gpu_count", 1))},
        "cloud": pod.get("cloud", "SECURE"),
        "disk": int(pod.get("container_disk_gb", 20)),
        "ports": sorted(ports),
        "env": env,
        "startSsh": True,
    }
    volume_gb = int(pod.get("volume_gb", 0) or 0)
    if volume_gb:
        spec["mounts"] = {"persistent": {"size": volume_gb, "path": pod.get("volume_path", "/workspace")}}
    if pod.get("data_center_ids"):
        spec["dataCenterIds"] = list(pod["data_center_ids"])
    if pod.get("min_cuda_version"):
        spec["gpu"]["minCudaVersion"] = str(pod["min_cuda_version"])
    return spec


# ---------------------------------------------------------------- waiting


def wait_for_ssh(client: RunPodClient, pod_id: str, timeout: int = 900,
                 poll: int = 6, on_update: Optional[Callable[[str], None]] = None) -> dict:
    """Block until the pod is RUNNING and has a direct SSH endpoint.

    Returns that endpoint (host / port / username / command). The caller pairs
    it with the configured identity file to build a `Remote`, then calls
    `wait_for_sshd`, because the two readiness signals land at different
    times: status goes RUNNING before `ssh.direct` is populated, and
    `ssh.direct` is populated before sshd inside the container is listening.
    """
    deadline = time.time() + timeout
    last_status = None
    endpoint = None

    while time.time() < deadline:
        pod = client.get_pod(pod_id)
        status = pod.get("status")
        if status != last_status:
            (on_update or _log)(f"  pod status: {status}")
            last_status = status
        if status in TERMINAL_BAD:
            raise RunPodError(0, f"pod entered {status} before it was usable")
        if status == STATUS_RUNNING:
            endpoint = direct_ssh(pod)
            if endpoint:
                break
        time.sleep(poll)

    if not endpoint:
        raise RunPodError(
            0,
            "timed out waiting for a direct SSH endpoint. The pod reached "
            f"{last_status}, but ssh.direct never appeared -- that usually means "
            "22/tcp was not published, or no public port was assigned.",
        )

    return endpoint


def wait_for_sshd(remote: Remote, timeout: int = 300, poll: int = 5,
                  on_update: Optional[Callable[[str], None]] = None) -> None:
    """Poll until sshd accepts our key."""
    deadline = time.time() + timeout
    announced = False
    while time.time() < deadline:
        if remote.probe():
            return
        if not announced:
            (on_update or _log)("  waiting for sshd to accept connections...")
            announced = True
        time.sleep(poll)
    raise RunPodError(
        0,
        "the pod is running and exposes SSH, but the connection was refused or "
        "rejected. Most often the account has no registered SSH key matching "
        "your local private key -- check `podrun keys` and your config's "
        "ssh_identity.",
    )


# ---------------------------------------------------------------- session


class PodSession:
    """Owns a pod for the duration of a `with` block.

    On exit the pod is terminated unless `keep_alive` was set, *including*
    when the body raised. That is deliberate: an exception mid-job is exactly
    when a pod is most likely to be forgotten and left billing.
    """

    def __init__(self, client: RunPodClient, spec: dict, keep_alive: bool = False):
        self.client = client
        self.spec = spec
        self.keep_alive = keep_alive
        self.pod_id: Optional[str] = None
        self.pod: Optional[dict] = None

    def __enter__(self) -> "PodSession":
        _log(f"Creating pod {self.spec['name']} ({self.spec['gpu']['id']}, {self.spec['cloud']})...")
        pod = self.client.create_pod(self.spec)
        self.pod = pod
        self.pod_id = pod.get("id")
        if not self.pod_id:
            raise RunPodError(0, f"create returned no pod id: {pod}")
        record_pod(self.pod_id, self.spec["name"])
        _log(f"  pod id: {self.pod_id}")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self.pod_id:
            return False
        if self.keep_alive:
            _log("")
            _log(f"!! Pod {self.pod_id} left RUNNING (--keep-alive) and is still billing.")
            _log(f"   Terminate it with: python3 run.py kill {self.pod_id}")
            return False
        self.terminate()
        return False  # never swallow the exception

    def terminate(self) -> None:
        if not self.pod_id:
            return
        _log(f"Terminating pod {self.pod_id}...")
        for attempt in range(4):
            try:
                self.client.terminate_pod(self.pod_id)
                forget_pod(self.pod_id)
                _log("  terminated.")
                return
            except RunPodError as exc:
                if exc.status == 404:  # already gone
                    forget_pod(self.pod_id)
                    _log("  already gone.")
                    return
                if attempt == 3:
                    _log("")
                    _log(f"!! COULD NOT TERMINATE POD {self.pod_id}: {exc}")
                    _log("!! It may still be billing. Terminate it in the RunPod console,")
                    _log(f"!! or retry with: python3 run.py kill {self.pod_id}")
                    return
                time.sleep(2 ** attempt)


# ---------------------------------------------------------------- orphans


def find_orphans(client: RunPodClient) -> List[dict]:
    """Pods that look like ours and are still alive.

    Matched by the tag env var this tool sets, by name prefix, or by the local
    state file -- so a pod survives detection even if the state file was lost.
    Pods you created by hand are never matched.
    """
    tracked = set(tracked_pod_ids())
    out = []
    for pod in client.list_pods():
        if pod.get("status") in ("TERMINATED",):
            continue
        env = pod.get("env") or {}
        name = pod.get("name") or ""
        if env.get(TAG_ENV) == TAG_VALUE or name.startswith(NAME_PREFIX) or pod.get("id") in tracked:
            out.append(pod)
    return out
