"""RunPod provider (REST API v2).

Endpoints and field names were taken from the live OpenAPI document at
https://api.runpod.io/v2/openapi.json (spec version 2.0.0). Two facts from
it shape this provider:

  * `startSsh: true` provisions the account's registered SSH public keys into
    the pod. With no keys registered (`GET /v2/account/ssh-keys`) the flag
    does nothing and the pod is unreachable -- so `preflight` checks first,
    before spending money on a pod we could not use (INV-1).

  * A pod's `ssh.proxy` endpoint carries an *interactive shell only*. SCP,
    SFTP, rsync and port forwarding require `ssh.direct`, which exists only
    when `22/tcp` is published in `ports`. Since podrun's entire job is
    moving files, it always requests `22/tcp` and always uses `direct`.

RunPod has no tag field on pods. Tags are delivered as env vars
(`podrun:owner` -> `PODRUN_OWNER`, `podrun:run` -> `PODRUN_RUN`) which the
list endpoint returns, so INV-3 / INV-4 hold via env + name prefix.

REST API v1 (`rest.runpod.io/v1`) is deprecated and retires on 2026-11-15;
this provider targets v2 only.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..core.types import (NAME_PREFIX, TAG_OWNER_KEY, TAG_OWNER_VALUE,
                          TAG_RUN_KEY, Endpoint, Machine, MachineReq, Offer,
                          Phase)
from . import NoCapacity, ProviderError
from ._http import Http

# The spec's server is the bare host; every path below carries its own /v2
# prefix, verbatim from the OpenAPI document. (The old client used a /v2
# base *and* /v2 paths, doubling the prefix.)
BASE_URL = "https://api.runpod.io"
# Console-issued API keys carry this prefix; S3 keys and pasted junk do not.
RUNPOD_KEY_PREFIX = "rpa_"

# Statuses from the spec's PodStatus enum.
STATUS_PROVISIONING = "PROVISIONING"
STATUS_STARTING = "STARTING"
STATUS_RUNNING = "RUNNING"
STATUS_EXITED = "EXITED"
STATUS_ERROR = "ERROR"
STATUS_TERMINATED = "TERMINATED"

TERMINAL_BAD = (STATUS_ERROR, STATUS_TERMINATED)

# INV-8: ERROR is FAILED, TERMINATED/EXITED is GONE; anything unknown is
# treated as still booting so the session keeps polling rather than guessing.
_PHASES: Dict[str, Phase] = {
    STATUS_PROVISIONING: Phase.BOOTING,
    STATUS_STARTING: Phase.BOOTING,
    STATUS_RUNNING: Phase.READY,
    STATUS_ERROR: Phase.FAILED,
    STATUS_TERMINATED: Phase.GONE,
    STATUS_EXITED: Phase.GONE,
}

# A 4xx from POST /v2/pods whose message looks like this is "no stock", not
# "bad request", and the session should move to the next offer (INV-9).
_CAPACITY_RE = re.compile(r"capacity|availab|no gpu", re.IGNORECASE)


def _tag_env(tags: Dict[str, str]) -> Dict[str, str]:
    """`podrun:owner` -> `PODRUN_OWNER`. RunPod has no tag field; env is the
    only per-pod metadata the list endpoint returns (INV-3)."""
    return {k.replace("podrun:", "PODRUN_").upper(): v for k, v in tags.items()}


_ENV_OWNER = _tag_env({TAG_OWNER_KEY: ""}).popitem()[0]   # PODRUN_OWNER
_ENV_RUN = _tag_env({TAG_RUN_KEY: ""}).popitem()[0]       # PODRUN_RUN


def _env_tags(env: Dict[str, Any]) -> Dict[str, str]:
    """Inverse of `_tag_env` for the keys podrun owns, so `describe` and
    `list_owned` report the same tags `acquire` was given."""
    out: Dict[str, str] = {}
    if _ENV_OWNER in env:
        out[TAG_OWNER_KEY] = str(env[_ENV_OWNER])
    if _ENV_RUN in env:
        out[TAG_RUN_KEY] = str(env[_ENV_RUN])
    return out


def direct_ssh(pod: dict) -> Optional[dict]:
    """The pod's `ssh.direct` endpoint, or None if it is not ready yet.

    Only `direct` supports file transfer; `proxy` is an interactive shell.
    Returns the dict with host/port/username/command.
    """
    ssh = (pod or {}).get("ssh") or {}
    return ssh.get("direct") or None


def _unwrap_list(data: Any, *keys: str) -> List[dict]:
    """RunPod list endpoints have returned both a bare list and a wrapper."""
    if isinstance(data, dict):
        for k in keys:
            if data.get(k):
                return list(data[k])
        return []
    return list(data or [])


def _price_of(gpu: dict, cloud: str) -> Optional[float]:
    """Per the spec, catalog `price` is `{secure, community, serverless}` in
    USD/hr; pick the one for the cloud we will actually launch in."""
    price = gpu.get("price")
    if isinstance(price, dict):
        price = price.get(cloud.lower(), price.get("onDemand"))
    if isinstance(price, (int, float)) and not isinstance(price, bool):
        return float(price)
    return None


class RunPod:
    name = "runpod"

    def __init__(self, cfg: dict):
        api_key = cfg.get("api_key")
        if not api_key:
            raise ProviderError(0, "No API key. Set RUNPOD_API_KEY or put api_key in the config.")
        self.cfg = cfg
        self._api_key = str(api_key)
        self.cloud: str = str(cfg.get("cloud") or "SECURE")
        self.http = Http(cfg.get("base_url") or BASE_URL,
                         headers={"Authorization": "Bearer " + api_key})

    # ---------------------------------------------------------------- preflight

    def _key_shape_blockers(self) -> List[str]:
        """Catch a credential that is obviously not a RunPod API key.

        The prompt used to store a key echoes nothing, so a stale clipboard
        goes in silently and the only symptom is a bare `401 Invalid API key`
        that looks like the key was revoked. Saying what is actually in there
        -- without printing it -- costs one string check.
        """
        k = self._api_key
        if k.startswith(RUNPOD_KEY_PREFIX):
            return []
        hint = ""
        if " " in k or k.startswith("security "):
            hint = (" That looks like a shell command, not a key -- the store prompt "
                    "echoes nothing, so a stale clipboard goes in unnoticed.")
        elif len(k) == 64 and all(c in "0123456789abcdef" for c in k.lower()):
            hint = (" That looks like an S3 API key. Take the key from the console's "
                    "'API Keys' tab, not 'S3 API Keys'.")
        return [
            f"RUNPOD_API_KEY does not look like a RunPod API key: {len(k)} chars, "
            f"expected one starting {RUNPOD_KEY_PREFIX!r}.{hint}"
        ]

    def preflight(self) -> List[str]:
        # INV-1: a pod with no key installed bills but cannot be reached.
        shape = self._key_shape_blockers()
        if shape:
            return shape          # no point spending a round trip on this
        try:
            data = self.http.get("/v2/account/ssh-keys") or {}
        except ProviderError as err:
            return [str(err)]
        keys = data.get("keys", []) if isinstance(data, dict) else (data or [])
        if not keys:
            return ["No SSH public key registered on this RunPod account. "
                    "Register one in console -> Settings -> SSH Public Keys."]
        return []

    # ---------------------------------------------------------------- catalog

    def _gpus(self) -> List[dict]:
        data = self.http.get("/v2/catalog/gpus", params={"product": "POD", "include": "AVAILABILITY"})
        return _unwrap_list(data, "gpus", "data")   # spec: {"gpus": [...]}

    def catalog(self) -> List[dict]:
        out = []
        for g in self._gpus():
            # RunPod's catalog carries a placeholder "unknown" type with no
            # price and no VRAM. It is not launchable, so it is noise in a
            # table whose only purpose is choosing a machine.gpu value.
            if not g.get("id") or g.get("id") == "unknown":
                continue
            vram = g.get("memory")   # spec: integer GB
            out.append({
                "id": g.get("id"),
                "price_per_hour": _price_of(g, self.cloud),
                "gpus": 1,
                "vram_gb": vram if isinstance(vram, (int, float)) else None,
                "regions": [],
                "availability": g.get("availability"),
            })
        return out

    # ---------------------------------------------------------------- candidates

    def _spec(self, req: MachineReq) -> Dict[str, Any]:
        """The POST /v2/pods body, minus `name` (set at acquire).

        `22/tcp` and `startSsh` are not configurable: without both, the pod
        has no file transfer, which is this tool's whole purpose. They are
        applied *after* `req.extra` so passthrough cannot override them.
        """
        cfg = self.cfg
        image = req.image or cfg.get("image")
        if not image:
            raise ProviderError(0, "No image. Set `image` in the job's machine block or the runpod config.")

        spec: Dict[str, Any] = {
            "image": image,
            "gpu": {"id": req.gpu, "count": int(req.gpu_count or 1)},
            "cloud": self.cloud,
            "disk": int(req.disk_gb),
            "ports": list(cfg.get("ports") or []),
            "env": dict(cfg.get("env") or {}),
        }
        if req.volume_gb:
            spec["mounts"] = {"persistent": {"size": int(req.volume_gb), "path": req.volume_path}}
        # req.regions are RunPod data center ids; the config default applies
        # when the job does not care.
        dcs = list(req.regions) or list(cfg.get("data_center_ids") or [])
        if dcs:
            spec["dataCenterIds"] = dcs
        if req.min_cuda:
            spec["gpu"]["minCudaVersion"] = str(req.min_cuda)
        spec.update(req.extra or {})

        ports = set(spec.get("ports") or [])
        ports.add("22/tcp")
        spec["ports"] = sorted(ports)
        spec["startSsh"] = True
        return spec

    def candidates(self, req: MachineReq) -> List[Offer]:
        """RunPod places the pod for us, so there is exactly one offer: the
        requested GPU type at its catalog price. Availability from the
        catalog is advisory and never used to pre-filter -- `acquire` is the
        authoritative answer and reports NoCapacity (INV-9)."""
        spec = self._spec(req)
        price = None
        try:
            for g in self._gpus():
                if g.get("id") == req.gpu:
                    price = _price_of(g, self.cloud)
                    break
        except ProviderError:
            price = None  # price is informational; acquire decides
        return [Offer(provider=self.name, gpu=req.gpu, region=None,
                      price_per_hour=price, payload=spec)]

    # ---------------------------------------------------------------- lifecycle

    def acquire(self, offer: Offer, *, name: str, tags: Dict[str, str],
                env: Dict[str, str], user_data: Optional[str]) -> Machine:
        """POST /v2/pods.

        `tags` become env vars (INV-3; see `_tag_env`). `user_data` is
        ignored: RunPod has no cloud-init hook, and the session installs the
        watchdog over ssh anyway (INV-7), so nothing is lost.
        """
        body = dict(offer.payload)
        body["name"] = name
        merged: Dict[str, str] = dict(self.cfg.get("env") or {})
        merged.update(body.get("env") or {})
        merged.update(env or {})
        merged.update(_tag_env(tags))
        body["env"] = merged
        try:
            pod = self.http.post("/v2/pods", body=body)
        except ProviderError as exc:
            if 400 <= exc.status < 500 and _CAPACITY_RE.search(str(exc)):
                raise NoCapacity(exc.status, str(exc), exc.body) from None
            raise
        if not isinstance(pod, dict) or not pod.get("id"):
            raise ProviderError(0, f"create returned no pod id: {pod!r}")
        m = self._to_machine(pod)
        m.name = m.name or name
        m.status = m.status or STATUS_PROVISIONING
        m.tags = dict(tags)
        return m

    def _to_machine(self, pod: dict) -> Machine:
        return Machine(
            provider=self.name,
            id=str(pod.get("id")),
            name=pod.get("name") or "",
            status=pod.get("status") or "",
            region=pod.get("dataCenterId"),
            tags=_env_tags(pod.get("env") or {}),
            price_per_hour=float(pod["cost"]) if isinstance(pod.get("cost"), (int, float)) else None,
            raw=pod,
        )

    def describe(self, machine_id: str) -> Machine:
        pod = self.http.get("/v2/pods/" + machine_id)   # 404 -> NotFound
        return self._to_machine(pod or {})

    def phase(self, machine: Machine) -> Phase:
        # INV-8
        return _PHASES.get((machine.status or "").upper(), Phase.BOOTING)

    def endpoint(self, machine: Machine) -> Optional[Endpoint]:
        d = direct_ssh(machine.raw)
        if not d or not d.get("host") or not d.get("port"):
            return None
        return Endpoint(host=str(d["host"]), port=int(d["port"]), user=str(d.get("username") or "root"))

    def release(self, machine_id: str) -> None:
        """Permanently delete a pod. Irreversible: per the spec this destroys
        any `mounts.persistent` storage with it (a network volume is only
        detached). 404 raises NotFound, which core treats as done (INV-5)."""
        self.http.delete("/v2/pods/" + machine_id)

    def list_owned(self, tracked_ids: List[str]) -> List[Machine]:
        """Pods that look like ours and are still alive (INV-4).

        Matched by the tag env var, by name prefix, or by the local state
        file -- so a pod survives detection even if the state file was lost.
        Pods you created by hand are never matched.
        """
        tracked = set(tracked_ids)
        out: List[Machine] = []
        for pod in _unwrap_list(self.http.get("/v2/pods"), "data", "pods"):
            if pod.get("status") == STATUS_TERMINATED:
                continue
            env = pod.get("env") or {}
            name = pod.get("name") or ""
            if (env.get(_ENV_OWNER) == TAG_OWNER_VALUE
                    or name.startswith(NAME_PREFIX)
                    or pod.get("id") in tracked):
                out.append(self._to_machine(pod))
        return out
