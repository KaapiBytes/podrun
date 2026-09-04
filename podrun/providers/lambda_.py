"""Lambda Cloud provider (Cloud API v1, OpenAPI spec v1.10.0).

Server https://cloud.lambda.ai with paths `/api/v1/...` verbatim from the
spec, Bearer auth. Every response body is wrapped as `{"data": ...}`; errors
as `{"error": {"code", "message", "suggestion"}}`.

Differences from RunPod that this module papers over:

  * Lambda places instances in named regions and tells us, per instance
    type, which regions have capacity right now. So `candidates` returns one
    offer per region and `acquire` targets a single region (INV-9 walks them).

  * Launch requires the *name* of an SSH key already registered on the
    account (`ssh_key_names`, exactly one). `preflight` verifies the
    configured name exists (INV-1).

  * Instances have real tags, so `podrun:owner` / `podrun:run` go straight
    into the launch body (INV-3, INV-4).

  * There is no env field. `env` is delivered as cloud-init `user_data`
    that writes `/etc/podrun.env` (root, 0600) on first boot. A caller-
    supplied shell script is written to `/etc/podrun-boot.sh` and run from
    `runcmd`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..core.types import (NAME_PREFIX, TAG_OWNER_KEY, TAG_OWNER_VALUE,
                          Endpoint, Machine, MachineReq, Offer, Phase)
from . import NoCapacity, NotFound, ProviderError
from ._http import Http

BASE_URL = "https://cloud.lambda.ai"

STATUS_BOOTING = "booting"
STATUS_ACTIVE = "active"
STATUS_UNHEALTHY = "unhealthy"
STATUS_PREEMPTED = "preempted"
STATUS_TERMINATING = "terminating"
STATUS_TERMINATED = "terminated"

# INV-8: unhealthy/preempted are FAILED (we still wanted it), terminating/
# terminated are GONE. Unknown statuses keep polling.
_PHASES: Dict[str, Phase] = {
    STATUS_BOOTING: Phase.BOOTING,
    STATUS_ACTIVE: Phase.READY,
    STATUS_UNHEALTHY: Phase.FAILED,
    STATUS_PREEMPTED: Phase.FAILED,
    STATUS_TERMINATING: Phase.GONE,
    STATUS_TERMINATED: Phase.GONE,
}

_DEAD = (STATUS_TERMINATING, STATUS_TERMINATED)

INSUFFICIENT_CAPACITY = "instance-operations/launch/insufficient-capacity"

# From the spec: tag keys match ^[a-z][a-z0-9-:]+$ (maxLength 55); values
# are free text, maxLength 128.
_TAG_KEY_RE = re.compile(r"^[a-z][a-z0-9\-:]+$")
_TAG_KEY_MAX = 55
_TAG_VALUE_MAX = 128
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ENV_FILE = "/etc/podrun.env"
BOOT_SCRIPT = "/etc/podrun-boot.sh"
SSH_USER = "ubuntu"
SSH_PORT = 22


# ---------------------------------------------------------------- helpers


def _data(resp: Any) -> Any:
    """Unwrap `{"data": ...}`."""
    if isinstance(resp, dict) and "data" in resp:
        return resp["data"]
    return resp


def _cents(v: Any) -> Optional[float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v / 100.0
    return None


def _normalise_tag_key(key: str) -> str:
    """Coerce a tag key into Lambda's grammar; podrun's own keys pass through
    unchanged. Raises if the result still does not fit."""
    k = re.sub(r"[^a-z0-9\-:]", "-", key.lower())[:_TAG_KEY_MAX]
    if not _TAG_KEY_RE.match(k):
        raise ProviderError(0, f"tag key {key!r} cannot be expressed as a Lambda tag "
                               f"(needs ^[a-z][a-z0-9-:]+$, <= {_TAG_KEY_MAX} chars)")
    return k


def _tag_value(key: str, value: Any) -> str:
    """Values are matched back verbatim by `list_owned`, so never truncate."""
    v = str(value)
    if len(v) > _TAG_VALUE_MAX:
        raise ProviderError(0, f"tag {key!r} value is {len(v)} chars; Lambda allows {_TAG_VALUE_MAX}")
    return v


def _shell_quote(value: str) -> str:
    """Always single-quoted so the file is trivially `source`-able."""
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _block(text: str, indent: str) -> str:
    """Indent `text` for a YAML literal block scalar (`|`). Blank lines stay
    blank; every other line gets the block indentation."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "\n".join((indent + ln) if ln.strip() else "" for ln in lines)


def _env_file_text(env: Dict[str, str]) -> str:
    lines: List[str] = []
    for k in sorted(env):
        v = env[k]
        if not _ENV_KEY_RE.match(k):
            raise ProviderError(0, f"env key {k!r} is not a valid shell identifier")
        if "\n" in str(v):
            raise ProviderError(0, f"env value for {k!r} contains a newline; cannot be written to {ENV_FILE}")
        lines.append(f"{k}={_shell_quote(str(v))}")
    if not lines:
        lines.append("# podrun: no env vars were set for this run")
    return "\n".join(lines) + "\n"


def build_user_data(env: Dict[str, str], user_data: Optional[str]) -> str:
    """cloud-config that writes /etc/podrun.env and optionally runs a script.

    A caller-supplied `#cloud-config` cannot be merged without a YAML parser
    (stdlib only), so only a shell script is accepted there.
    """
    if user_data and user_data.lstrip().startswith("#cloud-config"):
        raise ProviderError(0, "Lambda provider cannot merge a caller-supplied #cloud-config; "
                               "pass a shell script as user_data instead")

    out = [
        "#cloud-config",
        "write_files:",
        f"  - path: {ENV_FILE}",
        "    permissions: '0600'",
        # The ssh user is `ubuntu`, and the prelude sources this file as that
        # user, so root:root would be unreadable. `defer` makes cloud-init
        # write it in the final stage, after users-groups has created ubuntu.
        "    owner: ubuntu:ubuntu",
        "    defer: true",
        "    content: |",
        _block(_env_file_text(env), "      "),
    ]
    script = user_data.strip("\n") if user_data else ""
    if script.strip():
        # A YAML literal block takes its indentation from the first line, so
        # that line must not be indented deeper than the rest. A shebang at
        # column 0 guarantees it.
        first = script.split("\n", 1)[0]
        if first[:1] in (" ", "\t"):
            script = "#!/bin/bash\n" + script
        out += [
            f"  - path: {BOOT_SCRIPT}",
            "    permissions: '0755'",
            "    owner: root:root",
            "    content: |",
            _block(script + "\n", "      "),
            "runcmd:",
            f"  - [bash, {BOOT_SCRIPT}]",
        ]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- provider


class Lambda:
    name = "lambda"

    def __init__(self, cfg: dict):
        api_key = cfg.get("api_key")
        if not api_key:
            raise ProviderError(0, "No API key. Set LAMBDA_API_KEY or put api_key in the config.")
        if not cfg.get("ssh_key_name"):
            raise ProviderError(0, "Lambda needs `ssh_key_name`: the name of an SSH key "
                                   "registered on the account (console -> SSH keys).")
        self.cfg = cfg
        self.ssh_key_name: str = str(cfg["ssh_key_name"])
        self.http = Http(cfg.get("base_url") or BASE_URL,
                         headers={"Authorization": "Bearer " + api_key})

    # ---------------------------------------------------------------- preflight

    def preflight(self) -> List[str]:
        # INV-1: launch would either be rejected or produce an unreachable box.
        try:
            keys = _data(self.http.get("/api/v1/ssh-keys")) or []
        except ProviderError as err:
            return [str(err)]
        names = [k.get("name") for k in keys if isinstance(k, dict) and k.get("name")]
        if not names:
            return ["No SSH key registered on this Lambda account. "
                    "Add one in console -> SSH keys, then set ssh_key_name in the config."]
        if self.ssh_key_name not in names:
            return [f"ssh_key_name {self.ssh_key_name!r} is not registered on this Lambda account. "
                    f"Registered keys: {', '.join(sorted(names))}"]
        return []

    # ---------------------------------------------------------------- catalog

    def _instance_types(self) -> Dict[str, dict]:
        data = _data(self.http.get("/api/v1/instance-types")) or {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _regions(entry: dict) -> List[str]:
        return [r.get("name") for r in entry.get("regions_with_capacity_available") or []
                if isinstance(r, dict) and r.get("name")]

    def catalog(self) -> List[dict]:
        out = []
        for type_name, entry in self._instance_types().items():
            it = entry.get("instance_type") or {}
            specs = it.get("specs") or {}
            out.append({
                "id": it.get("name") or type_name,
                "price_per_hour": _cents(it.get("price_cents_per_hour")),
                "gpus": specs.get("gpus"),
                "vram_gb": None,
                "regions": self._regions(entry),
                "description": it.get("gpu_description"),
            })
        return out

    # ---------------------------------------------------------------- candidates

    def candidates(self, req: MachineReq) -> List[Offer]:
        """One offer per region with capacity. Lambda instance types encode
        the GPU count in the name (`gpu_8x_a100`), so `req.gpu_count` is not
        used here. Empty list when nothing is available anywhere."""
        types = self._instance_types()
        entry = types.get(req.gpu)
        if entry is None:
            raise ProviderError(0, f"unknown Lambda instance type {req.gpu!r}; "
                                   f"known: {', '.join(sorted(types)) or '(none)'}")
        it = entry.get("instance_type") or {}
        price = _cents(it.get("price_cents_per_hour"))
        available = self._regions(entry)

        if req.regions:
            wanted = [r for r in req.regions if r in available]   # preference order
        else:
            wanted = list(available)

        offers = [Offer(provider=self.name, gpu=req.gpu, region=r, price_per_hour=price,
                        payload={"region_name": r, "instance_type_name": req.gpu})
                  for r in wanted]
        # INV-9: ascending price, unknown last. One instance type has one
        # price, so this is a stable no-op that keeps the preference order.
        offers.sort(key=lambda o: (o.price_per_hour is None, o.price_per_hour or 0.0))
        return offers

    # ---------------------------------------------------------------- lifecycle

    def acquire(self, offer: Offer, *, name: str, tags: Dict[str, str],
                env: Dict[str, str], user_data: Optional[str]) -> Machine:
        """POST /instance-operations/launch, one instance."""
        body: Dict[str, Any] = {
            "region_name": offer.payload["region_name"],
            "instance_type_name": offer.payload["instance_type_name"],
            "ssh_key_names": [self.ssh_key_name],
            "name": name,
            # INV-3: real tags, straight into the list endpoint's output.
            "tags": [{"key": _normalise_tag_key(k), "value": _tag_value(k, v)} for k, v in tags.items()],
            "user_data": build_user_data(env or {}, user_data),
        }
        if self.cfg.get("file_system_names"):
            body["file_system_names"] = list(self.cfg["file_system_names"])
        image = self.cfg.get("image")
        if image:
            body["image"] = image

        try:
            resp = self.http.post("/api/v1/instance-operations/launch", body=body)
        except ProviderError as exc:
            err = exc.body.get("error") if isinstance(exc.body, dict) else None
            err = err if isinstance(err, dict) else {}
            if exc.status == 400 and err.get("code") == INSUFFICIENT_CAPACITY:
                raise NoCapacity(exc.status, err.get("message") or str(exc), exc.body) from None
            if exc.status == 400 and err:
                msg = str(err.get("message") or err.get("code") or exc)
                if err.get("suggestion"):
                    msg += f" ({err['suggestion']})"
                raise ProviderError(exc.status, msg, exc.body) from None
            raise

        data = _data(resp) or {}
        ids = data.get("instance_ids") if isinstance(data, dict) else None
        if not ids:
            raise ProviderError(0, f"launch returned no instance id: {resp!r}")
        return Machine(
            provider=self.name,
            id=str(ids[0]),
            name=name,
            status=STATUS_BOOTING,
            region=offer.region,
            tags=dict(tags),
            price_per_hour=offer.price_per_hour,
            raw=data,
        )

    def _to_machine(self, inst: dict) -> Machine:
        tags = {t["key"]: str(t.get("value", ""))
                for t in inst.get("tags") or []
                if isinstance(t, dict) and t.get("key")}
        region = (inst.get("region") or {}).get("name")
        it = inst.get("instance_type") or {}
        return Machine(
            provider=self.name,
            id=str(inst.get("id")),
            name=inst.get("name") or "",
            status=inst.get("status") or "",
            region=region,
            tags=tags,
            price_per_hour=_cents(it.get("price_cents_per_hour")),
            raw=inst,
        )

    def describe(self, machine_id: str) -> Machine:
        inst = _data(self.http.get("/api/v1/instances/" + machine_id))   # 404 -> NotFound
        if not isinstance(inst, dict) or not inst.get("id"):
            raise NotFound(404, f"instance {machine_id} not found", inst)
        return self._to_machine(inst)

    def phase(self, machine: Machine) -> Phase:
        # INV-8
        return _PHASES.get((machine.status or "").lower(), Phase.BOOTING)

    def endpoint(self, machine: Machine) -> Optional[Endpoint]:
        ip = (machine.raw or {}).get("ip")
        if not ip:
            return None
        return Endpoint(host=str(ip), port=SSH_PORT, user=SSH_USER)

    def release(self, machine_id: str) -> None:
        """POST /instance-operations/terminate. 404 raises NotFound (INV-5)."""
        self.http.post("/api/v1/instance-operations/terminate", body={"instance_ids": [machine_id]})

    def list_owned(self, tracked_ids: List[str]) -> List[Machine]:
        """Live instances matching the tag, the name prefix, or the local
        state file. Nothing else (INV-4)."""
        tracked = set(tracked_ids)
        out: List[Machine] = []
        for inst in _data(self.http.get("/api/v1/instances")) or []:
            if not isinstance(inst, dict):
                continue
            if (inst.get("status") or "").lower() in _DEAD:
                continue
            m = self._to_machine(inst)
            if (m.tags.get(TAG_OWNER_KEY) == TAG_OWNER_VALUE
                    or m.name.startswith(NAME_PREFIX)
                    or m.id in tracked):
                out.append(m)
        return out
