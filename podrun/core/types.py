"""Shared data types. These are the contract between core, providers, stores
and the CLI -- change them deliberately.

All dataclasses are plain stdlib. Providers translate their API's shapes into
these at the boundary and nothing else in the tree sees a raw API dict except
through `Machine.raw`.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TAG_OWNER_KEY = "podrun:owner"      # INV-3
TAG_OWNER_VALUE = "podrun"
TAG_RUN_KEY = "podrun:run"
NAME_PREFIX = "podrun-"


class Phase(enum.Enum):
    """Provider-normalised machine state. Providers map their native status
    strings onto these; core only ever looks at Phase (INV-11)."""
    BOOTING = "booting"     # created, not yet usable
    READY = "ready"         # provider says running and has an endpoint
    FAILED = "failed"       # terminal-bad while we still wanted it (INV-8)
    GONE = "gone"           # terminated / not found


@dataclass(frozen=True)
class MachineReq:
    """What the job needs. Provider-neutral; `extra` is provider passthrough."""
    gpu: str                                 # provider's type id, verbatim
    gpu_count: int = 1
    regions: Tuple[str, ...] = ()            # preference order; empty = any
    image: Optional[str] = None
    disk_gb: int = 20
    volume_gb: int = 0
    volume_path: str = "/workspace"
    min_cuda: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Offer:
    """One concrete thing a provider could give us right now.

    `payload` is opaque to core and is exactly what that provider's `acquire`
    needs. Core sorts by `price_per_hour` (INV-9) and otherwise never looks
    inside.
    """
    provider: str
    gpu: str
    region: Optional[str]
    price_per_hour: Optional[float]          # USD; None = unknown, sorts last
    payload: Dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        loc = f" in {self.region}" if self.region else ""
        price = f" ${self.price_per_hour:.3f}/hr" if self.price_per_hour is not None else ""
        return f"{self.gpu}{loc}{price} ({self.provider})"


@dataclass
class Machine:
    provider: str
    id: str
    name: str
    status: str                              # provider-native, for display only
    region: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    price_per_hour: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    user: str


# ---------------------------------------------------------------- jobs


@dataclass(frozen=True)
class Input:
    """Something the instance needs before `run`.

    `ref` is store-specific: a local path for the ssh store, an `hf://` URI
    for the HF store. `dest` is relative to the data root on the instance.
    """
    ref: str
    dest: str
    excludes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Output:
    """Something to bring back after `run`.

    `src` is relative to the out root on the instance and may use template
    vars. `ref` is the store destination; the ssh store ignores it and lands
    files under the configured local output directory.
    """
    src: str
    ref: str = ""


@dataclass(frozen=True)
class Watchdog:
    max_lifetime_min: int = 720
    idle_timeout_min: int = 30


@dataclass
class JobSpec:
    """A loaded, validated, *un-rendered* job. See core/jobspec.py for the
    JSON shape and the template variable set (INV-13)."""
    name: str
    code_local: Path
    code_excludes: Tuple[str, ...]
    inputs: List[Input]
    outputs: List[Output]
    setup: str
    run: str
    verify: Optional[str]
    mode: str                                # "attached" | "detached"
    env: Dict[str, str] = field(default_factory=dict)
    vars: Dict[str, str] = field(default_factory=dict)
    checkpoint_every: Optional[int] = None
    watchdog: Watchdog = field(default_factory=Watchdog)
    machine: Optional[MachineReq] = None     # job may pin a machine; else config's
    source: str = ""                        # on-instance data preparation, after setup
    sink_manifest: Optional[str] = None     # SHA256SUMS path relative to out


@dataclass(frozen=True)
class Layout:
    """Where things live on the instance. Rendered into every script."""
    workdir: str        # user's code
    data: str           # staged inputs
    out: str            # outputs the job writes
    cache: str          # model weights etc, on the volume if there is one
    podrun: str         # our own package + heartbeat + status, under workdir


@dataclass
class RunRecord:
    """One entry in the local state file. Tracks both machines and runs so
    `orphans`, `status`, `resume`, `fetch` all read the same thing."""
    run_id: str
    provider: str
    machine_id: Optional[str]                # None between intent and acquire (INV-2)
    machine_name: str
    job: str
    mode: str
    created: float
    pid: int
    endpoint: Optional[Dict[str, Any]] = None
    store: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)
