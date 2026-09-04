"""Provider protocol and registry.

A provider is the only thing in podrun that knows how to talk to a cloud. It
turns `MachineReq` into `Offer`s, `Offer`s into `Machine`s, and `Machine`s
into `Endpoint`s -- and nothing else. Session logic, retries, tagging policy
and money safety live in core and are the same for every provider.

Implementations: `runpod.py`, `lambda_.py`. Each is stdlib-only.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, runtime_checkable

from ..core.types import Endpoint, Machine, MachineReq, Offer, Phase


class ProviderError(RuntimeError):
    """An API call failed. `status` is the HTTP code, 0 for network/logic."""

    def __init__(self, status: int, message: str, body=None):
        super().__init__(f"{message}" if status == 0 else f"API {status}: {message}")
        self.status = status
        self.body = body


class NoCapacity(ProviderError):
    """This offer cannot be fulfilled right now. Core moves to the next one (INV-9)."""


class NotFound(ProviderError):
    """The machine does not exist. `release()` treats this as success (INV-5)."""


@runtime_checkable
class Provider(Protocol):
    name: str

    def preflight(self) -> List[str]:
        """Blockers that would make a machine unusable or unreachable.
        Non-empty => nothing is created (INV-1). Examples: no SSH key on the
        account, configured key name does not exist."""
        ...

    def candidates(self, req: MachineReq) -> List[Offer]:
        """Everything that could satisfy `req` right now, cheapest first
        (INV-9). Empty list means nothing is available; the caller reports
        that, it does not retry."""
        ...

    def acquire(self, offer: Offer, *, name: str, tags: Dict[str, str],
                env: Dict[str, str], user_data: Optional[str]) -> Machine:
        """Create the machine. Must apply `tags` such that `list_owned` can
        find it (INV-3) and must deliver `env` to the instance so that
        `/etc/podrun.env` or the process environment carries it. Raises
        NoCapacity if the offer evaporated; anything else is fatal."""
        ...

    def describe(self, machine_id: str) -> Machine:
        """Fresh state. Raises NotFound if it is gone."""
        ...

    def phase(self, machine: Machine) -> Phase:
        """Normalise `machine.status` (INV-8)."""
        ...

    def endpoint(self, machine: Machine) -> Optional[Endpoint]:
        """SSH endpoint, or None until the provider has one. READY phase does
        not imply non-None here (RunPod publishes ssh.direct after RUNNING)."""
        ...

    def release(self, machine_id: str) -> None:
        """Terminate. NotFound is success. Do not retry here -- core does (INV-5)."""
        ...

    def list_owned(self, tracked_ids: List[str]) -> List[Machine]:
        """Live machines matching the podrun tag, the name prefix, or
        `tracked_ids`. Nothing else (INV-4)."""
        ...

    def catalog(self) -> List[dict]:
        """Human-facing GPU list for the `gpus` command: dicts with at least
        `id`, `price_per_hour`, `gpus`, `vram_gb` (may be None), `regions`."""
        ...


_REGISTRY: Dict[str, str] = {
    "runpod": "podrun.providers.runpod:RunPod",
    "lambda": "podrun.providers.lambda_:Lambda",
}


def get_provider(name: str, cfg: dict) -> Provider:
    """Instantiate by name. `cfg` is the provider's own block from config.json
    plus `api_key`. Import is lazy so an unused provider costs nothing."""
    try:
        target = _REGISTRY[name]
    except KeyError:
        raise ProviderError(0, f"unknown provider {name!r}; known: {', '.join(sorted(_REGISTRY))}")
    mod_name, cls_name = target.split(":")
    import importlib
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(cfg)


def provider_names() -> List[str]:
    return sorted(_REGISTRY)
