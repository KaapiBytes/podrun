"""Store protocol and registry.

A store moves inputs onto the instance and outputs off it. Two shapes:

  * `ssh`  -- today's behaviour. Laptop is the source of truth; inputs go up
              over ssh+tar with the fingerprint skip, outputs come back the
              same way before release (INV-17).
  * `hf`   -- Hugging Face. Inputs are pulled *by the instance* from a dataset
              repo at a pinned revision; outputs/checkpoints are pushed by the
              instance to a bucket. The laptop pulls final artifacts over
              plain HTTPS.

The store hands the instance shell commands or env, never Python objects,
so the laptop stays stdlib-only and the instance can use whatever client it
likes.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Protocol, runtime_checkable

from ..core.transport import Remote
from ..core.types import Input, Layout, Output


class StoreError(RuntimeError):
    pass


def verify_sink_manifest(manifest: Path, files: List[Path]) -> None:
    """Check every declared payload at its destination, reading large arrays in chunks."""
    pending = set(files) - {manifest}
    try:
        for line in manifest.read_text().splitlines():
            entry = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
            if not entry:
                raise StoreError(f"invalid SHA-256 entry in {manifest}: {line!r}")
            relative = Path(entry[2])
            path = manifest.parent / relative
            if relative.is_absolute() or ".." in relative.parts or path not in pending:
                raise StoreError(f"unexpected or duplicate sink in {manifest}: {relative}")
            digest = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != entry[1]:
                raise StoreError(f"SHA-256 mismatch for downloaded sink: {path}")
            pending.remove(path)
    except (OSError, UnicodeError) as exc:
        raise StoreError(f"could not verify sinks using {manifest}: {exc}") from exc
    if pending:
        raise StoreError(f"missing checksum for sink: {min(pending)}")


@runtime_checkable
class Store(Protocol):
    name: str

    def stage(self, remote: Remote, inputs: List[Input], layout: Layout, *, force: bool = False) -> None:
        """Get every input onto the instance under `layout.data`. Must be
        idempotent and cheap on a second call (fingerprint or revision
        skip)."""
        ...

    def setup_cmd(self) -> Optional[str]:
        """Bash to run on the instance before anything else (e.g. install
        the hf CLI). None if nothing is needed."""
        ...

    def instance_env(self, run_id: str) -> Dict[str, str]:
        """Non-secret env the instance-side client needs (PODRUN_STORE,
        bucket name, prefix). Secrets are NOT returned here -- see
        `secret_env_keys`."""
        ...

    def secret_env_keys(self) -> List[str]:
        """Laptop env var names whose values must be forwarded to the
        instance via the provider's env mechanism (INV-15). E.g. ["HF_TOKEN"]."""
        ...

    def save_cmd(self, layout: Layout, outputs: List[Output], run_id: str) -> Optional[str]:
        """Bash the instance runs after `run` to push outputs. None means the
        laptop will `collect()` over ssh instead."""
        ...

    def collect(self, remote: Optional[Remote], outputs: List[Output], layout: Layout,
                run_id: str, local_dir: Path) -> List[Path]:
        """Bring outputs to the laptop. For `ssh` this needs a live Remote;
        for `hf` it does not (the machine may already be released)."""
        ...


_REGISTRY: Dict[str, str] = {
    "ssh": "podrun.stores.ssh:SshStore",
    "hf": "podrun.stores.hf:HfStore",
}


def get_store(name: str, cfg: dict) -> Store:
    try:
        target = _REGISTRY[name]
    except KeyError:
        raise StoreError(f"unknown store {name!r}; known: {', '.join(sorted(_REGISTRY))}")
    mod_name, cls_name = target.split(":")
    import importlib
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls(cfg)
