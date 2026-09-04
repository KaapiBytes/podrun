"""The ssh store: today's behaviour, unchanged (INV-17).

The laptop is the source of truth. Inputs are local paths uploaded over
ssh+tar with the size/mtime fingerprint skip; outputs are pulled back over
ssh with `download_files` while the machine is still alive. Nothing runs
on the instance for this store and no credential is involved beyond the
ssh key the session already has.

cfg: {"local_out": "~/somewhere"}  -- default landing dir for collect()
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Dict, List, Optional

from ..core.staging import dir_size, fingerprint, human
from ..core.transport import Remote
from ..core.types import Input, Layout, Output
from . import StoreError

FINGERPRINT_MARKER = ".podrun-fingerprint"


def _log(msg: str) -> None:
    print(msg, flush=True)


class SshStore:
    name = "ssh"

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        self.default_local_dir = Path(cfg.get("local_out", "~/podrun-out")).expanduser()

    # ---------------------------------------------------------------- stage

    def stage(self, remote: Remote, inputs: List[Input], layout: Layout, *, force: bool = False) -> None:
        """Upload each input's local path to `{layout.data}/{dest}`.

        Ported verbatim from the old `upload_data` (INV-17): refuse before
        any transfer if a local path is missing; skip the whole upload when
        the instance's marker matches the fingerprint; write the marker last.
        """
        if not inputs:
            _log("Uploading data  nothing to stage (job has no inputs)")
            return

        local_paths = [Path(i.ref).expanduser() for i in inputs]
        missing = [str(p) for p in local_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "these upload paths do not exist locally:\n  " + "\n  ".join(missing)
                + "\nFix `inputs[].ref` in the job spec, or build them first."
            )

        # upload_dir sends a directory's *contents*; the old code had the
        # same restriction (a file ref raised inside the transport). Say so
        # here, before the fingerprint round-trip, with a usable hint.
        files = [str(p) for p in local_paths if not p.is_dir()]
        if files:
            raise StoreError(
                "ssh store inputs must be directories (point `ref` at the parent "
                "directory and `dest` at where its contents should land):\n  "
                + "\n  ".join(files)
            )

        fp = fingerprint(local_paths)
        remote_data = layout.data
        marker = f"{remote_data}/{FINGERPRINT_MARKER}"

        if not force:
            have = remote.capture(f"cat {shlex.quote(marker)} 2>/dev/null || true").strip()
            if have == fp:
                _log(f"Uploading data  skipped -- instance already has this dataset (fingerprint {fp})")
                return

        total = 0
        for inp, p in zip(inputs, local_paths):
            total += dir_size(p, tuple(inp.excludes))
        _log(f"Uploading data  {len(inputs)} path(s), {human(total)} total")
        for inp, local in zip(inputs, local_paths):
            dest = f"{remote_data}/{inp.dest.strip('/')}"
            excludes = tuple(inp.excludes)
            note = f"  (excluding {', '.join(excludes)})" if excludes else ""
            _log(f"  {local}  ->  {dest}{note}")
            remote.upload_dir(local, dest, excludes=excludes)

        remote.run(
            f"mkdir -p {shlex.quote(remote_data)} && "
            f"printf '%s' {shlex.quote(fp)} > {shlex.quote(marker)}",
            stream=False,
        )

    # ---------------------------------------------------------------- instance side

    def setup_cmd(self) -> Optional[str]:
        return None

    def instance_env(self, run_id: str) -> Dict[str, str]:
        return {"PODRUN_STORE": "ssh"}

    def secret_env_keys(self) -> List[str]:
        return []

    def save_cmd(self, layout: Layout, outputs: List[Output], run_id: str) -> Optional[str]:
        return None  # the laptop collects over ssh instead

    # ---------------------------------------------------------------- collect

    def collect(self, remote: Optional[Remote], outputs: List[Output], layout: Layout,
                run_id: str, local_dir: Path) -> List[Path]:
        """Pull the named outputs from `layout.out` before release (INV-17).
        Named files, not the whole tree: the point of a run is a handful of
        parquet files, not the instance's scratch space."""
        if remote is None:
            raise StoreError("the ssh store needs a live machine to collect outputs from "
                             "(the machine was released before collect?)")
        local_dir = Path(local_dir).expanduser()
        names = [o.src for o in outputs]
        _log(f"Downloading     {len(names)} file(s) -> {local_dir}")
        for n in names:
            _log(f"  {n}")
        remote.download_files(layout.out, names, local_dir)
        return [local_dir / n for n in names]

