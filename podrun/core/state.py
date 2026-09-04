"""Local state file: the on-disk record of every machine podrun may be paying for.

`~/.cache/podrun/state.json` (override with env `PODRUN_STATE_FILE`) holds a
JSON list of `RunRecord` dicts. It is written *before* a provider is asked to
create anything (INV-2), so a SIGKILL between create and terminate -- the one
case a context manager cannot cover -- still leaves a findable record for
`podrun orphans`.

Nothing here ever raises on I/O: bookkeeping must not break a run. A state
file that cannot be read is treated as empty; one that cannot be written is
silently skipped. The provider-side tag (INV-3) is the second line of defence
for exactly that case.
"""

from __future__ import annotations

import dataclasses
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .types import Endpoint, RunRecord

_DEFAULT_STATE_FILE = Path.home() / ".cache" / "podrun" / "state.json"
_ENV_OVERRIDE = "PODRUN_STATE_FILE"


def state_file() -> Path:
    """Resolved at call time so tests can point it at a temp path."""
    override = os.environ.get(_ENV_OVERRIDE)
    return Path(override).expanduser() if override else _DEFAULT_STATE_FILE


# ---------------------------------------------------------------- raw I/O


def _read_rows() -> List[Dict[str, Any]]:
    try:
        data = json.loads(state_file().read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [r for r in data if isinstance(r, dict) and r.get("run_id")]


def _write_rows(rows: List[Dict[str, Any]]) -> None:
    path = state_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename so a crash mid-write cannot leave a truncated file
        # that `_read_rows` would then read as empty and lose every record.
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(rows, indent=2))
        os.replace(tmp, path)
    except OSError:
        pass  # never let bookkeeping break the run


def _from_row(row: Dict[str, Any]) -> Optional[RunRecord]:
    fields = {f.name for f in dataclasses.fields(RunRecord)}
    known = {k: v for k, v in row.items() if k in fields}
    try:
        return RunRecord(**known)
    except TypeError:
        return None  # row from an older/newer schema; skip rather than crash


def _to_row(rec: RunRecord) -> Dict[str, Any]:
    return dataclasses.asdict(rec)


# ---------------------------------------------------------------- public API


def record_intent(rec: RunRecord) -> None:
    """Upsert by run_id. Called BEFORE `Provider.acquire()` (INV-2) so the
    record exists with `machine_id=None` while the provider is creating the
    machine. Never raises."""
    rows = [r for r in _read_rows() if r.get("run_id") != rec.run_id]
    rows.append(_to_row(rec))
    _write_rows(rows)


def update(run_id: str, **fields: Any) -> None:
    """Merge `fields` into the record for `run_id`. No-op if unknown."""
    rows = _read_rows()
    changed = False
    for row in rows:
        if row.get("run_id") == run_id:
            row.update(fields)
            changed = True
    if changed:
        _write_rows(rows)


def set_machine(run_id: str, machine_id: str, machine_name: Optional[str] = None) -> None:
    """Write the machine id the moment `acquire()` returns (INV-2)."""
    fields: Dict[str, Any] = {"machine_id": machine_id}
    if machine_name:
        fields["machine_name"] = machine_name
    update(run_id, **fields)


def set_endpoint(run_id: str, endpoint: Endpoint) -> None:
    update(run_id, endpoint=dataclasses.asdict(endpoint))


def get_run(run_id: str) -> Optional[RunRecord]:
    for row in _read_rows():
        if row.get("run_id") == run_id:
            return _from_row(row)
    return None


def list_runs() -> List[RunRecord]:
    out: List[RunRecord] = []
    for row in _read_rows():
        rec = _from_row(row)
        if rec is not None:
            out.append(rec)
    return out


def forget_run(run_id: str) -> None:
    _write_rows([r for r in _read_rows() if r.get("run_id") != run_id])


def forget_machine(machine_id: str) -> None:
    """Drop every record pointing at `machine_id` (after a confirmed release)."""
    _write_rows([r for r in _read_rows() if r.get("machine_id") != machine_id])


def tracked_machine_ids() -> List[str]:
    """Machine ids we believe may exist. Feeds `Provider.list_owned` (INV-4)."""
    return [r["machine_id"] for r in _read_rows() if r.get("machine_id")]


def new_run_id(job_name: str) -> str:
    """`<job>-<YYYYmmdd>-<HHMMSS>-<4 hex>`, e.g. `embed-20260904-131500-a1b2`.

    The job name is squashed to [a-z0-9-] so the id is safe as a machine name
    suffix and a filename on every provider.
    """
    safe = "".join(c if c.isalnum() or c == "-" else "-" for c in job_name.lower()).strip("-") or "job"
    return f"{safe}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
