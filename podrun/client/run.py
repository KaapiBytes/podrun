"""Instance-side `Run`: heartbeat, status, checkpoints, and the store sink.

Everything that touches the store is best-effort (INV-19): a failed push or
pull is logged to stderr with a `[podrun]` prefix and swallowed. The training
loop must not die because the Hub had a bad minute.

Checkpoints are written payload-first, `latest` pointer last (INV-18), so a
reader following `latest` never sees a half-copied checkpoint.

This module is stdlib-only. The `hf` CLI is invoked via subprocess when the
store is an HF bucket; it is never imported.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Union

DEFAULT_ENV_FILE = "/etc/podrun.env"
_TMP_PREFIX = ".tmp-"
_STEP_RE = re.compile(r"^step-(\d+)$")


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

def load_env(path: Union[str, Path] = DEFAULT_ENV_FILE) -> Dict[str, str]:
    """Process environment, supplemented by `path` for keys the process does
    not already have. The process env always wins. Values in the file are
    shell-quoted (cloud-init writes `KEY='value'`), so they are unquoted with
    shlex. A missing or unreadable file just yields `os.environ`."""
    env: Dict[str, str] = dict(os.environ)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return env
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, _, raw_value = line.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue  # process env wins
        try:
            parts = shlex.split(raw_value, posix=True)
        except ValueError:  # unbalanced quotes: take it literally
            parts = [raw_value.strip()]
        env[key] = " ".join(parts)
    return env


# --------------------------------------------------------------------------
# Sinks
# --------------------------------------------------------------------------

class Sink(Protocol):
    """Where run artifacts go so they outlive the machine.

    `rel` is a path relative to the run's prefix in the store, e.g.
    `status.json`, `ckpt/step-500`, `ckpt/latest`, `out`.

    `pull(rel, local)`: if `local` already exists as a directory the remote
    object is a directory tree and is synced into it; otherwise the remote
    object is a single file and is copied to `local`. `Run` pre-creates the
    directory when it pulls a checkpoint tree.

    Sinks raise on failure; `Run` is what swallows (INV-19).
    """

    def push(self, local: Path, rel: str) -> None: ...

    def pull(self, rel: str, local: Path) -> None: ...


class NullSink:
    """The ssh store: everything stays on the box and the laptop pulls it
    over ssh before release (INV-17). Push and pull are no-ops."""

    def push(self, local: Path, rel: str) -> None:
        return None

    def pull(self, rel: str, local: Path) -> None:
        return None


class HfBucketSink:
    """An HF bucket via the `hf` CLI (`hf buckets sync` for directories,
    `hf buckets cp` for single files). Subprocess errors propagate; `Run`
    catches them."""

    def __init__(self, bucket: str, prefix: str = "", token: Optional[str] = None):
        self.bucket = bucket.strip("/")
        self.prefix = prefix.strip("/")
        self.token = token

    def _uri(self, rel: str) -> str:
        parts = [p for p in (self.prefix, rel.strip("/")) if p]
        return f"hf://buckets/{self.bucket}/" + "/".join(parts)

    def _run(self, args: List[str]) -> None:
        env = dict(os.environ)
        if self.token:
            env["HF_TOKEN"] = self.token
        subprocess.run(["hf", "buckets"] + args, check=True, env=env)

    def push(self, local: Path, rel: str) -> None:
        local = Path(local)
        verb = "sync" if local.is_dir() else "cp"
        self._run([verb, str(local), self._uri(rel)])

    def pull(self, rel: str, local: Path) -> None:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        verb = "sync" if local.is_dir() else "cp"
        self._run([verb, self._uri(rel), str(local)])


def sink_from_env(env: Dict[str, str]) -> Sink:
    """Pick a sink from PODRUN_STORE. Anything unusable degrades to NullSink
    with a warning rather than failing construction."""
    store = (env.get("PODRUN_STORE") or "ssh").strip().lower()
    if store == "ssh":
        return NullSink()
    if store == "hf":
        bucket = env.get("PODRUN_HF_BUCKET") or ""
        if not bucket:
            _warn("PODRUN_STORE=hf but PODRUN_HF_BUCKET is unset; artifacts stay on the box")
            return NullSink()
        prefix = env.get("PODRUN_HF_PREFIX") or f"podrun/{env.get('PODRUN_RUN_ID') or 'local'}"
        return HfBucketSink(bucket, prefix, token=env.get("HF_TOKEN") or None)
    _warn(f"unknown PODRUN_STORE={store!r}; artifacts stay on the box")
    return NullSink()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _warn(msg: str) -> None:
    try:
        print(f"[podrun] warning: {msg}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 -- even a closed stderr must not raise
        pass


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a tmp file in the same directory then os.replace, so the
    destination is either the old content or the new content, never a
    partial write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(_TMP_PREFIX + path.name)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

class Run:
    """Handle on the current run from inside user code.

    Construction never raises for environmental reasons: with no PODRUN_*
    variables at all it becomes a local run under `./.podrun` with a
    NullSink, so a script that imports podrun.client also works on a laptop.
    """

    def __init__(self, env: Optional[Dict[str, str]] = None, sink: Optional[Sink] = None):
        self.env: Dict[str, str] = dict(env) if env is not None else load_env()
        e = self.env

        self.run_id: str = e.get("PODRUN_RUN_ID") or "local"
        self.workdir: Path = Path(e.get("PODRUN_WORKDIR") or os.getcwd())
        self.data_dir: Path = Path(e.get("PODRUN_DATA") or (self.workdir / "data"))
        self.out_dir: Path = Path(e.get("PODRUN_OUT") or (self.workdir / "out"))
        self.cache_dir: Path = Path(e.get("PODRUN_CACHE") or (self.workdir / "cache"))
        self.podrun_dir: Path = Path(e.get("PODRUN_PODRUN") or (Path.cwd() / ".podrun"))
        self.ckpt_dir: Path = self.podrun_dir / "ckpt"
        self.heartbeat_path: Path = self.podrun_dir / "heartbeat"
        self.status_path: Path = self.podrun_dir / "status.json"

        self._sink: Sink = sink if sink is not None else sink_from_env(e)

        try:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)  # also creates podrun_dir
        except Exception as exc:  # noqa: BLE001
            _warn(f"cannot create {self.ckpt_dir}: {exc}")

    # -- logging -------------------------------------------------------------

    def log(self, msg: Any) -> None:
        print(f"[podrun] {msg}", flush=True)

    # -- store, best-effort (INV-19) -----------------------------------------

    def _push(self, local: Path, rel: str) -> bool:
        try:
            self._sink.push(Path(local), rel)
            return True
        except Exception as exc:  # noqa: BLE001  # INV-19
            _warn(f"push {rel} failed ({type(exc).__name__}: {exc}); continuing")
            return False

    def _pull(self, rel: str, local: Path) -> bool:
        try:
            self._sink.pull(rel, Path(local))
            return True
        except Exception as exc:  # noqa: BLE001  # INV-19
            _warn(f"pull {rel} failed ({type(exc).__name__}: {exc}); continuing")
            return False

    # -- heartbeat / status --------------------------------------------------

    def heartbeat(self) -> None:
        """Touch the heartbeat file. The watchdog reads only its mtime
        (INV-20). Never raises (INV-19)."""
        try:
            self.podrun_dir.mkdir(parents=True, exist_ok=True)
            self.heartbeat_path.touch(exist_ok=True)  # updates mtime when present
        except Exception as exc:  # noqa: BLE001  # INV-19
            _warn(f"heartbeat failed ({type(exc).__name__}: {exc}); continuing")

    def _heartbeat_mtime(self) -> Optional[float]:
        try:
            return os.stat(self.heartbeat_path).st_mtime
        except OSError:
            return None

    def _read_status(self) -> Dict[str, Any]:
        try:
            doc = json.loads(self.status_path.read_text(encoding="utf-8"))
            return doc if isinstance(doc, dict) else {}
        except Exception:  # noqa: BLE001  # missing or corrupt: start fresh
            return {}

    def status(self, **fields: Any) -> Dict[str, Any]:
        """Merge `fields` into status.json, stamp it, write it atomically and
        push it. Never raises (INV-19). Returns the document written."""
        self.heartbeat()
        doc = self._read_status()
        doc.update(fields)
        doc["run_id"] = self.run_id
        doc["updated"] = time.time()
        doc["heartbeat"] = self._heartbeat_mtime()
        try:
            _atomic_write_text(self.status_path, json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")
        except Exception as exc:  # noqa: BLE001  # INV-19
            _warn(f"status write failed ({type(exc).__name__}: {exc}); continuing")
            return doc
        self._push(self.status_path, "status.json")
        return doc

    # -- checkpoints ---------------------------------------------------------

    def checkpoint(self, src: Union[str, Path], step: int, keep_last: Optional[int] = None) -> Path:
        """Snapshot `src` (file or directory) as `ckpt/step-<N>` and make it
        the latest checkpoint.

        INV-18: the payload is copied to a tmp name, renamed into place, and
        only then is the `latest` pointer replaced. Store pushes happen after
        the local state is complete and are best-effort (INV-19). Local copy
        failures do propagate: a checkpoint that cannot be written locally is
        something the caller has to know about.
        """
        src = Path(src)
        name = f"step-{int(step)}"
        final = self.ckpt_dir / name
        tmp = self.ckpt_dir / f"{_TMP_PREFIX}{name}"
        prev = self.ckpt_dir / f"{_TMP_PREFIX}prev-{name}"

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        _remove(tmp)
        _remove(prev)
        try:
            if src.is_dir():
                shutil.copytree(src, tmp, symlinks=True)
            else:
                shutil.copy2(src, tmp)
        except BaseException:
            _remove(tmp)
            raise

        # INV-18: payload is complete under a tmp name; publish it with a
        # single rename. A re-written step is moved aside first so the rename
        # does not fail on a non-empty directory.
        if final.exists() or final.is_symlink():
            os.replace(final, prev)
        os.replace(tmp, final)
        _remove(prev)

        # INV-18: pointer LAST, itself atomic (tmp + os.replace).
        latest = self.ckpt_dir / "latest"
        _atomic_write_text(latest, name + "\n")

        # Store, in the same order the local FS was written (INV-19: best-effort).
        self._push(final, f"ckpt/{name}")
        self._push(latest, "ckpt/latest")

        if keep_last is not None:
            self._prune(keep_last)

        self.status(step=int(step), last_checkpoint=name)
        return final

    def _read_latest(self) -> Optional[str]:
        try:
            name = (self.ckpt_dir / "latest").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not name or "/" in name or name in (".", ".."):
            return None
        return name

    def _prune(self, keep_last: int) -> None:
        """Delete local step dirs beyond the newest `keep_last`. The one
        `latest` names is never deleted, whatever its number."""
        try:
            keep_last = max(int(keep_last), 0)
            pinned = self._read_latest()
            steps = []
            for p in self.ckpt_dir.iterdir():
                m = _STEP_RE.match(p.name)
                if m:
                    steps.append((int(m.group(1)), p))
            steps.sort(key=lambda t: t[0], reverse=True)
            for _, p in steps[keep_last:]:
                if p.name == pinned:
                    continue
                _remove(p)
        except Exception as exc:  # noqa: BLE001
            _warn(f"checkpoint prune failed ({type(exc).__name__}: {exc}); continuing")

    def latest_checkpoint(self) -> Optional[Path]:
        """Path of the newest checkpoint, pulling it from the store if it is
        not on this machine (resume on a fresh box). Never raises."""
        try:
            name = self._read_latest()
            if name and (self.ckpt_dir / name).exists():
                return self.ckpt_dir / name

            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            if not self._pull("ckpt/latest", self.ckpt_dir / "latest"):
                return None
            name = self._read_latest()
            if not name:
                return None
            target = self.ckpt_dir / name
            if target.exists():
                return target

            # Checkpoints in the store are trees; pre-creating the directory
            # tells the sink to sync into it (see Sink.pull).
            target.mkdir(parents=True, exist_ok=True)
            self._pull(f"ckpt/{name}", target)
            if target.is_dir() and not any(target.iterdir()):
                target.rmdir()  # pull failed or fetched nothing
                return None
            return target if target.exists() else None
        except Exception as exc:  # noqa: BLE001  # INV-19
            _warn(f"latest_checkpoint failed ({type(exc).__name__}: {exc}); continuing")
            return None

    # -- terminal states -----------------------------------------------------

    def done(self, **fields: Any) -> None:
        fields = dict(fields)
        fields["phase"] = "done"
        self.status(**fields)
        self._push(self.out_dir, "out")
        self.heartbeat()

    def fail(self, message: Any) -> None:
        self.status(phase="failed", error=str(message))


__all__ = ["Run", "Sink", "NullSink", "HfBucketSink", "load_env", "sink_from_env"]
