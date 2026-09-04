"""Code staging: what goes from the laptop to the instance over ssh+tar.

Only *code* travels this way (INV-16). Inputs go through the configured
store -- for the ssh store that is still a laptop upload, but it is the
store's job, not this module's (see `stores/ssh.py`). Outputs never come
through here at all.

Ported from the pre-0.2 job module; the Decimate-specific pieces moved into
`jobs/embed_cifar.json`.
"""

from __future__ import annotations

import hashlib
import os
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterable, List, Tuple

from .transport import Remote
from .types import Layout

# Never ship these to the instance. `data` and `runs` are excluded from the
# code upload specifically because inputs are a separate, explicit list --
# sending the whole checkout would drag every cached parquet along with it
# (INV-16). The second group is INV-15: nothing that looks like a credential
# may enter the code tarball, no matter what the job says. The patterns are
# targeted at credential *files*, not the word "token": a bare `*token*`
# would also drop `tokenizer.py` from every ML repo, which is a confusing
# import error on a rented box with no opt-out. A false include still costs
# a leaked secret, so the file-shaped patterns stay broad. Tokens reach the instance only via
# the provider's env mechanism (see Store.secret_env_keys).
CODE_EXCLUDES: Tuple[str, ...] = (
    # INV-16: data, outputs, VCS, build junk
    ".git", "data", "runs", "checkpoints", "ckpt",
    ".venv", "venv", "__pycache__", "*.pyc", ".pytest_cache", "*.egg-info",
    ".DS_Store", "build", "dist",
    # INV-15: secrets. `.podrun` is our own per-repo state dir (may hold a
    # provider token) and is also where the instance-side heartbeat lives,
    # so a re-upload of code must never clobber it.
    "*.env", ".env*", "*.token", "*token.txt", "*token.json", "*_token", "*_token.*",
    ".hf_token*", "hf_token*", "*secret*", "*.pem", "*.key",
    "id_rsa*", "id_ed25519*", ".podrun",
)

# What ships when we send *ourselves* to the instance (upload_podrun).
PODRUN_PKG_EXCLUDES: Tuple[str, ...] = ("__pycache__", "*.pyc", "tests", ".DS_Store", ".podrun")


def _log(msg: str) -> None:
    print(msg, flush=True)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def dir_size(path: Path, excludes: Tuple[str, ...] = ()) -> int:
    """Bytes under `path`, skipping anything the excludes match.

    Patterns are matched with fnmatch against the bare name, the same way
    `tar --exclude` treats them, so the number reported in the plan is the
    number actually sent rather than an over-count.
    """
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not any(fnmatch(d, pat) for pat in excludes)]
        for f in files:
            if any(fnmatch(f, pat) for pat in excludes):
                continue
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def fingerprint(paths: List[Path]) -> str:
    """A cheap content fingerprint over (relative path, size, mtime).

    Used by the ssh store to decide whether the instance already has this
    exact dataset, so a re-run against a kept-alive machine skips
    re-uploading 178 MB (INV-17). Not a cryptographic guarantee -- it is a
    cache key, and the cost of a false match is a stale dataset, which the
    size/mtime pair makes very unlikely.
    """
    h = hashlib.sha256()
    for p in sorted(paths):
        p = Path(p)
        if p.is_dir():
            for root, dirs, files in sorted(os.walk(p)):
                dirs.sort()
                for f in sorted(files):
                    fp = Path(root) / f
                    try:
                        st = fp.stat()
                    except OSError:
                        continue
                    h.update(str(fp.relative_to(p)).encode())
                    h.update(f"{st.st_size}:{int(st.st_mtime)}".encode())
        elif p.exists():
            st = p.stat()
            h.update(p.name.encode())
            h.update(f"{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- uploads


def upload_code(remote: Remote, local_repo: Path, layout: Layout,
                extra_excludes: Iterable[str] = ()) -> None:
    """Send the user's checkout to `layout.workdir` (INV-16).

    `extra_excludes` come from the job spec (`code.excludes`); they are
    added to, and can never remove from, CODE_EXCLUDES (INV-15).
    """
    local_repo = Path(local_repo).expanduser()
    excludes = tuple(CODE_EXCLUDES) + tuple(extra_excludes)
    size = dir_size(local_repo, excludes)
    _log(f"Uploading code  {local_repo} -> {layout.workdir}  ({human(size)})")
    remote.upload_dir(local_repo, layout.workdir, excludes=excludes)


def podrun_package_dir() -> Path:
    """The `podrun/` package directory of *this* installation."""
    return Path(__file__).resolve().parents[1]


def upload_podrun(
        remote: Remote, layout: Layout) -> None:
    """Ship this package to `{layout.podrun}/pkg/podrun` so the instance can
    `import podrun.client` (and run `python3 -m podrun.client.watchdog`).
    The scripts prelude puts `{layout.podrun}/pkg` on PYTHONPATH.
    """
    src = podrun_package_dir()
    dest = f"{layout.podrun}/pkg/podrun"
    size = dir_size(src, PODRUN_PKG_EXCLUDES)
    _log(f"Uploading podrun {src} -> {dest}  ({human(size)})")
    remote.upload_dir(src, dest, excludes=PODRUN_PKG_EXCLUDES)
