"""The Decimate embedding job: upload, run, download.

The pod never downloads anything dataset-shaped. Both the code and the CIFAR
archives come from this machine, which is the point of this tool -- you
already have the data locally, so the pod should not spend GPU-seconds
re-fetching it from Toronto.

The one thing the pod still fetches from the internet is the encoder's
weights (DINOv2 via torch.hub, ~340 MB). Those are not in your Decimate
checkout, so there is nothing local to send; `cache_dir` keeps them on the
volume so a restarted pod does not fetch them twice.
"""

from __future__ import annotations

import hashlib
import os
from fnmatch import fnmatch
import shlex
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .remote import Remote

# Never ship these to the pod. `data` and `runs` are excluded from the code
# upload specifically because the data upload is a separate, explicit list --
# sending the whole checkout would drag every cached parquet along with it.
CODE_EXCLUDES = (
    ".git", "data", "runs", ".venv", "venv", "__pycache__", "*.pyc",
    ".pytest_cache", "*.egg-info", ".DS_Store", "build", "dist",
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _human(n: float) -> str:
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

    Used to decide whether the pod already has this exact dataset, so a
    re-run against a kept-alive pod skips re-uploading 178 MB. Not a
    cryptographic guarantee -- it is a cache key, and the cost of a false
    match is a stale dataset, which the size/mtime pair makes very unlikely.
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


# ---------------------------------------------------------------- steps


def upload_code(remote: Remote, local_repo: Path, remote_repo: str) -> None:
    size = dir_size(local_repo, CODE_EXCLUDES)
    _log(f"Uploading code  {local_repo} -> {remote_repo}  ({_human(size)})")
    remote.upload_dir(local_repo, remote_repo, excludes=CODE_EXCLUDES)


def upload_data(remote: Remote, items: List[dict], remote_data: str, force: bool = False) -> None:
    """Upload each configured local directory to its place under `remote_data`.

    Skips the transfer when the pod already carries a matching fingerprint,
    which makes a second run against a kept-alive pod nearly instant.
    """
    local_paths = [Path(i["local"]).expanduser() for i in items]
    missing = [str(p) for p in local_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "these upload paths do not exist locally:\n  " + "\n  ".join(missing)
            + "\nFix `data_uploads` in the config, or build them first with "
              "decimate's scripts/make_annotator_manifest.py."
        )

    fp = fingerprint(local_paths)
    marker = f"{remote_data}/.podrun-fingerprint"

    if not force:
        have = remote.capture(f"cat {shlex.quote(marker)} 2>/dev/null || true").strip()
        if have == fp:
            _log(f"Uploading data  skipped -- pod already has this dataset (fingerprint {fp})")
            return

    total = 0
    for item in items:
        p = Path(item["local"]).expanduser()
        if p.is_dir():
            total += dir_size(p, tuple(item.get("excludes") or ()))
        else:
            total += p.stat().st_size
    _log(f"Uploading data  {len(items)} path(s), {_human(total)} total")
    for item in items:
        local = Path(item["local"]).expanduser()
        dest = f"{remote_data}/{item['remote'].strip('/')}"
        excludes = tuple(item.get("excludes") or ())
        note = f"  (excluding {', '.join(excludes)})" if excludes else ""
        _log(f"  {local}  ->  {dest}{note}")
        remote.upload_dir(local, dest, excludes=excludes)

    remote.run(
        f"mkdir -p {shlex.quote(remote_data)} && "
        f"printf '%s' {shlex.quote(fp)} > {shlex.quote(marker)}",
        stream=False,
    )


def build_setup_script(cfg: dict) -> str:
    """Environment prep on the pod: caches on the volume, then the install.

    Deliberately installs the `embed-pod` extra, never `embed`: on an image
    that already ships a CUDA-matched torch, `embed` lets pip re-resolve torch
    from PyPI and can replace it with a CPU-only wheel.
    """
    paths = cfg["paths"]
    repo = paths["remote_repo"]
    cache = paths["remote_cache"]
    return f"""
set -euo pipefail

export TORCH_HOME={shlex.quote(cache + "/torch")}
export HF_HOME={shlex.quote(cache + "/huggingface")}
mkdir -p "$TORCH_HOME" "$HF_HOME"

cd {shlex.quote(repo)}

echo "--- python / torch ---"
python -V
python - <<'PY'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"FATAL: this image ships Python {{sys.version.split()[0]}}; decimate needs >= 3.11. "
             "Choose a py3.11+ image in the config.")
try:
    import torch
except ImportError:
    sys.exit("FATAL: no torch in this image. Use a PyTorch image.")
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("FATAL: torch cannot see the GPU. A '+cpu' version above means a CPU-only wheel.")
print("device:", torch.cuda.get_device_name(0))
PY

echo "--- installing decimate[embed-pod] ---"
pip install --no-cache-dir -e ".[embed-pod]" 2>&1 | tail -5
python -c "import decimate, tqdm, torchvision; print('imports ok')"
"""


def build_embed_script(cfg: dict) -> str:
    paths = cfg["paths"]
    job = cfg["job"]
    repo = paths["remote_repo"]
    data = paths["remote_data"]
    cache = paths["remote_cache"]

    flags = [
        "--dataset", job["dataset"],
        "--manifest", f"{data}/{job['manifest']}",
        "--data-root", f"{data}/{job['data_root']}",
        "--out", f"{data}/{job['out']}",
        "--encoder", job["encoder"],
        "--batch-size", str(job.get("batch_size", 256)),
    ]
    if job.get("amp"):
        flags.append("--amp")
    quoted = " ".join(shlex.quote(f) for f in flags)

    return f"""
set -euo pipefail
export TORCH_HOME={shlex.quote(cache + "/torch")}
export HF_HOME={shlex.quote(cache + "/huggingface")}
cd {shlex.quote(repo)}

WORKERS=$(nproc)
echo "--- embedding (batch {job.get('batch_size', 256)}, workers $WORKERS) ---"
python scripts/embed_cifar100.py {quoted} --num-workers "$WORKERS"
"""


def build_verify_script(cfg: dict) -> str:
    """Check the output on the pod, while the machine still exists.

    Cheaper to find a bad file here than after termination.
    """
    paths, job = cfg["paths"], cfg["job"]
    out = f"{paths['remote_data']}/{expected_out_name(job)}"
    # The path reaches Python through the environment, not by being spliced
    # into the source: shlex.quote leaves an unquoted bare word when nothing
    # needs escaping, which would be a syntax error inside the heredoc. The
    # heredoc delimiter is quoted so the shell expands nothing either.
    return f"""
set -euo pipefail
export PODRUN_OUT={shlex.quote(out)}
python - <<'PYCHK'
import os
import pyarrow.parquet as pq, numpy as np
t = pq.read_table(os.environ["PODRUN_OUT"])
m = np.array(t.column("embedding").to_pylist(), dtype=np.float32)
ids = t.column("item_id").to_pylist()
print("rows:", m.shape[0], "dim:", m.shape[1])
print("unique ids:", len(set(ids)))
print("all finite:", bool(np.isfinite(m).all()))
print("unit norm:", bool(np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-3)))
PYCHK
md5sum "$PODRUN_OUT" 2>/dev/null || md5 "$PODRUN_OUT"
"""


def expected_out_name(job: dict) -> str:
    """Mirror embed_cifar100.py's `--encoder` suffixing.

    That script inserts the encoder name before `.parquet`, so
    `cifar10n/embeddings.parquet --encoder dinov2_vitb14` lands at
    `cifar10n/embeddings_dinov2_vitb14.parquet`. Getting this wrong means
    downloading a file that does not exist, so it is derived, not guessed.
    """
    out = job["out"]
    encoder = job.get("encoder")
    if not encoder:
        return out
    p = Path(out)
    return str(p.parent / f"{p.stem}_{encoder}{p.suffix}")


def download_results(remote: Remote, cfg: dict, local_out: Path) -> List[Path]:
    paths, job = cfg["paths"], cfg["job"]
    remote_data = paths["remote_data"]

    wanted = [expected_out_name(job)] + list(job.get("also_fetch") or [])
    # Everything lands relative to remote_data, so the local tree mirrors the pod's.
    _log(f"Downloading     {len(wanted)} file(s) -> {local_out}")
    for w in wanted:
        _log(f"  {w}")
    remote.download_files(remote_data, wanted, local_out)
    return [local_out / w for w in wanted]
