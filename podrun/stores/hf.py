"""The Hugging Face store: dataset repos in, buckets out.

Inputs are pulled *by the instance* (`hf download` at a pinned revision --
the revision SHA is the cache key, see docs/execution-model.md). Outputs
are pushed by the instance with `hf buckets sync`. The laptop side stays
stdlib-only: `collect()` is a plain HTTPS GET with a bearer token, no
`huggingface_hub` import anywhere on this side of the wire.

cfg:
    bucket:                  "owner/name"     -- HF bucket for outputs/checkpoints
    prefix:                  "podrun"         -- key prefix inside the bucket
    dataset_repo:            "owner/name"     -- optional default (unused by refs)
    download_url_template:   optional override of BUCKET_RESOLVE_URL

Input ref grammar (revision is *required* for datasets -- pinning is the
whole point):

    hf://datasets/<owner>/<name>@<revision>[/<path>]
    hf://buckets/<owner>/<bucket>[/<path>]
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..core.scripts import PODRUN_ENV_FILE
from ..core.transport import Remote
from ..core.types import Input, Layout, Output
from . import StoreError

# UNVERIFIED against the live service: the shape of a bucket's per-file
# download URL is assumed to mirror the repo `resolve` endpoint. If HF
# buckets turn out to serve files differently (S3-style presigned URLs, a
# different host), set `download_url_template` in the store cfg rather than
# editing this. Placeholders: {owner}, {bucket}, {path} (path already
# URL-quoted).
BUCKET_RESOLVE_URL = "https://huggingface.co/buckets/{owner}/{bucket}/resolve/{path}"

# The `hf` CLI (not `huggingface-cli`) is what the stage/save commands
# use. `hf buckets ...` is newer than `hf download`; the floor here is the
# one the task specified and may need raising once the bucket subcommand
# is exercised for real.
HF_HUB_MIN_VERSION = "1.30"  # `hf buckets` lives in the 1.x line; docs verified at 1.30

REF_MARKER = ".podrun-ref"

_DATASET_RE = re.compile(r"^hf://datasets/([^/@\s]+)/([^/@\s]+)@([^/\s]+)(?:/(.*))?$")
_BUCKET_RE = re.compile(r"^hf://buckets/([^/@\s]+)/([^/@\s]+)(?:/(.*))?$")


@dataclass(frozen=True)
class HfRef:
    kind: str                 # "dataset" | "bucket"
    owner: str
    name: str                 # repo name or bucket name
    revision: Optional[str]   # datasets only
    path: str                 # sub-path, "" for the whole thing

    @property
    def repo_id(self) -> str:
        return f"{self.owner}/{self.name}"


def parse_ref(ref: str) -> HfRef:
    m = _DATASET_RE.match(ref)
    if m:
        owner, name, rev, path = m.groups()
        return HfRef("dataset", owner, name, rev, (path or "").strip("/"))
    m = _BUCKET_RE.match(ref)
    if m:
        owner, name, path = m.groups()
        return HfRef("bucket", owner, name, None, (path or "").strip("/"))
    if ref.startswith("hf://datasets/") and "@" not in ref:
        raise StoreError(f"bad hf ref {ref!r}: dataset refs must pin a revision: "
                         "hf://datasets/<owner>/<name>@<revision>[/<path>]")
    raise StoreError(
        f"bad hf ref {ref!r}; expected hf://datasets/<owner>/<name>@<revision>[/<path>] "
        "or hf://buckets/<owner>/<bucket>[/<path>]"
    )


def _log(msg: str) -> None:
    print(msg, flush=True)


def _split_bucket(spec: str) -> "tuple[str, str]":
    parts = spec.strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        raise StoreError(f"hf store cfg 'bucket' must be 'owner/name', got {spec!r}")
    return parts[0], parts[1]


class HfStore:
    name = "hf"

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        if "bucket" not in cfg:
            raise StoreError("hf store cfg needs 'bucket': 'owner/name'")
        self.bucket = str(cfg["bucket"]).strip("/")
        self.bucket_owner, self.bucket_name = _split_bucket(self.bucket)
        self.prefix = str(cfg.get("prefix", "podrun")).strip("/")
        self.dataset_repo = cfg.get("dataset_repo")
        self.download_url_template = str(cfg.get("download_url_template") or BUCKET_RESOLVE_URL)
        # Injectable for tests; production is urllib.
        self._urlopen: Callable[..., object] = urllib.request.urlopen

    # ---------------------------------------------------------------- stage

    @staticmethod
    def _stage_prelude() -> str:
        # Not the full scripts.env_prelude: staging needs only the token
        # (from the provider env file) and strict mode.
        return (
            "set -euo pipefail\n"
            f"if [ -f {PODRUN_ENV_FILE} ]; then set -a; . {PODRUN_ENV_FILE}; set +a; fi\n"
        )

    def stage_script(self, inp: Input, layout: Layout, force: bool = False) -> str:
        """Bash the instance runs to fetch one input. Dest and ref reach the
        shell through exported env vars (INV-14). Skip when `{dest}/.podrun-ref`
        already holds this exact ref, unless `force`."""
        ref = parse_ref(inp.ref)
        dest = f"{layout.data}/{inp.dest.strip('/')}"
        if ref.kind == "dataset":
            fetch = [
                "hf", "download", ref.repo_id, "--repo-type", "dataset",
                "--revision", ref.revision or "",
            ]
            if ref.path:
                fetch += ["--include", f"{ref.path}/*", f"{ref.path}/**"]
            for pat in inp.excludes:
                fetch += ["--exclude", pat]
            fetch_cmd = " ".join(shlex.quote(a) for a in fetch) + ' --local-dir "$PODRUN_STAGE_DEST"'
        else:
            src = f"hf://buckets/{ref.owner}/{ref.name}" + (f"/{ref.path}" if ref.path else "")
            if inp.excludes:
                raise StoreError(f"input {inp.ref!r}: excludes are not supported for bucket refs")
            fetch_cmd = f"hf buckets sync {shlex.quote(src)} \"$PODRUN_STAGE_DEST\""
        return (
            self._stage_prelude()
            + f"export PODRUN_STAGE_DEST={shlex.quote(dest)}\n"
            + f"export PODRUN_STAGE_REF={shlex.quote(inp.ref)}\n"
            + f"export PODRUN_STAGE_FORCE={'1' if force else '0'}\n"
            + 'mkdir -p "$PODRUN_STAGE_DEST"\n'
            + f'have="$(cat "$PODRUN_STAGE_DEST/{REF_MARKER}" 2>/dev/null || true)"\n'
            + 'if [ "$PODRUN_STAGE_FORCE" != 1 ] && [ "$have" = "$PODRUN_STAGE_REF" ]; then\n'
            + '  echo "Staging         skipped -- $PODRUN_STAGE_DEST already holds $PODRUN_STAGE_REF"\n'
            + "  exit 0\n"
            + "fi\n"
            + f'rm -f "$PODRUN_STAGE_DEST/{REF_MARKER}"\n'
            + 'echo "Staging         $PODRUN_STAGE_REF -> $PODRUN_STAGE_DEST"\n'
            + fetch_cmd + "\n"
            + f'printf \'%s\' "$PODRUN_STAGE_REF" > "$PODRUN_STAGE_DEST/{REF_MARKER}"\n'
        )

    def stage(self, remote: Remote, inputs: List[Input], layout: Layout, *, force: bool = False) -> None:
        # Validate every ref before the first transfer, so a typo in input
        # 3 does not cost the download of inputs 1 and 2.
        for inp in inputs:
            parse_ref(inp.ref)
        for inp in inputs:
            _log(f"Staging         {inp.ref} -> {layout.data}/{inp.dest}")
            remote.run(self.stage_script(inp, layout, force), stream=True)

    # ---------------------------------------------------------------- instance side

    def setup_cmd(self) -> Optional[str]:
        return f'python3 -m pip install -q "huggingface_hub>={HF_HUB_MIN_VERSION}" && hf --version'

    def instance_env(self, run_id: str) -> Dict[str, str]:
        # No token here (INV-15): that goes through secret_env_keys.
        return {
            "PODRUN_STORE": "hf",
            "PODRUN_HF_BUCKET": self.bucket,
            "PODRUN_HF_PREFIX": f"{self.prefix}/{run_id}",
        }

    def secret_env_keys(self) -> List[str]:
        return ["HF_TOKEN"]

    def bucket_uri(self, run_id: str, sub: str = "out") -> str:
        return f"hf://buckets/{self.bucket}/{self.prefix}/{run_id}/{sub}"

    def save_cmd(self, layout: Layout, outputs: List[Output], run_id: str) -> Optional[str]:
        """Sync the whole out dir to the bucket. `outputs` only feeds the
        log line: syncing the directory is one call and picks up anything
        the job wrote beside the declared files (logs, metrics)."""
        uri = self.bucket_uri(run_id)
        listing = ", ".join(o.src for o in outputs) or "(everything under out)"
        return (
            f'echo "Saving          $PODRUN_OUT -> {uri}  [{listing}]"\n'
            f'hf buckets sync "$PODRUN_OUT" {shlex.quote(uri)}\n'
        )

    # ---------------------------------------------------------------- collect

    def file_url(self, run_id: str, rel: str) -> str:
        """Download URL for any file under this run's prefix in the bucket
        (`status.json`, `ckpt/latest`, `out/<src>` ...)."""
        path = f"{self.prefix}/{run_id}/{rel.lstrip('/')}"
        return self.download_url_template.format(
            owner=self.bucket_owner, bucket=self.bucket_name,
            path=urllib.parse.quote(path, safe="/"),
        )

    def output_url(self, run_id: str, src: str) -> str:
        return self.file_url(run_id, f"out/{src.lstrip('/')}")

    def _fetch(self, url: str, target: Path, token: str) -> None:
        """GET `url` to `target` via a `.part` file so a failed transfer
        never leaves a truncated result behind."""
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "podrun",
        })
        tmp = target.with_name(target.name + ".part")
        try:
            with self._urlopen(req) as resp, open(tmp, "wb") as fh:  # type: ignore[attr-defined]
                shutil.copyfileobj(resp, fh)
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            raise StoreError(f"GET {url} failed: HTTP {exc.code} {exc.reason}") from exc
        except urllib.error.URLError as exc:
            tmp.unlink(missing_ok=True)
            raise StoreError(f"GET {url} failed: {exc.reason}") from exc
        os.replace(tmp, target)

    def pull_file(self, run_id: str, rel: str, local_path: Path) -> Path:
        """Laptop-side fetch of one file from the run's prefix (e.g.
        `status.json` for `podrun status` after the machine is gone). No
        machine needed. Raises StoreError on a missing token or HTTP error."""
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise StoreError("HF_TOKEN is not set; export it to read from the bucket")
        target = Path(local_path).expanduser()
        self._fetch(self.file_url(run_id, rel), target, token)
        return target

    def collect(self, remote: Optional[Remote], outputs: List[Output], layout: Layout,
                run_id: str, local_dir: Path) -> List[Path]:
        """Laptop-side fetch from the bucket over HTTPS. Does not need the
        machine -- it has usually been released already, that being the
        point (billing stops before the download starts)."""
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise StoreError("HF_TOKEN is not set; export it to collect outputs from the bucket")
        local_dir = Path(local_dir).expanduser()
        got: List[Path] = []
        for o in outputs:
            rel = Path(o.src.lstrip("/"))
            if ".." in rel.parts:
                raise StoreError(f"refusing output path with '..': {o.src!r}")
            target = local_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            url = self.output_url(run_id, o.src)
            _log(f"Downloading     {url} -> {target}")
            self._fetch(url, target, token)
            got.append(target)
        return got
