"""Exercises podrun/core/transport.py's subprocess pipelines for real.

`ssh` is replaced on PATH by tests/fakebin/ssh, which reproduces ssh's
join-and-reparse argument handling, so quoting bugs surface here rather than
mid-run on a billed pod. Everything else -- tar, the pipes, the exit-code
handling -- is the production code path.

Run:  python3 tests/test_transport.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["PATH"] = f"{HERE / 'fakebin'}{os.pathsep}{os.environ['PATH']}"

from podrun.core.transport import (Remote, RemoteError,  # noqa: E402
                                   identity_blockers)

REMOTE = Remote("localhost", 22, "root")


def test_capture_returns_stdout():
    assert REMOTE.capture("echo hello-from-remote").strip() == "hello-from-remote"


def test_run_raises_on_nonzero_exit():
    assert REMOTE.run("exit 0", stream=False) == 0
    try:
        REMOTE.run("exit 3", stream=False)
    except RemoteError:
        return
    raise AssertionError("run() must raise when the remote command fails")


def test_probe_succeeds():
    assert REMOTE.probe() is True


def test_upload_dir_applies_excludes_and_keeps_structure():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        (src / "sub").mkdir(parents=True)
        (src / "keep.parquet").write_bytes(b"K" * 10)
        (src / "embeddings_dinov2_vitb14.parquet").write_bytes(b"E" * 999)
        (src / "sub" / "deep.txt").write_text("deep")

        dest = Path(td) / "remote" / "cifar10n"
        REMOTE.upload_dir(src, str(dest), excludes=("embeddings*.parquet",))

        got = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
        assert got == ["keep.parquet", "sub/deep.txt"], got


def test_download_fetches_only_named_files():
    """The pod's data dir holds the 178 MB CIFAR archive; pulling the whole
    tree home would drag it along, so only named files come back."""
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td) / "remotedata"
        (rd / "cifar10n").mkdir(parents=True)
        (rd / "cifar10n" / "embeddings_dinov2_vitb14.parquet").write_bytes(b"P" * 2048)
        (rd / "cifar10n" / "manifest.parquet").write_bytes(b"M" * 64)
        (rd / "raw").mkdir()
        (rd / "raw" / "huge.bin").write_bytes(b"X" * 100000)

        out = Path(td) / "localout"
        REMOTE.download_files(str(rd), ["cifar10n/embeddings_dinov2_vitb14.parquet"], out)

        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        assert files == ["cifar10n/embeddings_dinov2_vitb14.parquet"], files
        assert (out / "cifar10n" / "embeddings_dinov2_vitb14.parquet").stat().st_size == 2048


def test_download_of_a_missing_file_fails_loudly():
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td) / "rd"
        rd.mkdir()
        try:
            REMOTE.download_files(str(rd), ["nope.parquet"], Path(td) / "out")
        except RemoteError:
            return
        raise AssertionError("downloading a nonexistent file must raise, not succeed silently")


# The fingerprint-skip and refuse-missing-paths behaviour that used to be
# tested here moved with the code into the ssh store; see
# tests/test_stores.py::test_ssh_stage_uploads_then_skips_then_forces and
# ::test_ssh_stage_refuses_missing_local_paths_before_any_transfer (INV-17).


def test_identity_blockers_flags_a_passphrase_key_with_no_agent():
    """INV-1: a key BatchMode ssh cannot use must be caught BEFORE we create a
    billable machine, not after a 5-minute sshd timeout."""
    import subprocess as sp
    with tempfile.TemporaryDirectory() as td:
        plain = Path(td) / "plain"
        sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(plain)], check=True)
        assert identity_blockers(str(plain)) == []          # usable: no passphrase

        locked = Path(td) / "locked"
        sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "hunter2", "-f", str(locked)], check=True)
        env = dict(os.environ)
        env.pop("SSH_AUTH_SOCK", None)                       # no agent
        got = sp.run([sys.executable, "-c",
                      "import sys; sys.path.insert(0, %r);"
                      "from podrun.core.transport import identity_blockers;"
                      "print(len(identity_blockers(%r)))" % (str(HERE.parent), str(locked))],
                     capture_output=True, env=env, text=True)
        assert got.stdout.strip() == "1", (got.stdout, got.stderr)

        assert identity_blockers(str(Path(td) / "missing")) != []
        assert identity_blockers(None) == []


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"  FAIL {name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"  ERR  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'FAILED' if failures else 'all passed'} ({failures} failure(s))")
    sys.exit(1 if failures else 0)
