"""Exercises podrun/remote.py's subprocess pipelines for real.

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

from podrun import job as jobmod          # noqa: E402
from podrun.remote import Remote, RemoteError  # noqa: E402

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


def test_second_upload_is_skipped_by_fingerprint():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        src.mkdir()
        (src / "a.parquet").write_bytes(b"A" * 32)
        items = [{"local": str(src), "remote": "cifar10n"}]
        rdata = str(Path(td) / "rd")

        jobmod.upload_data(REMOTE, items, rdata)
        marker = Path(rdata) / ".podrun-fingerprint"
        assert marker.exists(), "first upload must leave a fingerprint"
        first = marker.read_text()

        jobmod.upload_data(REMOTE, items, rdata)  # must skip
        assert marker.read_text() == first

        # changing the data must break the cache key
        (src / "a.parquet").write_bytes(b"B" * 5000)
        jobmod.upload_data(REMOTE, items, rdata)
        assert marker.read_text() != first


def test_upload_data_refuses_missing_local_paths():
    try:
        jobmod.upload_data(REMOTE, [{"local": "/definitely/not/here", "remote": "x"}], "/tmp/rd")
    except FileNotFoundError:
        return
    raise AssertionError("must refuse to start when a configured upload path is absent")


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
