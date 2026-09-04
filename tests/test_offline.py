"""Offline tests: no RunPod account, no network, no money.

The live path cannot be exercised here without creating a billable pod, so
these cover the parts that are pure logic and the parts most likely to be
wrong in a way that would only show up mid-run on a rented GPU:

  * the create-pod body we send (22/tcp and startSsh must always be there)
  * the output filename we ask the pod for (must match what
    embed_cifar100.py actually writes, or the download fetches nothing)
  * the generated remote scripts (quoting, and the embed-pod-not-embed rule)
  * the terminate-on-failure guarantee
  * orphan detection never matching a pod we did not create

Run with:  python3 -m pytest tests/ -q      (or python3 tests/test_offline.py)
"""

from __future__ import annotations

import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from podrun import job as jobmod
from podrun.lifecycle import (NAME_PREFIX, TAG_ENV, TAG_VALUE, PodSession,
                              build_spec, find_orphans)

CFG = {
    "pod": {
        "gpu_type_id": "NVIDIA RTX A4000",
        "image": "runpod/pytorch:x",
        "container_disk_gb": 30,
        "volume_gb": 30,
        "cloud": "COMMUNITY",
        "min_cuda_version": "12.1",
    },
    "paths": {
        "local_repo": "/tmp/repo",
        "local_out": "/tmp/out",
        "remote_repo": "/workspace/decimate",
        "remote_data": "/workspace/decimate-data",
        "remote_cache": "/workspace/.cache",
    },
    "job": {
        "dataset": "cifar10",
        "manifest": "cifar10n/manifest.parquet",
        "data_root": "raw",
        "out": "cifar10n/embeddings.parquet",
        "encoder": "dinov2_vitb14",
        "batch_size": 256,
    },
}


class FakeClient:
    """Records what a real client would have been asked to do."""

    def __init__(self, pods=None, fail_terminate=False):
        self.created = []
        self.terminated = []
        self._pods = pods or []
        self.fail_terminate = fail_terminate

    def create_pod(self, spec):
        self.created.append(spec)
        return {"id": "pod_fake_1", "status": "PROVISIONING"}

    def terminate_pod(self, pod_id):
        if self.fail_terminate:
            raise RuntimeError("boom")
        self.terminated.append(pod_id)

    def list_pods(self):
        return self._pods


# ---------------------------------------------------------------- spec


def test_spec_always_has_ssh_port_and_flag():
    spec = build_spec(CFG)
    assert "22/tcp" in spec["ports"], "direct SSH (and therefore file transfer) needs 22/tcp"
    assert spec["startSsh"] is True
    assert spec["env"][TAG_ENV] == TAG_VALUE
    assert spec["name"].startswith(NAME_PREFIX)
    assert spec["gpu"] == {"id": "NVIDIA RTX A4000", "count": 1, "minCudaVersion": "12.1"}
    assert spec["mounts"]["persistent"] == {"size": 30, "path": "/workspace"}
    assert spec["cloud"] == "COMMUNITY"


def test_spec_adds_ssh_port_even_if_user_omits_it():
    cfg = {**CFG, "pod": {**CFG["pod"], "ports": ["8888/http"]}}
    spec = build_spec(cfg)
    assert set(spec["ports"]) == {"8888/http", "22/tcp"}


def test_spec_without_volume_has_no_mounts():
    cfg = {**CFG, "pod": {**CFG["pod"], "volume_gb": 0}}
    assert "mounts" not in build_spec(cfg)


# ---------------------------------------------------------------- filenames


def test_expected_out_name_matches_embed_script_suffixing():
    # embed_cifar100.py inserts the encoder before the extension.
    assert jobmod.expected_out_name(CFG["job"]) == "cifar10n/embeddings_dinov2_vitb14.parquet"


def test_expected_out_name_without_encoder_is_unchanged():
    assert jobmod.expected_out_name({"out": "a/b.parquet"}) == "a/b.parquet"


# ---------------------------------------------------------------- scripts


def test_setup_script_installs_pod_extra_not_plain_embed():
    s = jobmod.build_setup_script(CFG)
    assert '".[embed-pod]"' in s
    assert '".[embed]"' not in s, "installing [embed] on a pod can replace the CUDA torch"
    assert "TORCH_HOME" in s and "HF_HOME" in s
    assert "cuda.is_available()" in s


def test_embed_script_has_the_flags_and_is_valid_bash():
    s = jobmod.build_embed_script(CFG)
    assert "--dataset cifar10" in s
    assert "/workspace/decimate-data/cifar10n/manifest.parquet" in s
    assert "--encoder dinov2_vitb14" in s
    assert "--num-workers" in s and "nproc" in s
    assert "--amp" not in s
    _assert_bash_parses(s)


def test_amp_flag_is_opt_in():
    cfg = {**CFG, "job": {**CFG["job"], "amp": True}}
    assert "--amp" in jobmod.build_embed_script(cfg)


def test_verify_script_is_valid_bash_and_does_not_splice_paths_into_python():
    s = jobmod.build_verify_script(CFG)
    _assert_bash_parses(s)
    # The path must arrive via the environment; a bare shlex.quote result
    # spliced into Python source would be a NameError/SyntaxError.
    assert 'os.environ["PODRUN_OUT"]' in s
    assert "embeddings_dinov2_vitb14.parquet" in s


def test_scripts_survive_paths_with_spaces():
    """Quoting has to hold, or a spaced path silently splits into two words."""
    cfg = {**CFG, "paths": {**CFG["paths"],
                            "remote_repo": "/work space/deci mate",
                            "remote_data": "/work space/data dir",
                            "remote_cache": "/work space/cache dir"}}
    setup = jobmod.build_setup_script(cfg)
    embed = jobmod.build_embed_script(cfg)
    verify = jobmod.build_verify_script(cfg)
    for script in (setup, embed, verify):
        _assert_bash_parses(script)
    # setup/embed cd into the repo; verify addresses the output under the data dir
    assert "cd '/work space/deci mate'" in setup
    assert "cd '/work space/deci mate'" in embed
    assert "'/work space/data dir/cifar10n/embeddings_dinov2_vitb14.parquet'" in verify


def _assert_bash_parses(script: str) -> None:
    done = subprocess.run(["bash", "-n"], input=script.encode(), capture_output=True)
    assert done.returncode == 0, f"bash -n rejected script:\n{done.stderr.decode()}\n---\n{script}"


# ---------------------------------------------------------------- lifecycle


def test_pod_is_terminated_when_the_body_raises():
    client = FakeClient()
    try:
        with PodSession(client, build_spec(CFG)) as s:
            assert s.pod_id == "pod_fake_1"
            raise ValueError("job blew up")
    except ValueError:
        pass
    assert client.terminated == ["pod_fake_1"], "a failed job must not leave a pod billing"


def test_pod_is_terminated_on_success():
    client = FakeClient()
    with PodSession(client, build_spec(CFG)):
        pass
    assert client.terminated == ["pod_fake_1"]


def test_keep_alive_leaves_the_pod():
    client = FakeClient()
    with PodSession(client, build_spec(CFG), keep_alive=True):
        pass
    assert client.terminated == []


# ---------------------------------------------------------------- orphans


def test_orphans_matches_only_our_pods():
    pods = [
        {"id": "a", "status": "RUNNING", "env": {TAG_ENV: TAG_VALUE}, "name": "whatever"},
        {"id": "b", "status": "RUNNING", "env": {}, "name": NAME_PREFIX + "123"},
        {"id": "c", "status": "RUNNING", "env": {}, "name": "my-own-jupyter-pod"},
        {"id": "d", "status": "TERMINATED", "env": {TAG_ENV: TAG_VALUE}, "name": "gone"},
    ]
    found = {p["id"] for p in find_orphans(FakeClient(pods=pods))}
    assert found == {"a", "b"}, "must match our tag/prefix only, and skip TERMINATED"


# ---------------------------------------------------------------- sizing


def test_dir_size_honours_glob_excludes():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "keep.parquet").write_bytes(b"x" * 100)
        (root / "embeddings_dinov2_vitb14.parquet").write_bytes(b"y" * 5000)
        (root / "sub").mkdir()
        (root / "sub" / "also_keep.bin").write_bytes(b"z" * 50)
        assert jobmod.dir_size(root) == 5150
        assert jobmod.dir_size(root, ("embeddings*.parquet",)) == 150


def test_fingerprint_changes_with_content():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        f = root / "a.bin"
        f.write_bytes(b"one")
        first = jobmod.fingerprint([root])
        assert jobmod.fingerprint([root]) == first, "must be stable for unchanged input"
        f.write_bytes(b"a much longer payload")
        assert jobmod.fingerprint([root]) != first, "size change must break the cache key"


# ---------------------------------------------------------------- transfer


def test_tar_roundtrip_preserves_tree_and_applies_excludes():
    """The transport is tar-over-ssh; this exercises the tar half locally."""
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "src", Path(td) / "dst"
        (src / "sub").mkdir(parents=True)
        (src / "keep.txt").write_text("keep")
        (src / "sub" / "nested.txt").write_text("nested")
        (src / "drop.pyc").write_text("drop")
        dst.mkdir()

        sender = subprocess.Popen(
            ["tar", "czf", "-", "-C", str(src), "--exclude", "*.pyc", "."],
            stdout=subprocess.PIPE)
        receiver = subprocess.Popen(["tar", "xzf", "-", "-C", str(dst)], stdin=sender.stdout)
        sender.stdout.close()
        receiver.communicate()
        sender.wait()

        assert receiver.returncode == 0
        assert (dst / "keep.txt").read_text() == "keep"
        assert (dst / "sub" / "nested.txt").read_text() == "nested"
        assert not (dst / "drop.pyc").exists()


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
