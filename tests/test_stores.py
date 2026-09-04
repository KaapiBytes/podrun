"""Store tests: the ssh store against the real tar|ssh pipeline (via
tests/fakebin/ssh, as in test_transport.py), and the HF store's generated
commands and laptop-side collect with a fake urlopen.

INV-15: no token in instance_env.  INV-17: ssh store == old upload_data.

Run:  python3 tests/test_stores.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["PATH"] = f"{HERE / 'fakebin'}{os.pathsep}{os.environ['PATH']}"

from podrun.core.transport import Remote                       # noqa: E402
from podrun.core.types import Input, Layout, Output            # noqa: E402
from podrun.stores import Store, StoreError, get_store         # noqa: E402
from podrun.stores.hf import HfStore, parse_ref                # noqa: E402
from podrun.stores.ssh import SshStore                         # noqa: E402

REMOTE = Remote("localhost", 22, "root")
RUN_ID = "run-1"


def _layout(td: Path) -> Layout:
    return Layout(workdir=str(td / "w"), data=str(td / "rd"), out=str(td / "ro"),
                 cache=str(td / "c"), podrun=str(td / "w" / ".podrun"))


def _quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a, **kw)
    return buf.getvalue()


# ---------------------------------------------------------------- registry / protocol


def test_registry_and_protocol():
    ssh = get_store("ssh", {})
    hf = get_store("hf", {"bucket": "o/b"})
    assert isinstance(ssh, SshStore) and isinstance(hf, HfStore)
    assert isinstance(ssh, Store) and isinstance(hf, Store)
    assert ssh.name == "ssh" and hf.name == "hf"
    try:
        get_store("s3", {})
    except StoreError:
        pass
    else:
        raise AssertionError("unknown store must raise")


# ---------------------------------------------------------------- INV-17 ssh store


def test_ssh_stage_uploads_then_skips_then_forces():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "src"
        src.mkdir()
        (src / "a.parquet").write_bytes(b"A" * 32)
        (src / "embeddings_x.parquet").write_bytes(b"E" * 999)
        lay = _layout(td)
        store = SshStore({"local_out": str(td / "lo")})
        inputs = [Input(ref=str(src), dest="cifar10n", excludes=("embeddings*.parquet",))]

        out1 = _quiet(store.stage, REMOTE, inputs, lay)
        marker = Path(lay.data) / ".podrun-fingerprint"
        assert marker.exists(), "first upload must leave a fingerprint"
        first = marker.read_text()
        got = sorted(p.name for p in (Path(lay.data) / "cifar10n").iterdir())
        assert got == ["a.parquet"], got
        assert "skipped" not in out1

        out2 = _quiet(store.stage, REMOTE, inputs, lay)
        assert "skipped" in out2, out2
        assert marker.read_text() == first

        # force re-uploads even though nothing changed
        (Path(lay.data) / "cifar10n" / "a.parquet").unlink()
        out3 = _quiet(store.stage, REMOTE, inputs, lay, force=True)
        assert "skipped" not in out3
        assert (Path(lay.data) / "cifar10n" / "a.parquet").exists()

        # changing the data must break the cache key
        (src / "a.parquet").write_bytes(b"B" * 5000)
        out4 = _quiet(store.stage, REMOTE, inputs, lay)
        assert "skipped" not in out4 and marker.read_text() != first


def test_ssh_stage_refuses_missing_local_paths_before_any_transfer():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        lay = _layout(td)
        inputs = [Input(ref="/definitely/not/here", dest="x")]
        try:
            SshStore({}).stage(REMOTE, inputs, lay)
        except FileNotFoundError as exc:
            assert "do not exist locally" in str(exc) and "/definitely/not/here" in str(exc)
        else:
            raise AssertionError("must refuse to start when an input path is absent")
        assert not Path(lay.data).exists(), "nothing may have been transferred"


def test_ssh_store_has_no_instance_side_work_and_no_secrets():
    s = SshStore({})
    assert s.setup_cmd() is None
    assert s.save_cmd(_layout(Path("/x")), [], RUN_ID) is None
    assert s.instance_env(RUN_ID) == {"PODRUN_STORE": "ssh"}
    assert s.secret_env_keys() == []


def test_ssh_collect_brings_named_files_back():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        lay = _layout(td)
        ro = Path(lay.out)
        (ro / "cifar10n").mkdir(parents=True)
        (ro / "cifar10n" / "embeddings_x.parquet").write_bytes(b"P" * 2048)
        (ro / "cifar10n" / "scratch.bin").write_bytes(b"S" * 100)
        outputs = [Output(src="cifar10n/embeddings_x.parquet")]
        local = td / "local out"
        with contextlib.redirect_stdout(io.StringIO()):
            paths = SshStore({}).collect(REMOTE, outputs, lay, RUN_ID, local)
        assert paths == [local / "cifar10n" / "embeddings_x.parquet"]
        assert paths[0].stat().st_size == 2048
        assert not (local / "cifar10n" / "scratch.bin").exists()
        try:
            SshStore({}).collect(None, outputs, lay, RUN_ID, local)
        except StoreError:
            pass
        else:
            raise AssertionError("ssh collect needs a live remote")


# ---------------------------------------------------------------- HF store


class FakeRemote:
    def __init__(self):
        self.scripts = []

    def run(self, script, stream=True, check=True):
        self.scripts.append(script)
        return 0

    def capture(self, script):
        self.scripts.append(script)
        return ""


HF_CFG = {"bucket": "acme/podrun-runs", "prefix": "podrun"}
SPACEY = Layout(workdir="/work space/code", data="/work space/data", out="/work space/out",
                cache="/work space/cache", podrun="/work space/code/.podrun")


def test_parse_ref_good():
    r = parse_ref("hf://datasets/acme/coco@abc123/images/train")
    assert (r.kind, r.owner, r.name, r.revision, r.path) == ("dataset", "acme", "coco", "abc123", "images/train")
    r = parse_ref("hf://datasets/acme/coco@v1.0")
    assert r.path == "" and r.revision == "v1.0" and r.repo_id == "acme/coco"
    r = parse_ref("hf://buckets/acme/ckpts/run-7/out")
    assert (r.kind, r.owner, r.name, r.revision, r.path) == ("bucket", "acme", "ckpts", None, "run-7/out")
    assert parse_ref("hf://buckets/acme/ckpts").path == ""


def test_parse_ref_bad():
    for bad in ("hf://datasets/acme/coco", "hf://datasets/acme/coco/images",   # no revision
                "hf://models/acme/x@1", "s3://x/y", "hf://datasets/acme@1", "", "hf://buckets/acme"):
        try:
            parse_ref(bad)
        except StoreError:
            continue
        raise AssertionError(f"{bad!r} must be rejected")


def test_hf_stage_dataset_script_shape():
    store = HfStore(HF_CFG)
    rem = FakeRemote()
    inp = Input(ref="hf://datasets/acme/coco@abc123/images", dest="coco", excludes=("*.zip",))
    with contextlib.redirect_stdout(io.StringIO()):
        store.stage(rem, [inp], SPACEY)
    assert len(rem.scripts) == 1
    s = rem.scripts[0]
    assert "hf download acme/coco --repo-type dataset --revision abc123" in s, s
    assert "--include 'images/*' 'images/**'" in s
    assert "--exclude '*.zip'" in s
    assert '--local-dir "$PODRUN_STAGE_DEST"' in s
    assert "/etc/podrun.env" in s
    assert ".podrun-ref" in s and "PODRUN_STAGE_FORCE=0" in s
    # dest reaches the shell via env var, never bare (INV-14)
    for line in s.splitlines():
        if "/work space/data/coco" in line:
            assert line.startswith("export PODRUN_STAGE_DEST='/work space/data/coco'"), line


def test_hf_stage_bucket_script_and_force():
    store = HfStore(HF_CFG)
    s = store.stage_script(Input(ref="hf://buckets/acme/ckpts/run-7", dest="resume"), SPACEY, force=True)
    assert 'hf buckets sync hf://buckets/acme/ckpts/run-7 "$PODRUN_STAGE_DEST"' in s, s
    assert "PODRUN_STAGE_FORCE=1" in s
    assert "hf download" not in s


def test_hf_stage_validates_all_refs_before_running_any():
    store = HfStore(HF_CFG)
    rem = FakeRemote()
    inputs = [Input(ref="hf://datasets/acme/coco@abc/x", dest="a"), Input(ref="hf://datasets/acme/nope", dest="b")]
    try:
        store.stage(rem, inputs, SPACEY)
    except StoreError:
        pass
    else:
        raise AssertionError("unpinned dataset ref must fail")
    assert rem.scripts == [], "no script may run when any ref is bad"


def test_hf_setup_and_save_cmd():
    store = HfStore(HF_CFG)
    assert "huggingface_hub" in store.setup_cmd() and "hf --version" in store.setup_cmd()
    cmd = store.save_cmd(SPACEY, [Output(src="a.parquet"), Output(src="m/b.json")], "run-7")
    assert 'hf buckets sync "$PODRUN_OUT" hf://buckets/acme/podrun-runs/podrun/run-7/out' in cmd, cmd
    assert "a.parquet" in cmd and "m/b.json" in cmd


def test_hf_instance_env_has_no_token_and_declares_it():
    store = HfStore(HF_CFG)
    env = store.instance_env("run-7")
    assert env == {"PODRUN_STORE": "hf", "PODRUN_HF_BUCKET": "acme/podrun-runs",
                   "PODRUN_HF_PREFIX": "podrun/run-7"}
    for v in env.values():
        assert "hf_" not in v.lower() or v == "hf"  # no token-looking values (INV-15)
    assert "HF_TOKEN" not in env and not any("token" in k.lower() for k in env)
    assert store.secret_env_keys() == ["HF_TOKEN"]


def test_hf_bad_cfg():
    for cfg in ({}, {"bucket": "nope"}, {"bucket": "a/b/c"}):
        try:
            HfStore(cfg)
        except StoreError:
            continue
        raise AssertionError(f"{cfg} must be rejected")


class _Resp(io.BytesIO):
    """urlopen-shaped: a context manager that reads."""


def test_hf_collect_streams_with_bearer_token():
    store = HfStore(dict(HF_CFG, download_url_template="https://example.test/{owner}/{bucket}/{path}"))
    seen = []

    def fake_urlopen(req):
        seen.append(req)
        return _Resp(b"PARQUET" * 100)

    store._urlopen = fake_urlopen
    old = os.environ.get("HF_TOKEN")
    os.environ["HF_TOKEN"] = "hf_testtoken"
    try:
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "out dir"
            with contextlib.redirect_stdout(io.StringIO()):
                paths = store.collect(None, [Output(src="cifar10n/emb x.parquet")], SPACEY, "run-7", local)
            assert paths == [local / "cifar10n" / "emb x.parquet"]
            assert paths[0].read_bytes() == b"PARQUET" * 100
            assert not list(local.rglob("*.part"))
        assert len(seen) == 1
        req = seen[0]
        assert req.full_url == "https://example.test/acme/podrun-runs/podrun/run-7/out/cifar10n/emb%20x.parquet", req.full_url
        assert req.get_header("Authorization") == "Bearer hf_testtoken"
    finally:
        if old is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = old


def test_hf_collect_requires_token_and_wraps_http_errors():
    store = HfStore(HF_CFG)
    old = os.environ.pop("HF_TOKEN", None)
    try:
        with tempfile.TemporaryDirectory() as td:
            try:
                store.collect(None, [Output(src="a")], SPACEY, "run-7", Path(td))
            except StoreError as exc:
                assert "HF_TOKEN" in str(exc)
            else:
                raise AssertionError("collect without HF_TOKEN must raise StoreError")

            os.environ["HF_TOKEN"] = "t"

            def boom(req):
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

            store._urlopen = boom
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    store.collect(None, [Output(src="a")], SPACEY, "run-7", Path(td))
            except StoreError as exc:
                assert "404" in str(exc)
            else:
                raise AssertionError("HTTP errors must surface as StoreError")
            assert not list(Path(td).rglob("*.part"))
    finally:
        os.environ.pop("HF_TOKEN", None)
        if old is not None:
            os.environ["HF_TOKEN"] = old


def test_hf_default_url_shape_is_the_documented_constant():
    from podrun.stores import hf as hfmod
    store = HfStore(HF_CFG)
    assert store.output_url("run-7", "a/b.parquet") == \
        hfmod.BUCKET_RESOLVE_URL.format(owner="acme", bucket="podrun-runs", path="podrun/run-7/out/a/b.parquet")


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
