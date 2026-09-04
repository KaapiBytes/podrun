"""Instance-side client and watchdog tests: no network, no money.

Covers INV-18 (atomic checkpoints), INV-19 (heartbeat/status never raise
into user code) and INV-20 (the watchdog is independent of the client).

Run with:  python3 -m pytest tests/ -q      (or python3 tests/test_client.py)
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from podrun.client import Run, load_env  # noqa: E402
from podrun.client import run as runmod  # noqa: E402
from podrun.client import watchdog as wd  # noqa: E402
from podrun.providers import NotFound, ProviderError  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# Helpers (self-contained so the file runs without pytest fixtures)
# --------------------------------------------------------------------------

class RecordingSink:
    """Records (op, rel) and can be told to raise on push and/or pull.
    `remote` maps rel -> str (file) or dict name->str (directory tree) and
    is what `pull` materialises."""

    def __init__(self, raise_on: Tuple[str, ...] = ()):
        self.ops: List[Tuple[str, str]] = []
        self.raise_on = set(raise_on)
        self.remote: Dict[str, Any] = {}

    def push(self, local: Path, rel: str) -> None:
        self.ops.append(("push", rel))
        if "push" in self.raise_on:
            raise RuntimeError("hub had a bad minute")

    def pull(self, rel: str, local: Path) -> None:
        self.ops.append(("pull", rel))
        if "pull" in self.raise_on:
            raise RuntimeError("hub had a bad minute")
        content = self.remote.get(rel)
        if content is None:
            return
        local = Path(local)
        if isinstance(content, dict):
            local.mkdir(parents=True, exist_ok=True)
            for name, text in content.items():
                (local / name).write_text(text)
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(content)


@contextlib.contextmanager
def patched(obj: Any, name: str, value: Any) -> Iterator[None]:
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def environ(**kv: Optional[str]) -> Iterator[None]:
    """Replace every PODRUN_* variable with exactly `kv` (None = unset)."""
    saved = dict(os.environ)
    for k in list(os.environ):
        if k.startswith("PODRUN_"):
            del os.environ[k]
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@contextlib.contextmanager
def chdir(path: Path) -> Iterator[None]:
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def make_run(tmp: Path, sink: Optional[RecordingSink] = None, **extra: str) -> Tuple[Run, RecordingSink]:
    sink = sink if sink is not None else RecordingSink()
    env = {
        "PODRUN_RUN_ID": "r-test",
        "PODRUN_WORKDIR": str(tmp / "work"),
        "PODRUN_DATA": str(tmp / "data"),
        "PODRUN_OUT": str(tmp / "out"),
        "PODRUN_CACHE": str(tmp / "cache"),
        "PODRUN_PODRUN": str(tmp / "podrun"),
    }
    env.update(extra)
    return Run(env=env, sink=sink), sink


def make_payload(tmp: Path, tag: str) -> Path:
    src = tmp / f"src-{tag}"
    (src / "sub").mkdir(parents=True)
    (src / "weights.bin").write_bytes(b"w" * 64)
    (src / "sub" / "opt.bin").write_bytes(tag.encode())
    return src


def tmp_entries(path: Path) -> List[str]:
    return sorted(p.name for p in path.rglob(".tmp-*"))


# --------------------------------------------------------------------------
# load_env
# --------------------------------------------------------------------------

def test_load_env_file_fills_missing_keys_only():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "podrun.env"
        f.write_text(textwrap.dedent("""\
            # written by cloud-init
            PODRUN_RUN_ID='from-file'
            PODRUN_HF_PREFIX="podrun/r 1"
            export PODRUN_STORE=hf
            HF_TOKEN='hf_abc'"'"'quote'
            PODRUN_WORKDIR=/plain/path
            not a kv line
        """))
        with environ(PODRUN_RUN_ID="from-process", HF_TOKEN=None):
            env = load_env(f)
        assert env["PODRUN_RUN_ID"] == "from-process", "process env must win"
        assert env["PODRUN_HF_PREFIX"] == "podrun/r 1", "double quotes unwrapped"
        assert env["PODRUN_STORE"] == "hf", "export prefix tolerated"
        assert env["HF_TOKEN"] == "hf_abc'quote", "shell quoting unwrapped via shlex"
        assert env["PODRUN_WORKDIR"] == "/plain/path"
        assert "PATH" in env or not os.environ.get("PATH"), "starts from os.environ"


def test_load_env_missing_file_is_just_environ():
    with environ(PODRUN_RUN_ID="x"):
        env = load_env("/nonexistent/podrun.env")
        assert env["PODRUN_RUN_ID"] == "x"
        assert env == dict(os.environ)


# --------------------------------------------------------------------------
# INV-18 checkpoints
# --------------------------------------------------------------------------

def test_inv18_step_dir_lands_before_latest_pointer():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, sink = make_run(tmp)
        src = make_payload(tmp, "a")
        replaced: List[str] = []
        real_replace = os.replace

        def recording_replace(a, b, *args, **kw):
            replaced.append(Path(b).name)
            return real_replace(a, b, *args, **kw)

        with patched(os, "replace", recording_replace):
            out = run.checkpoint(src, step=3)

        assert out == run.ckpt_dir / "step-3"
        assert (out / "sub" / "opt.bin").read_bytes() == b"a"
        assert "step-3" in replaced and "latest" in replaced, replaced
        assert replaced.index("step-3") < replaced.index("latest"), (
            f"INV-18: latest must be replaced after the step dir: {replaced}")
        assert (run.ckpt_dir / "latest").read_text().strip() == "step-3"
        assert tmp_entries(run.podrun_dir) == [], "no tmp files may remain"
        pushes = [rel for op, rel in sink.ops if op == "push"]
        assert pushes[:2] == ["ckpt/step-3", "ckpt/latest"], pushes
        assert "status.json" in pushes
        st = json.loads(run.status_path.read_text())
        assert st["step"] == 3 and st["last_checkpoint"] == "step-3"


def test_inv18_rewriting_same_step_replaces_payload():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, _ = make_run(tmp)
        run.checkpoint(make_payload(tmp, "one"), step=5)
        run.checkpoint(make_payload(tmp, "two"), step=5)
        assert (run.ckpt_dir / "step-5" / "sub" / "opt.bin").read_bytes() == b"two"
        assert tmp_entries(run.podrun_dir) == []


def test_inv18_file_checkpoint_round_trips():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, _ = make_run(tmp)
        src = tmp / "model.pt"
        src.write_bytes(b"\x00\x01")
        out = run.checkpoint(str(src), step=1)
        assert out.is_file() and out.read_bytes() == b"\x00\x01"
        assert run.latest_checkpoint() == out


def test_inv18_keep_last_prunes_but_never_the_pointed_step():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, _ = make_run(tmp)
        src = make_payload(tmp, "p")
        for step in (1, 2, 3):
            run.checkpoint(src, step=step, keep_last=2)
        names = sorted(p.name for p in run.ckpt_dir.iterdir() if p.name.startswith("step-"))
        assert names == ["step-2", "step-3"], names

        # A stray, higher-numbered dir outranks the one just written, but the
        # pointed-at step must survive pruning regardless.
        (run.ckpt_dir / "step-100").mkdir()
        run.checkpoint(src, step=4, keep_last=1)
        assert (run.ckpt_dir / "latest").read_text().strip() == "step-4"
        assert (run.ckpt_dir / "step-4").is_dir(), "latest target pruned"
        assert (run.ckpt_dir / "step-100").is_dir(), "newest by number kept"
        assert not (run.ckpt_dir / "step-3").exists()
        assert not (run.ckpt_dir / "step-2").exists()


# --------------------------------------------------------------------------
# INV-19 never raise into user code
# --------------------------------------------------------------------------

def test_inv19_push_failures_are_swallowed_and_local_state_still_written():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, sink = make_run(tmp, sink=RecordingSink(raise_on=("push",)))
        run.out_dir.mkdir(parents=True)

        run.heartbeat()
        assert run.heartbeat_path.exists()

        run.status(phase="training", loss=0.5)
        assert json.loads(run.status_path.read_text())["loss"] == 0.5

        out = run.checkpoint(make_payload(tmp, "x"), step=10)
        assert out.is_dir()
        assert (run.ckpt_dir / "latest").read_text().strip() == "step-10"

        run.done(metrics={"acc": 0.9})
        st = json.loads(run.status_path.read_text())
        assert st["phase"] == "done" and st["metrics"] == {"acc": 0.9}

        run.fail("boom")
        assert json.loads(run.status_path.read_text())["phase"] == "failed"

        assert ("push", "ckpt/step-10") in sink.ops and ("push", "out") in sink.ops
        assert tmp_entries(run.podrun_dir) == []


def test_inv19_pull_failure_returns_none():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, sink = make_run(tmp, sink=RecordingSink(raise_on=("pull",)))
        assert run.latest_checkpoint() is None
        assert ("pull", "ckpt/latest") in sink.ops


def test_inv19_heartbeat_survives_local_fs_error():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, _ = make_run(tmp)
        # Make the heartbeat path un-touchable: a directory in its place.
        run.heartbeat_path.mkdir()
        run.heartbeat()  # must not raise
        run.status(x=1)  # must not raise either


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------

def test_status_merges_fields_and_writes_atomically():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, sink = make_run(tmp)
        run.status(phase="training", step=1)
        run.status(loss=0.25)
        doc = json.loads(run.status_path.read_text())
        assert doc["phase"] == "training" and doc["step"] == 1 and doc["loss"] == 0.25
        assert doc["run_id"] == "r-test"
        assert isinstance(doc["updated"], float)
        assert doc["heartbeat"] is not None
        assert abs(doc["heartbeat"] - os.stat(run.heartbeat_path).st_mtime) < 1e-6
        assert tmp_entries(run.podrun_dir) == []
        assert sink.ops.count(("push", "status.json")) == 2

        # Corrupt file: start fresh rather than raise.
        run.status_path.write_text("{not json")
        run.status(step=2)
        assert json.loads(run.status_path.read_text())["step"] == 2


def test_status_tolerates_unserialisable_fields():
    with tempfile.TemporaryDirectory() as d:
        run, _ = make_run(Path(d))
        run.status(when=object())  # INV-19: never raise
        assert json.loads(run.status_path.read_text())["run_id"] == "r-test"


# --------------------------------------------------------------------------
# latest_checkpoint
# --------------------------------------------------------------------------

def test_latest_checkpoint_local_when_present():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        run, sink = make_run(tmp)
        assert run.latest_checkpoint() is None  # nothing local, nothing remote
        out = run.checkpoint(make_payload(tmp, "l"), step=7)
        sink.ops.clear()
        assert run.latest_checkpoint() == out
        assert sink.ops == [], "no pull when present locally"


def test_latest_checkpoint_pulls_when_absent():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sink = RecordingSink()
        sink.remote["ckpt/latest"] = "step-42\n"
        sink.remote["ckpt/step-42"] = {"weights.bin": "w", "meta.json": "{}"}
        run, _ = make_run(tmp, sink=sink)
        got = run.latest_checkpoint()
        assert got == run.ckpt_dir / "step-42", got
        assert (got / "weights.bin").read_text() == "w"
        assert [rel for op, rel in sink.ops if op == "pull"] == ["ckpt/latest", "ckpt/step-42"]

        # Pointer present remotely but the payload is not: None, no empty dir.
        sink2 = RecordingSink()
        sink2.remote["ckpt/latest"] = "step-9"
        run2, _ = make_run(tmp / "second", sink=sink2)
        assert run2.latest_checkpoint() is None
        assert not (run2.ckpt_dir / "step-9").exists()


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------

def test_run_with_empty_env_uses_dot_podrun_under_cwd():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d).resolve()
        with chdir(tmp):
            run = Run(env={})
            assert run.podrun_dir.resolve() == tmp / ".podrun"
            assert run.ckpt_dir.is_dir()
            assert run.run_id
            assert isinstance(run.workdir, Path)
            assert isinstance(run.data_dir, Path) and isinstance(run.out_dir, Path)
            assert isinstance(run.cache_dir, Path)
            assert isinstance(run._sink, runmod.NullSink)
            run.heartbeat()
            run.status(phase="local")
            assert (tmp / ".podrun" / "status.json").exists()


def test_sink_from_env_selection():
    assert isinstance(runmod.sink_from_env({}), runmod.NullSink)
    assert isinstance(runmod.sink_from_env({"PODRUN_STORE": "ssh"}), runmod.NullSink)
    assert isinstance(runmod.sink_from_env({"PODRUN_STORE": "hf"}), runmod.NullSink), "no bucket -> degrade"
    s = runmod.sink_from_env({"PODRUN_STORE": "hf", "PODRUN_HF_BUCKET": "o/n",
                              "PODRUN_HF_PREFIX": "podrun/r1", "HF_TOKEN": "t"})
    assert isinstance(s, runmod.HfBucketSink)
    assert s._uri("ckpt/latest") == "hf://buckets/o/n/podrun/r1/ckpt/latest"
    s2 = runmod.sink_from_env({"PODRUN_STORE": "hf", "PODRUN_HF_BUCKET": "o/n", "PODRUN_RUN_ID": "r9"})
    assert s2._uri("out") == "hf://buckets/o/n/podrun/r9/out"


def test_hf_sink_invokes_hf_cli_with_token():
    calls: List[Tuple[List[str], Optional[str]]] = []

    def fake_run(args, check, env):
        calls.append((list(args), env.get("HF_TOKEN")))

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / "dir").mkdir()
        (tmp / "f").write_text("x")
        s = runmod.HfBucketSink("o/n", "p", token="tok")
        with patched(runmod.subprocess, "run", fake_run):
            s.push(tmp / "dir", "ckpt/step-1")
            s.push(tmp / "f", "ckpt/latest")
            s.pull("ckpt/latest", tmp / "new-latest")
            s.pull("ckpt/step-1", tmp / "dir")
    assert calls[0][0][:3] == ["hf", "buckets", "sync"] and calls[0][1] == "tok"
    assert calls[1][0][:3] == ["hf", "buckets", "cp"]
    assert calls[2][0][:3] == ["hf", "buckets", "cp"]
    assert calls[3][0][:3] == ["hf", "buckets", "sync"]
    assert calls[0][0][-1] == "hf://buckets/o/n/p/ckpt/step-1"


# --------------------------------------------------------------------------
# INV-20 watchdog
# --------------------------------------------------------------------------

def test_watchdog_decide_table():
    ML, IT = 720 * 60.0, 30 * 60.0
    cases = [
        # now, started, hb, expected
        (1000.0, 1000.0, 1000.0, None),                    # fresh
        (1000.0 + IT - 1, 1000.0, 1000.0 + IT - 2, None),   # just under idle
        (1000.0 + IT, 1000.0, 1000.0, "idle"),              # boundary >=
        (1000.0 + IT + 5, 1000.0, 1000.0, "idle"),
        (1000.0 + IT - 1, 1000.0, None, None),              # grace not over
        (1000.0 + IT, 1000.0, None, "no-heartbeat"),        # boundary >=
        (1000.0 + ML, 1000.0, 1000.0 + ML, "max-lifetime"),  # fresh hb, still dies
        (1000.0 + ML, 1000.0, None, "max-lifetime"),        # lifetime beats no-hb
        (1000.0 + ML - 1, 1000.0, 1000.0 + ML - 2, None),
    ]
    for now, started, hb, expected in cases:
        got = wd.decide(now, started, hb, ML, IT)
        assert got == expected, f"decide(now={now}, started={started}, hb={hb}) = {got!r}, want {expected!r}"


class FakeProvider:
    def __init__(self, cfg: dict, exc: Optional[BaseException] = None, fail_times: int = 0):
        self.cfg = cfg
        self.exc = exc
        self.fail_times = fail_times
        self.released: List[str] = []

    def release(self, machine_id: str) -> None:
        self.released.append(machine_id)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ProviderError(503, "flaky")
        if self.exc is not None:
            raise self.exc


@contextlib.contextmanager
def watchdog_fixture(tmp: Path, provider: FakeProvider, *, now: float, hb_age: Optional[float],
                     started_ago: float = 60.0, **env_extra: Optional[str]):
    """Env + monkeypatches for one `main(once=True)` call."""
    podrun_dir = tmp / "podrun"
    podrun_dir.mkdir(exist_ok=True)
    hb = podrun_dir / "heartbeat"
    if hb_age is None:
        if hb.exists():
            hb.unlink()
    else:
        hb.write_text("")
        os.utime(hb, (now - hb_age, now - hb_age))
    seen_cfg: List[Tuple[str, dict]] = []

    def fake_get_provider(name: str, cfg: dict):
        seen_cfg.append((name, cfg))
        if name not in ("runpod", "lambda"):
            raise ProviderError(0, "unknown")
        return provider

    env = dict(
        PODRUN_PROVIDER="runpod", PODRUN_MACHINE_ID="m-123", PODRUN_PROVIDER_TOKEN="tok",
        PODRUN_PODRUN=str(podrun_dir), PODRUN_HEARTBEAT=str(hb),
        PODRUN_STARTED=str(now - started_ago), PODRUN_MAX_LIFETIME_MIN="720",
        PODRUN_IDLE_TIMEOUT_MIN="30", PODRUN_WATCHDOG_POLL_SEC="1",
    )
    env.update(env_extra)
    with environ(**env), patched(wd, "get_provider", fake_get_provider), \
            patched(wd, "_now", lambda: now), patched(wd, "_sleep", lambda s: None):
        yield seen_cfg


def test_watchdog_fresh_heartbeat_does_not_terminate():
    with tempfile.TemporaryDirectory() as d:
        prov = FakeProvider({})
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=5.0):
            assert wd.main(once=True) == 0
        assert prov.released == []
        log = (Path(d) / "podrun" / "watchdog.log").read_text()
        assert "up:" in log and "terminating" not in log


def test_watchdog_stale_heartbeat_releases_machine():
    with tempfile.TemporaryDirectory() as d:
        prov = FakeProvider({})
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0) as seen:
            assert wd.main(once=True) == 0
        assert prov.released == ["m-123"]
        assert seen == [("runpod", {"api_key": "tok"})]
        log = (Path(d) / "podrun" / "watchdog.log").read_text()
        assert "reason=idle" in log and "release m-123" in log


def test_watchdog_no_heartbeat_after_grace_and_max_lifetime():
    with tempfile.TemporaryDirectory() as d:
        prov = FakeProvider({})
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=None, started_ago=31 * 60.0):
            assert wd.main(once=True) == 0
        assert prov.released == ["m-123"]
        prov2 = FakeProvider({})
        with watchdog_fixture(Path(d), prov2, now=10_000.0, hb_age=1.0, started_ago=720 * 60.0):
            assert wd.main(once=True) == 0
        assert prov2.released == ["m-123"]
        assert "reason=max-lifetime" in (Path(d) / "podrun" / "watchdog.log").read_text()


def test_watchdog_missing_token_is_config_error_and_never_terminates():
    with tempfile.TemporaryDirectory() as d:
        prov = FakeProvider({})
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0, PODRUN_PROVIDER_TOKEN=None):
            assert wd.main(once=True) == 2
        assert prov.released == []
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0, PODRUN_MACHINE_ID=""):
            assert wd.main(once=True) == 2
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0, PODRUN_PROVIDER="nope"):
            assert wd.main(once=True) == 2
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0, PODRUN_IDLE_TIMEOUT_MIN="abc"):
            assert wd.main(once=True) == 2
        assert prov.released == []
        assert "misconfigured" in (Path(d) / "podrun" / "watchdog.log").read_text()


def test_watchdog_not_found_counts_as_success():
    with tempfile.TemporaryDirectory() as d:
        prov = FakeProvider({}, exc=NotFound(404, "gone"))
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0):
            assert wd.main(once=True) == 0
        assert prov.released == ["m-123"]
        assert "already gone" in (Path(d) / "podrun" / "watchdog.log").read_text()


def test_watchdog_retries_then_gives_up():
    with tempfile.TemporaryDirectory() as d:
        prov = FakeProvider({}, fail_times=2)
        with watchdog_fixture(Path(d), prov, now=10_000.0, hb_age=31 * 60.0):
            assert wd.main(once=True) == 0
        assert prov.released == ["m-123"] * 3, "two failures then success"

        prov2 = FakeProvider({}, fail_times=99)
        with watchdog_fixture(Path(d), prov2, now=10_000.0, hb_age=31 * 60.0):
            assert wd.main(once=True) == 1
        assert len(prov2.released) == 5
        assert "GIVING UP" in (Path(d) / "podrun" / "watchdog.log").read_text()


def test_inv20_watchdog_does_not_import_client_run():
    # Static: no import statement in the module names the client.
    src = (REPO / "podrun" / "client" / "watchdog.py").read_text()
    imports = [ln.strip() for ln in src.splitlines() if ln.strip().startswith(("import ", "from "))]
    for ln in imports:
        assert not ln.startswith(("from .", "from podrun.client", "import podrun.client")), (
            f"watchdog.py must not import the client: {ln!r}")

    # Dynamic: import the module with the package's __init__ bypassed (the
    # package init re-exports Run for user convenience) and confirm that
    # nothing the watchdog pulls in is podrun.client.run.
    code = textwrap.dedent(f"""
        import sys, types
        sys.path.insert(0, {str(REPO)!r})
        pkg = types.ModuleType("podrun.client")
        pkg.__path__ = [{str(REPO / "podrun" / "client")!r}]
        import podrun
        sys.modules["podrun.client"] = pkg
        import podrun.client.watchdog
        mods = sorted(m for m in sys.modules if m.startswith("podrun"))
        assert "podrun.client.run" not in mods, mods
        assert "podrun.providers" in mods, mods
        print("ok")
    """)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr


def test_watchdog_entrypoint_exits_2_on_config_error():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PODRUN_")}
    res = subprocess.run([sys.executable, "-m", "podrun.client.watchdog"], cwd=str(REPO),
                         env=env, capture_output=True, text=True)
    assert res.returncode == 2, (res.returncode, res.stderr)
    assert "misconfigured" in res.stderr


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
