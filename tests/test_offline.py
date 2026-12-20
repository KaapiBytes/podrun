"""End-to-end CLI tests with fakes: no account, no network, no money.

`podrun.cli.main([...])` is driven exactly as `run.py` would, against a temp
config and a temp job, with the provider, the store and the ssh transport
replaced by in-memory fakes that record what they were asked to do. The
session, state file, job loader, script builders and staging code are the
real ones. Every test names the invariant it guards (docs/INVARIANTS.md).

Run with:  python3 -m pytest tests/ -q      (or python3 tests/test_offline.py)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# Point the state file at a temp path *before* importing state.
_STATE_DIR = tempfile.mkdtemp(prefix="podrun-test-cli-")
os.environ["PODRUN_STATE_FILE"] = str(Path(_STATE_DIR) / "state.json")
os.environ["FAKE_API_KEY"] = "fake-token-123"

from podrun import cli                                              # noqa: E402
from podrun.core import session, state                              # noqa: E402
from podrun.core.jobspec import load_job                            # noqa: E402
from podrun.core.scripts import build_setup_script                  # noqa: E402
from podrun.core.transport import RemoteError                       # noqa: E402
from podrun.core.types import (NAME_PREFIX, TAG_OWNER_KEY, TAG_OWNER_VALUE,  # noqa: E402
                               Endpoint, Layout, Machine, MachineReq, Offer,
                               Phase)
from podrun.providers import NotFound, Provider                      # noqa: E402
from podrun.stores import Store                                     # noqa: E402

EP = Endpoint(host="10.0.0.1", port=22, user="root")

# ---------------------------------------------------------------- fakes

_PHASES = {"booting": Phase.BOOTING, "running": Phase.READY,
           "error": Phase.FAILED, "terminated": Phase.GONE}


class FakeProvider:
    """In-memory Provider. Machines come up READY with an endpoint on the
    first describe, so a run needs no clock. Appends to `events` so tests
    can assert ordering against the store and the remote."""

    name = "fake"

    def __init__(self, events: List[str], *, blockers: Optional[List[str]] = None):
        self.events = events
        self.blockers = list(blockers or [])
        self.machines: Dict[str, Machine] = {}
        self.acquire_calls: List[dict] = []
        self.released: List[str] = []
        self.offers = [Offer(provider=self.name, gpu="A4000", region="us", price_per_hour=0.2,
                             payload={"gpu": "A4000"})]
        self._seq = 0

    def add_machine(self, machine_id: str, *, name: Optional[str] = None,
                    tags: Optional[dict] = None, status: str = "running") -> Machine:
        m = Machine(provider=self.name, id=machine_id, name=name or (NAME_PREFIX + machine_id),
                    status=status, tags=dict(tags or {}), price_per_hour=0.2)
        self.machines[machine_id] = m
        return m

    # Protocol
    def preflight(self) -> List[str]:
        return list(self.blockers)

    def candidates(self, req: MachineReq) -> List[Offer]:
        return list(self.offers)

    def acquire(self, offer, *, name, tags, env, user_data) -> Machine:
        self.events.append("acquire")
        self.acquire_calls.append({"offer": offer, "name": name, "tags": dict(tags),
                                   "env": dict(env), "user_data": user_data})
        self._seq += 1
        mid = f"m{self._seq}"
        m = Machine(provider=self.name, id=mid, name=name, status="running", region=offer.region,
                    tags=dict(tags), price_per_hour=offer.price_per_hour, raw={"endpoint": EP})
        self.machines[mid] = m
        return m

    def describe(self, machine_id: str) -> Machine:
        m = self.machines.get(machine_id)
        if m is None:
            raise NotFound(404, f"machine {machine_id} not found")
        return m

    def phase(self, machine: Machine) -> Phase:
        return _PHASES.get(machine.status, Phase.BOOTING)

    def endpoint(self, machine: Machine) -> Optional[Endpoint]:
        return machine.raw.get("endpoint")

    def release(self, machine_id: str) -> None:
        self.events.append("release")
        if machine_id not in self.machines:
            raise NotFound(404, f"machine {machine_id} not found")
        self.released.append(machine_id)
        self.machines[machine_id].status = "terminated"

    def list_owned(self, tracked_ids: List[str]) -> List[Machine]:
        tracked = set(tracked_ids)
        return [m for m in self.machines.values()
                if m.tags.get(TAG_OWNER_KEY) == TAG_OWNER_VALUE
                or m.name.startswith(NAME_PREFIX) or m.id in tracked]

    def catalog(self) -> List[dict]:
        return [{"id": o.gpu, "price_per_hour": o.price_per_hour, "gpus": 1,
                 "vram_gb": 16, "regions": [o.region]} for o in self.offers]


class FakeStore:
    """Records stage/collect and can impersonate either store shape:
    `ssh` (no save_cmd, collect needs the remote) or `hf` (save_cmd on the
    instance, secret env, collect without a remote)."""

    def __init__(self, name: str, events: List[str]):
        self.name = name
        self.events = events
        self.stage_calls: List[dict] = []
        self.collect_calls: List[dict] = []

    def stage(self, remote, inputs, layout, *, force=False):
        self.events.append("stage")
        self.stage_calls.append({"remote": remote, "inputs": list(inputs), "force": force})

    def setup_cmd(self):
        return "echo store-setup" if self.name == "hf" else None

    def instance_env(self, run_id):
        return {"PODRUN_STORE": self.name, "PODRUN_FAKE_PREFIX": f"runs/{run_id}"}

    def secret_env_keys(self):
        return ["HF_TOKEN"] if self.name == "hf" else []

    def save_cmd(self, layout, outputs, run_id):
        return 'echo "save to bucket"' if self.name == "hf" else None

    def collect(self, remote, outputs, layout, run_id, local_dir):
        self.events.append("collect")
        self.collect_calls.append({"remote": remote, "outputs": list(outputs),
                                   "run_id": run_id, "local_dir": Path(local_dir)})
        return [Path(local_dir) / o.src for o in outputs]


class FakeRemote:
    """Stands in for core.transport.Remote. `run` classifies each script by
    the section banner the script builders emit, so the recorded event list
    reads like the pipeline. `fail_on` makes one step raise RemoteError."""

    def __init__(self, host, port, username, identity=None, connect_timeout=15, *,
                 events: List[str], fail_on: Optional[str] = None):
        self.host, self.port, self.username, self.identity = host, port, username, identity
        self.events = events
        self.fail_on = fail_on
        self.scripts: List[str] = []
        self.uploads: List[tuple] = []
        self.downloads: List[tuple] = []

    def describe(self) -> str:
        return f"ssh -p {self.port} {self.username}@{self.host}"

    def probe(self) -> bool:
        return True

    @staticmethod
    def _classify(script: str) -> str:
        for needle, label in (("--- watchdog ---", "watchdog"), ("--- verify:", "verify"),
                              ("--- save outputs ---", "save"), ("--- python / torch ---", "setup"),
                              ("--- source:", "source"), ("--- run:", "run"), ("--- launch detached:", "run"),
                              ("---PODRUN-PROBE---", "probe")):
            if needle in script:
                return label
        return "other"

    def run(self, script: str, stream: bool = True, check: bool = True) -> int:
        label = self._classify(script)
        self.scripts.append(script)
        self.events.append(label)
        if self.fail_on == label:
            raise RemoteError(f"remote command failed (exit 1) [{label}]")
        return 0

    def capture(self, script: str) -> str:
        self.scripts.append(script)
        self.events.append(self._classify(script))
        return ""

    def upload_dir(self, local, remote_dir, excludes=()):
        label = "upload_podrun" if remote_dir.endswith("/pkg/podrun") else "upload_code"
        self.uploads.append((Path(local), remote_dir, tuple(excludes)))
        self.events.append(label)

    def download_files(self, remote_dir, names, local_dir):
        self.downloads.append((remote_dir, list(names), Path(local_dir)))
        self.events.append("download")


assert isinstance(FakeProvider([]), Provider), "FakeProvider must satisfy the Protocol"
assert isinstance(FakeStore("ssh", []), Store), "FakeStore must satisfy the Protocol"


# ---------------------------------------------------------------- harness


class Harness:
    """A temp workspace: config, job, code dir, input dir, plus the
    monkeypatches that route cli.main at the fakes. Use as a context manager."""

    def __init__(self, *, store: str = "ssh", mode: str = "attached", blockers=None,
                 fail_on: Optional[str] = None, inputs: Optional[List[dict]] = None):
        self.store_name = store
        self.mode = mode
        self.blockers = blockers
        self.fail_on = fail_on
        self.inputs_override = inputs
        self.events: List[str] = []

    def __enter__(self) -> "Harness":
        self._td = tempfile.TemporaryDirectory(prefix="podrun-cli-")
        td = Path(self._td.name)
        self.td = td
        (td / "code").mkdir()
        (td / "code" / "train.py").write_text("print('hi')\n")
        (td / "code" / "hf_token.txt").write_text("SECRET\n")   # must never ship (INV-15)
        (td / "input").mkdir()
        (td / "input" / "a.parquet").write_bytes(b"A" * 32)
        self.local_out = td / "out"

        if self.inputs_override is not None:
            inputs = self.inputs_override
        elif self.store_name == "hf":
            inputs = [{"ref": "hf://datasets/acme/data@abc123/imgs", "dest": "imgs"}]
        else:
            inputs = [{"ref": str(td / "input"), "dest": "in"}]

        self.job_path = td / "job.json"
        self.job_path.write_text(json.dumps({
            "name": "t job",
            "mode": self.mode,
            "code": {"local": str(td / "code")},
            "inputs": inputs,
            "outputs": [{"src": "result_{tag}.parquet", "ref": "runs/{run_id}/"}],
            "setup": "echo setup",
            "run": "python train.py --tag {tag}",
            "verify": "test -s {out}/result_{tag}.parquet",
            "vars": {"tag": "x1"},
            "watchdog": {"max_lifetime_min": 60, "idle_timeout_min": 10},
            "machine": {"gpu": "A4000", "disk_gb": 15},
        }))
        self.config_path = td / "config.json"
        self.config_path.write_text(json.dumps({
            "_comment": "ignored",
            "provider": "fake",
            "store": self.store_name,
            "instance_root": "/ws",
            "machine": {"gpu": "SHOULD-BE-OVERRIDDEN", "image": "img:1", "volume_gb": 20},
            "providers": {"fake": {"_note": "ignored", "cloud": "COMMUNITY"}},
            "stores": {"ssh": {"local_out": str(self.local_out)},
                       "hf": {"bucket": "acme/b", "local_out": str(self.local_out)}},
        }))

        self.provider = FakeProvider(self.events, blockers=self.blockers)
        self.store = FakeStore(self.store_name, self.events)
        self.remotes: List[FakeRemote] = []
        self.provider_requests: List[tuple] = []
        self.store_requests: List[tuple] = []

        def fake_get_provider(name, cfg):
            self.provider_requests.append((name, dict(cfg)))
            return self.provider

        def fake_get_store(name, cfg):
            self.store_requests.append((name, dict(cfg)))
            self.store.name = name
            return self.store

        def fake_remote(host, port, username, identity=None, connect_timeout=15):
            r = FakeRemote(host, port, username, identity, connect_timeout,
                           events=self.events, fail_on=self.fail_on)
            self.remotes.append(r)
            return r

        self._saved = (cli.get_provider, cli.get_store, cli.Remote, session._sleep,
                       cli.provider_names)
        cli.get_provider = fake_get_provider
        cli.get_store = fake_get_store
        cli.Remote = fake_remote
        session._sleep = lambda s: None
        cli.provider_names = lambda: ["fake", "lambda", "runpod"]
        _reset_state()
        return self

    def __exit__(self, *exc):
        cli.get_provider, cli.get_store, cli.Remote, session._sleep, cli.provider_names = self._saved
        self._td.cleanup()
        return False

    def main(self, *argv: str) -> "Result":
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--config", str(self.config_path), *argv])
        return Result(code, out.getvalue(), err.getvalue())

    def run(self, *extra: str) -> "Result":
        return self.main("run", str(self.job_path), "--yes", *extra)


class Result:
    def __init__(self, code: int, out: str, err: str):
        self.code, self.out, self.err = code, out, err

    @property
    def text(self) -> str:
        return self.out + self.err


def _reset_state() -> None:
    try:
        os.remove(os.environ["PODRUN_STATE_FILE"])
    except OSError:
        pass


def _state_rows() -> List[dict]:
    try:
        return json.loads(Path(os.environ["PODRUN_STATE_FILE"]).read_text())
    except (OSError, ValueError):
        return []


@contextlib.contextmanager
def _env(**kv: Optional[str]):
    saved = {k: os.environ.get(k) for k in kv}
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- dry run


def test_dry_run_creates_nothing_and_needs_no_provider():
    with Harness() as h:
        with _env(FAKE_API_KEY=None):   # offline: an API key must not be needed
            res = h.run("--dry-run")
        assert res.code == 0, res.text
        assert "PLAN" in res.out and "nothing created, nothing billed" in res.out
        assert h.provider_requests == [], "dry-run must not even construct a provider"
        assert h.provider.acquire_calls == []
        assert "A4000 x1" in res.out, "job's machine.gpu must override the config's"
        assert "15 GB container + 20 GB volume" in res.out, "per-field overlay: job disk, config volume"
        assert "->  /ws/t job" in res.out, "instance_root from config feeds the layout"


def test_dry_run_reports_missing_ssh_inputs_with_exit_2():
    with Harness(inputs=[{"ref": "/definitely/not/here", "dest": "x"}]) as h:
        res = h.run("--dry-run")
        assert res.code == 2, res.text
        assert "/definitely/not/here" in res.out
        assert h.provider.acquire_calls == []


def test_dry_run_hf_validates_refs_offline():
    with Harness(store="hf", inputs=[{"ref": "hf://datasets/acme/data/no-revision", "dest": "x"}]) as h:
        with _env(HF_TOKEN=None):
            res = h.run("--dry-run")
        assert res.code == 2, res.text
        assert "revision" in res.out
    with Harness(store="hf") as h:
        with _env(HF_TOKEN=None):
            res = h.run("--dry-run")
        assert res.code == 0, res.text
        assert "HF_TOKEN" in res.out, "dry-run should warn that the secret is unset"


# ---------------------------------------------------------------- refusals before spend


def test_inv1_preflight_blocker_refuses_before_acquire():
    with Harness(blockers=["No SSH key registered"]) as h:
        res = h.run()
        assert res.code == 2, res.text
        assert "REFUSING TO CREATE A MACHINE" in res.err and "No SSH key registered" in res.err
        assert h.provider.acquire_calls == [], "INV-1: blockers mean acquire is never called"
        assert _state_rows() == []


def test_missing_ssh_input_refuses_before_acquire():
    with Harness(inputs=[{"ref": "/definitely/not/here", "dest": "x"}]) as h:
        res = h.run()
        assert res.code == 2, res.text
        assert "REFUSING TO CREATE A MACHINE" in res.err
        assert h.provider.acquire_calls == []


def test_inv15_missing_secret_fails_before_acquire():
    with Harness(store="hf") as h:
        with _env(HF_TOKEN=None):
            res = h.run()
        assert res.code == 1, res.text
        assert "HF_TOKEN" in res.err
        assert h.provider.acquire_calls == [], "INV-15: no secret, no machine"
        assert "acquire" not in h.events


def test_missing_api_key_names_the_env_var():
    with Harness() as h:
        with _env(FAKE_API_KEY=None):
            res = h.run()
        assert res.code == 1
        assert "FAKE_API_KEY" in res.err
        assert h.provider.acquire_calls == []


def test_confirmation_prompt_aborts_without_a_tty():
    with Harness() as h:
        saved, sys.stdin = sys.stdin, io.StringIO("")
        try:
            res = h.main("run", str(h.job_path))   # no --yes: input() hits EOF
        finally:
            sys.stdin = saved
        assert res.code == 1, res.text
        assert "--yes" in res.out
        assert h.provider.acquire_calls == []


# ---------------------------------------------------------------- attached


def test_attached_happy_path_order_and_single_release():
    with Harness() as h:
        res = h.run()
        assert res.code == 0, res.text
        assert h.events == ["acquire", "upload_podrun", "upload_code", "stage", "setup", "run",
                            "verify", "collect", "release"], h.events
        assert h.provider.released == ["m1"], "INV-6: released exactly once"
        assert _state_rows() == [], "state forgets a released machine"
        # ssh store: collect happened with the live remote, inside the session (INV-17)
        assert h.store.collect_calls[0]["remote"] is h.remotes[0]
        assert h.store.collect_calls[0]["local_dir"] == h.local_out
        assert h.store.collect_calls[0]["outputs"][0].src == "result_x1.parquet", "outputs rendered"
        # INV-15 / least privilege: attached runs get no provider token
        env = h.provider.acquire_calls[0]["env"]
        assert "PODRUN_PROVIDER_TOKEN" not in env and "PODRUN_PROVIDER" not in env
        assert env["PODRUN_STORE"] == "ssh" and env["PODRUN_RUN_ID"].startswith("t-job-")
        # INV-15: the secret-looking file in the code dir is excluded from the upload
        code_upload = [u for u in h.remotes[0].uploads if u[1] == "/ws/t job"][0]
        assert "hf_token*" in code_upload[2]
        assert "Done in" in res.out


def test_attached_failure_still_releases():
    with Harness(fail_on="run") as h:
        res = h.run()
        assert res.code == 1, res.text
        assert "ERROR" in res.err
        assert h.provider.released == ["m1"], "INV-6: release on exception"
        assert "verify" not in h.events and "collect" not in h.events
        assert _state_rows() == []


def test_source_failure_prevents_workload_and_releases():
    with Harness(fail_on="source") as h:
        spec = json.loads(h.job_path.read_text())
        spec.update(source="false", inputs=[])
        h.job_path.write_text(json.dumps(spec))
        assert h.run().code == 1
        assert h.events[-3:] == ["setup", "source", "release"]
        assert "run" not in h.events


def test_checksum_failure_retries_then_releases_without_publishing():
    with Harness() as h:
        spec = json.loads(h.job_path.read_text())
        spec.pop("outputs")
        spec.update(sinks=[{"src": "weights"}, {"src": "SHA256SUMS"}], sink_manifest="SHA256SUMS")
        h.job_path.write_text(json.dumps(spec))

        def corrupt_download(remote, outputs, layout, run_id, local_dir):
            h.events.append("collect")
            (local_dir / "weights").write_bytes(b"partial")
            (local_dir / "SHA256SUMS").write_text("0" * 64 + "  weights\n")
            return [local_dir / o.src for o in outputs]

        h.store.collect = corrupt_download
        res = h.run()
        assert res.code == 1 and "SHA-256 mismatch" in res.err
        assert h.events[-3:] == ["collect", "collect", "release"]
        assert list(h.local_out.iterdir()) == []


def test_verified_sinks_published_before_release():
    import hashlib
    with Harness() as h:
        spec = json.loads(h.job_path.read_text())
        spec.pop("outputs")
        spec.update(sinks=[{"src": "index/weights"}, {"src": "index/SHA256SUMS"}],
                    sink_manifest="index/SHA256SUMS")
        h.job_path.write_text(json.dumps(spec))

        def download(remote, outputs, layout, run_id, local_dir):
            h.events.append("collect")
            (local_dir / "index").mkdir()
            (local_dir / "index/weights").write_bytes(b"result")
            checksum = hashlib.sha256(b"result").hexdigest()
            (local_dir / "index/SHA256SUMS").write_text(checksum + "  weights\n")
            return [local_dir / o.src for o in outputs]

        release = h.provider.release
        def release_after_verification(machine_id):
            assert (h.local_out / "index/weights").read_bytes() == b"result"
            assert (h.local_out / "index/SHA256SUMS").is_file()
            release(machine_id)

        h.store.collect = download
        h.provider.release = release_after_verification
        res = h.run()
        assert res.code == 0, res.text
        assert h.events[-2:] == ["collect", "release"]
        assert "Verified SHA-256" in res.out


def test_release_failure_never_reports_success():
    with Harness() as h:
        def unavailable(machine_id):
            raise ProviderError(503, "unavailable")
        h.provider.release = unavailable
        res = h.run()
        assert res.code == 1 and "termination" in res.err and "Done in" not in res.out


def test_keep_alive_is_the_only_opt_out_and_prints_the_kill_command():
    with Harness() as h:
        res = h.run("--keep-alive")
        assert res.code == 0, res.text
        assert h.provider.released == []
        assert "python3 run.py kill m1" in res.out
        assert [r["machine_id"] for r in _state_rows()] == ["m1"], "kept machine stays tracked"


def test_skip_verify():
    with Harness() as h:
        res = h.run("--skip-verify")
        assert res.code == 0, res.text
        assert "verify" not in h.events


# ---------------------------------------------------------------- detached


def test_inv7_detached_installs_watchdog_and_does_not_release():
    with Harness(mode="detached") as h:
        res = h.run()
        assert res.code == 0, res.text
        assert h.events == ["acquire", "upload_podrun", "upload_code", "stage", "setup", "run",
                            "watchdog"], h.events
        assert h.provider.released == [], "INV-7: a detached run leaves the machine"
        rows = _state_rows()
        assert len(rows) == 1 and rows[0]["machine_id"] == "m1" and rows[0]["mode"] == "detached"
        assert rows[0]["extra"]["detached"] is True and rows[0]["extra"]["layout"]["workdir"] == "/ws/t job"
        env = h.provider.acquire_calls[0]["env"]
        assert env["PODRUN_PROVIDER_TOKEN"] == "fake-token-123", "watchdog needs the token to self-terminate"
        assert env["PODRUN_PROVIDER"] == "fake"
        wd = [s for s in h.remotes[0].scripts if "--- watchdog ---" in s][0]
        assert "PODRUN_MAX_LIFETIME_MIN=60" in wd and "PODRUN_IDLE_TIMEOUT_MIN=10" in wd
        assert "PODRUN_MACHINE_ID=m1" in wd
        assert "run.py status" in res.out


def test_detach_flag_on_an_attached_job():
    with Harness() as h:
        res = h.run("--detach")
        assert res.code == 0, res.text
        assert "watchdog" in h.events and h.provider.released == []


def test_inv7_failed_watchdog_falls_back_to_release():
    with Harness(mode="detached", fail_on="watchdog") as h:
        res = h.run()
        assert res.code == 1, res.text
        assert h.provider.released == ["m1"], "INV-7 fallback: no confirmed watchdog, no detach"
        assert _state_rows() == []


# ---------------------------------------------------------------- hf store


def test_hf_attached_collects_after_release():
    with Harness(store="hf") as h:
        with _env(HF_TOKEN="hf_secret"):
            res = h.run()
        assert res.code == 0, res.text
        assert h.events == ["acquire", "upload_podrun", "upload_code", "stage", "setup", "run",
                            "verify", "save", "release", "collect"], h.events
        assert h.events.index("release") < h.events.index("collect"), "billing stops before the download"
        assert h.store.collect_calls[0]["remote"] is None
        env = h.provider.acquire_calls[0]["env"]
        assert env["HF_TOKEN"] == "hf_secret", "INV-15: secret travels via the provider env, not the tarball"
        setup = [s for s in h.remotes[0].scripts if "--- python / torch ---" in s][0]
        assert "store-setup" in setup


# ---------------------------------------------------------------- status / resume / fetch


def test_status_and_resume_after_detach():
    with Harness(mode="detached") as h:
        assert h.run().code == 0
        run_id = _state_rows()[0]["run_id"]

        res = h.main("status", run_id)
        assert res.code == 0, res.text
        assert "ready" in res.out and "probe" in h.events, res.out

        res = h.main("resume", run_id, "--yes")
        assert res.code == 1, "must refuse while the machine is alive"
        assert "kill" in res.err
        assert len(h.provider.acquire_calls) == 1

        assert h.main("kill", "m1").code == 0
        res = h.main("resume", run_id, "--yes")
        assert res.code == 0, res.text
        assert len(h.provider.acquire_calls) == 2
        env = h.provider.acquire_calls[1]["env"]
        assert env["PODRUN_RUN_ID"] == run_id, "same run id so the checkpoint prefix matches"
        assert env["PODRUN_RESUME"] == "1" and env["PODRUN_PROVIDER_TOKEN"]
        assert h.provider.released == ["m1"]
        assert _state_rows()[0]["machine_id"] == "m2"
        assert len(_state_rows()) == 1, "resume reuses the record, it does not add one"


def test_kill_keeps_a_detached_run_resumable_but_forgets_attached():
    with Harness(mode="detached") as h:
        assert h.run().code == 0
        run_id = _state_rows()[0]["run_id"]
        assert h.main("kill", "m1").code == 0
        rows = _state_rows()
        assert [r["run_id"] for r in rows] == [run_id] and rows[0]["machine_id"] is None
        assert rows[0]["extra"]["killed_machine"] == "m1"
        assert state.tracked_machine_ids() == [], "the killed machine is no longer tracked"
        res = h.main("status", run_id)
        assert res.code == 0 and "killed" in res.out, res.text
    with Harness() as h:
        assert h.run("--keep-alive").code == 0
        assert h.main("kill", "m1").code == 0
        assert _state_rows() == [], "an attached run has nothing to resume"


def test_fetch_ssh_needs_the_machine():
    with Harness(mode="detached") as h:
        assert h.run().code == 0
        run_id = _state_rows()[0]["run_id"]
        res = h.main("fetch", run_id)
        assert res.code == 0, res.text
        assert h.store.collect_calls[-1]["remote"] is not None, "ssh store pulls over ssh"
        assert h.main("kill", "m1").code == 0
        res = h.main("fetch", run_id)
        assert res.code == 1 and "gone" in res.err, res.text
        assert "hf store" in res.err, "should point at the store that outlives machines"


def test_fetch_hf_needs_no_machine():
    with Harness(store="hf", mode="detached") as h:
        with _env(HF_TOKEN="t"):
            assert h.run().code == 0
            run_id = _state_rows()[0]["run_id"]
            assert h.main("kill", "m1").code == 0
            res = h.main("fetch", run_id)
        assert res.code == 0, res.text
        assert h.store.collect_calls[-1]["remote"] is None
        assert h.store.collect_calls[-1]["run_id"] == run_id


def test_status_unknown_run():
    with Harness() as h:
        res = h.main("status", "nope")
        assert res.code == 1 and "nope" in res.err


# ---------------------------------------------------------------- orphans / kill / gpus / keys


def test_kill_on_a_404_machine_is_success():
    with Harness() as h:
        res = h.main("kill", "ghost")
        assert res.code == 0, res.text
        assert "already gone" in res.out


def test_orphans_lists_then_terminates_only_ours():
    with Harness() as h:
        h.provider.add_machine("x1")                                   # name prefix
        h.provider.add_machine("x2", name="mine", tags={TAG_OWNER_KEY: TAG_OWNER_VALUE})
        h.provider.add_machine("x3", name="my-own-jupyter")            # not ours
        h.provider.add_machine("x4", status="terminated")              # already gone
        res = h.main("orphans")
        assert res.code == 1 and "x1" in res.out and "x2" in res.out
        assert "x3" not in res.out and "x4" not in res.out
        assert h.provider.released == []
        res = h.main("orphans", "--terminate")
        assert res.code == 0, res.text
        assert sorted(h.provider.released) == ["x1", "x2"]
        assert h.main("orphans").code == 0


def test_gpus_and_keys():
    with Harness() as h:
        res = h.main("gpus")
        assert res.code == 0 and "A4000" in res.out and "0.200" in res.out
        assert h.main("keys").code == 0
    with Harness(blockers=["no key"]) as h:
        res = h.main("keys")
        assert res.code == 1 and "no key" in res.out


# ---------------------------------------------------------------- shipped jobs


def test_embed_cifar_job_installs_pod_extra_not_plain_embed():
    job = load_job(HERE.parent / "jobs" / "embed_cifar.json", check_code_dir=False)
    assert job.name == "embed_cifar" and job.mode == "attached"
    assert '".[embed-pod]"' in job.setup
    assert '".[embed]"' not in job.setup, "installing [embed] on a pod can replace the CUDA torch"
    layout = Layout(workdir="/w", data="/d", out="/o", cache="/c", podrun="/w/.podrun")
    from podrun.core.jobspec import render_job
    script = build_setup_script(render_job(job, layout, "r1"), layout, "r1", None)
    assert '".[embed-pod]"' in script and '".[embed]"' not in script
    assert "PODRUN_MIN_PYTHON=3.11" in script


def test_finetune_job_is_detached_and_pins_a_revision():
    job = load_job(HERE.parent / "jobs" / "finetune_detector.json", check_code_dir=False)
    assert job.mode == "detached" and job.checkpoint_every == 500
    assert "@" in job.inputs[0].ref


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
