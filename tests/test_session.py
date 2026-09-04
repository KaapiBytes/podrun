"""Money-safety tests for podrun.core.session and podrun.core.state.

No account, no network, no money: a `FakeProvider` implements the full
`Provider` Protocol in memory and lets each test script phases, capacity and
release failures. Every test names the invariant it guards (docs/INVARIANTS.md).

Run with:  python3 -m pytest tests/ -q      (or python3 tests/test_session.py)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Point the state file at a temp path *before* importing state/session.
_STATE_DIR = tempfile.mkdtemp(prefix="podrun-test-state-")
os.environ["PODRUN_STATE_FILE"] = str(Path(_STATE_DIR) / "state.json")

from podrun.core import session, state  # noqa: E402
from podrun.core.types import (NAME_PREFIX, TAG_OWNER_KEY, TAG_OWNER_VALUE,  # noqa: E402
                               TAG_RUN_KEY, Endpoint, Machine, MachineReq,
                               Offer, Phase, RunRecord)
from podrun.providers import NoCapacity, NotFound, Provider, ProviderError  # noqa: E402


# ---------------------------------------------------------------- fake provider

_PHASES = {
    "booting": Phase.BOOTING,
    "running": Phase.READY,
    "error": Phase.FAILED,
    "terminated": Phase.GONE,
}


class FakeProvider:
    """In-memory Provider. Scripted, inspectable, never touches the network."""

    name = "fake"

    def __init__(self, offers: Optional[List[Offer]] = None, blockers: Optional[List[str]] = None):
        self.offers: List[Offer] = list(offers or [])
        self.blockers: List[str] = list(blockers or [])
        self.machines: Dict[str, Machine] = {}
        # offer.gpu -> False means acquire raises NoCapacity for that offer
        self.capacity: Dict[str, bool] = {}
        # exception to raise from acquire regardless of offer (non-NoCapacity abort test)
        self.acquire_raises: Optional[Exception] = None
        # machine_id -> list of (status, endpoint_or_None); describe pops one per call, last sticks
        self.phase_script: Dict[str, List[Tuple[str, Optional[Endpoint]]]] = {}
        self.release_failures = 0                   # how many releases to fail before succeeding
        self.describe_404_after_release = False
        # observations
        self.acquire_calls: List[dict] = []
        self.state_snapshots: List[List[dict]] = []  # state file contents seen inside acquire
        self.released: List[str] = []
        self.describe_calls = 0
        self._seq = 0

    # -- helpers for tests
    def add_machine(self, machine_id: str, *, name: str = None, tags: dict = None,
                    status: str = "running") -> Machine:
        m = Machine(provider=self.name, id=machine_id, name=name or (NAME_PREFIX + machine_id),
                    status=status, tags=dict(tags or {}))
        self.machines[machine_id] = m
        return m

    # -- Protocol
    def preflight(self) -> List[str]:
        return list(self.blockers)

    def candidates(self, req: MachineReq) -> List[Offer]:
        return list(self.offers)

    def acquire(self, offer: Offer, *, name: str, tags: Dict[str, str],
                env: Dict[str, str], user_data: Optional[str]) -> Machine:
        self.state_snapshots.append(_read_state_raw())
        self.acquire_calls.append({"offer": offer, "name": name, "tags": dict(tags),
                                   "env": dict(env), "user_data": user_data})
        if self.acquire_raises is not None:
            raise self.acquire_raises
        if not self.capacity.get(offer.gpu, True):
            raise NoCapacity(0, f"no {offer.gpu} in {offer.region}")
        self._seq += 1
        mid = f"m{self._seq}"
        m = Machine(provider=self.name, id=mid, name=name, status="booting",
                    region=offer.region, tags=dict(tags), price_per_hour=offer.price_per_hour)
        self.machines[mid] = m
        return m

    def describe(self, machine_id: str) -> Machine:
        self.describe_calls += 1
        m = self.machines.get(machine_id)
        if m is None:
            raise NotFound(404, f"machine {machine_id} not found")
        script = self.phase_script.get(machine_id)
        if script:
            status, ep = script.pop(0) if len(script) > 1 else script[0]
            m.status = status
            m.raw = {"endpoint": ep}
        return m

    def phase(self, machine: Machine) -> Phase:
        return _PHASES.get(machine.status, Phase.BOOTING)

    def endpoint(self, machine: Machine) -> Optional[Endpoint]:
        return machine.raw.get("endpoint")

    def release(self, machine_id: str) -> None:
        if machine_id not in self.machines:
            raise NotFound(404, f"machine {machine_id} not found")
        if self.release_failures > 0:
            self.release_failures -= 1
            raise ProviderError(500, "transient failure")
        self.released.append(machine_id)
        if self.describe_404_after_release:
            del self.machines[machine_id]
        else:
            self.machines[machine_id].status = "terminated"

    def list_owned(self, tracked_ids: List[str]) -> List[Machine]:
        tracked = set(tracked_ids)
        out = []
        for m in self.machines.values():
            if (m.tags.get(TAG_OWNER_KEY) == TAG_OWNER_VALUE
                    or m.name.startswith(NAME_PREFIX)
                    or m.id in tracked):
                out.append(m)
        return out

    def catalog(self) -> List[dict]:
        return [{"id": o.gpu, "price_per_hour": o.price_per_hour, "gpus": 1,
                 "vram_gb": None, "regions": [o.region]} for o in self.offers]


assert isinstance(FakeProvider(), Provider), "FakeProvider must satisfy the Protocol"


# ---------------------------------------------------------------- helpers

REQ = MachineReq(gpu="A100", gpu_count=1)


def _offer(gpu: str, price: Optional[float], region: str = "us") -> Offer:
    return Offer(provider="fake", gpu=gpu, region=region, price_per_hour=price, payload={"gpu": gpu})


def _read_state_raw() -> List[dict]:
    try:
        return json.loads(Path(os.environ["PODRUN_STATE_FILE"]).read_text())
    except (OSError, ValueError):
        return []


def _reset_state() -> None:
    try:
        os.remove(os.environ["PODRUN_STATE_FILE"])
    except OSError:
        pass


class _Clock:
    """Deterministic time: `now` advances only when `sleep` is called."""

    def __init__(self):
        self.t = 1000.0
        self.sleeps: List[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


@contextlib.contextmanager
def _fake_clock():
    clock = _Clock()
    saved = (session._sleep, session._now)
    session._sleep, session._now = clock.sleep, clock.now
    try:
        yield clock
    finally:
        session._sleep, session._now = saved


def _acquire(fake: FakeProvider, run_id: str = "job-20260904-120000-abcd", log=None) -> Machine:
    lines: List[str] = []
    return session.acquire_machine(
        fake, REQ, run_id=run_id, job_name="job", mode="attached",
        env={"X": "1"}, user_data=None, store_name="ssh", log=log or lines.append,
    )


class FakeRemote:
    def __init__(self, results: List[bool]):
        self.results = list(results)
        self.probes = 0

    def probe(self) -> bool:
        self.probes += 1
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


# ---------------------------------------------------------------- state.py

def test_state_roundtrip_and_ids():
    """state: upsert, update, set_machine/endpoint, forget, tracked ids, run id shape."""
    _reset_state()
    rid = state.new_run_id("My Job!")
    parts = rid.split("-")
    assert parts[0] == "my" and parts[1] == "job", rid
    assert len(parts[-1]) == 4 and int(parts[-1], 16) >= 0, rid
    assert len(parts[-2]) == 6 and len(parts[-3]) == 8, rid

    rec = RunRecord(run_id=rid, provider="fake", machine_id=None, machine_name="podrun-" + rid,
                    job="my job", mode="attached", created=1.0, pid=1)
    state.record_intent(rec)
    state.record_intent(rec)  # upsert, not duplicate
    assert len(state.list_runs()) == 1
    assert state.get_run(rid).machine_id is None
    assert state.tracked_machine_ids() == []

    state.set_machine(rid, "m1", "podrun-x")
    assert state.get_run(rid).machine_id == "m1"
    assert state.get_run(rid).machine_name == "podrun-x"
    assert state.tracked_machine_ids() == ["m1"]

    state.set_endpoint(rid, Endpoint(host="h", port=22, user="root"))
    assert state.get_run(rid).endpoint == {"host": "h", "port": 22, "user": "root"}
    state.update(rid, extra={"k": "v"})
    assert state.get_run(rid).extra == {"k": "v"}

    state.forget_machine("m1")
    assert state.get_run(rid) is None
    state.record_intent(rec)
    state.forget_run(rid)
    assert state.list_runs() == []


def test_state_never_raises_on_unwritable_path():
    """state: bookkeeping failure must not break a run."""
    saved = os.environ["PODRUN_STATE_FILE"]
    os.environ["PODRUN_STATE_FILE"] = "/dev/null/impossible/state.json"
    try:
        state.record_intent(RunRecord(run_id="r", provider="fake", machine_id=None,
                                      machine_name="n", job="j", mode="attached", created=0.0, pid=1))
        assert state.list_runs() == []
        assert state.get_run("r") is None
        state.forget_machine("m")
    finally:
        os.environ["PODRUN_STATE_FILE"] = saved


# ---------------------------------------------------------------- INV-1

def test_inv1_preflight_blockers_stop_everything():
    """INV-1: non-empty preflight => ProviderError listing blockers, acquire never called."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("A100", 1.0)], blockers=["no SSH key registered", "bad key name"])
    try:
        session.preflight_or_raise(fake)
        assert False, "expected ProviderError"
    except ProviderError as exc:
        assert "no SSH key registered" in str(exc) and "bad key name" in str(exc)
    assert fake.acquire_calls == []
    assert _read_state_raw() == []

    session.preflight_or_raise(FakeProvider())  # no blockers: no raise


# ---------------------------------------------------------------- INV-2 / INV-3

def test_inv2_intent_recorded_before_acquire_and_id_after():
    """INV-2: intent (machine_id None) is on disk when the provider's acquire runs; id set right after."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("A100", 1.0)])
    m = _acquire(fake, run_id="r1")
    assert len(fake.state_snapshots) == 1
    seen = fake.state_snapshots[0]
    assert len(seen) == 1 and seen[0]["run_id"] == "r1", seen
    assert seen[0]["machine_id"] is None, "id must not exist before acquire returns"
    assert seen[0]["provider"] == "fake" and seen[0]["job"] == "job" and seen[0]["store"] == "ssh"
    rec = state.get_run("r1")
    assert rec.machine_id == m.id == "m1"
    assert rec.machine_name == m.name
    assert state.tracked_machine_ids() == ["m1"]


def test_inv3_acquire_carries_tags_and_name_prefix():
    """INV-3: every acquire gets the podrun tag set and a podrun- name."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("A100", 1.0)])
    _acquire(fake, run_id="r1")
    call = fake.acquire_calls[0]
    assert call["tags"] == {TAG_OWNER_KEY: TAG_OWNER_VALUE, TAG_RUN_KEY: "r1"}
    assert call["name"] == NAME_PREFIX + "r1"
    assert call["env"] == {"X": "1"}
    assert session.standard_tags("z") == {TAG_OWNER_KEY: TAG_OWNER_VALUE, TAG_RUN_KEY: "z"}
    assert session.machine_name("z") == "podrun-z"


# ---------------------------------------------------------------- INV-9 / INV-10

def test_inv9_offers_walked_in_price_order_nocapacity_moves_on():
    """INV-9: cheapest first (None last), NoCapacity => next offer, success stops."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("unknown", None), _offer("mid", 2.0),
                                _offer("cheap", 1.0), _offer("dear", 3.0)])
    fake.capacity["cheap"] = False
    fake.capacity["mid"] = False
    logs: List[str] = []
    m = _acquire(fake, run_id="r1", log=logs.append)
    tried = [c["offer"].gpu for c in fake.acquire_calls]
    assert tried == ["cheap", "mid", "dear"], tried  # stopped before "unknown"
    assert m.price_per_hour == 3.0
    assert any("Trying cheap" in l for l in logs) and any("no capacity" in l for l in logs)


def test_inv9_non_nocapacity_error_aborts():
    """INV-9: any error other than NoCapacity aborts the walk and propagates."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("a", 1.0), _offer("b", 2.0)])
    fake.acquire_raises = ProviderError(500, "boom")
    try:
        _acquire(fake, run_id="r1")
        assert False, "expected ProviderError"
    except NoCapacity:
        assert False, "must not be NoCapacity"
    except ProviderError as exc:
        assert "boom" in str(exc)
    assert len(fake.acquire_calls) == 1, "must not try the second offer"
    # intent record remains so `orphans` can still look for a half-created machine
    assert state.get_run("r1") is not None and state.get_run("r1").machine_id is None


def test_inv9_all_refused_and_no_candidates_raise():
    """INV-9: empty candidates and all-NoCapacity both raise ProviderError, not NoCapacity."""
    _reset_state()
    try:
        _acquire(FakeProvider(offers=[]), run_id="r1")
        assert False
    except ProviderError as exc:
        assert "no capacity" in str(exc)

    fake = FakeProvider(offers=[_offer("a", 1.0), _offer("b", 2.0)])
    fake.capacity = {"a": False, "b": False}
    try:
        _acquire(fake, run_id="r2")
        assert False
    except ProviderError as exc:
        assert "every candidate refused" in str(exc) and "a in us" in str(exc)
    assert len(fake.acquire_calls) == 2


def test_inv10_each_attempt_gets_its_own_intent_record():
    """INV-10: two attempts => two intent snapshots, each with machine_id None."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("a", 1.0), _offer("b", 2.0)])
    fake.capacity["a"] = False
    _acquire(fake, run_id="r1")
    assert len(fake.state_snapshots) == 2
    for snap in fake.state_snapshots:
        assert len(snap) == 1 and snap[0]["run_id"] == "r1" and snap[0]["machine_id"] is None
    assert fake.state_snapshots[0][0]["extra"]["offer"].startswith("a ")
    assert fake.state_snapshots[1][0]["extra"]["offer"].startswith("b ")
    assert state.get_run("r1").machine_id == "m1"


# ---------------------------------------------------------------- INV-8 / wait_ready

def test_inv8_failed_phase_raises_before_timeout():
    """INV-8: BOOTING -> FAILED raises immediately instead of polling to the deadline."""
    fake = FakeProvider()
    fake.add_machine("m1", status="booting")
    fake.phase_script["m1"] = [("booting", None), ("booting", None), ("error", None)]
    logs: List[str] = []
    with _fake_clock() as clock:
        try:
            session.wait_ready(fake, fake.machines["m1"], timeout=900, poll=6, log=logs.append)
            assert False, "expected ProviderError"
        except ProviderError as exc:
            assert "error" in str(exc) and "failed" in str(exc)
        assert clock.t - 1000.0 < 900, "must not have waited out the timeout"
        assert fake.describe_calls == 3
    assert [l for l in logs if "status" in l] == ["  machine status: booting", "  machine status: error"]


def test_inv8_gone_and_notfound_raise():
    """INV-8: GONE phase raises; NotFound from describe is treated as GONE."""
    fake = FakeProvider()
    fake.add_machine("m1", status="terminated")
    with _fake_clock():
        try:
            session.wait_ready(fake, fake.machines["m1"], log=lambda s: None)
            assert False
        except ProviderError as exc:
            assert "gone" in str(exc)
        ghost = Machine(provider="fake", id="nope", name="n", status="?")
        try:
            session.wait_ready(fake, ghost, log=lambda s: None)
            assert False
        except ProviderError as exc:
            assert "not found" in str(exc)


def test_wait_ready_returns_endpoint_and_keeps_polling_without_one():
    """wait_ready: READY with endpoint None keeps polling; READY + endpoint returns it."""
    _reset_state()
    fake = FakeProvider()
    fake.add_machine("m1", status="booting")
    ep = Endpoint(host="1.2.3.4", port=2222, user="root")
    fake.phase_script["m1"] = [("booting", None), ("running", None), ("running", None), ("running", ep)]
    state.record_intent(RunRecord(run_id="r1", provider="fake", machine_id="m1", machine_name="n",
                                  job="j", mode="attached", created=0.0, pid=1))
    with _fake_clock() as clock:
        got = session.wait_ready(fake, fake.machines["m1"], poll=6, run_id="r1", log=lambda s: None)
    assert got == ep
    assert fake.describe_calls == 4
    assert clock.sleeps == [6, 6, 6]
    assert state.get_run("r1").endpoint == {"host": "1.2.3.4", "port": 2222, "user": "root"}


def test_wait_ready_timeout_mentions_last_status():
    """wait_ready: timeout error names the last status seen."""
    fake = FakeProvider()
    fake.add_machine("m1", status="running")
    fake.phase_script["m1"] = [("running", None)]
    with _fake_clock():
        try:
            session.wait_ready(fake, fake.machines["m1"], timeout=30, poll=10, log=lambda s: None)
            assert False
        except ProviderError as exc:
            assert "timed out" in str(exc) and "running" in str(exc) and "kill m1" in str(exc)


# ---------------------------------------------------------------- INV-12

def test_inv12_wait_sshd_probes_until_accepted():
    """INV-12: readiness is not real until remote.probe() succeeds; failure names ssh keys."""
    with _fake_clock() as clock:
        r = FakeRemote([False, False, True])
        logs: List[str] = []
        session.wait_sshd(r, timeout=300, poll=5, log=logs.append)
        assert r.probes == 3 and clock.sleeps == [5, 5]
        assert logs == ["  waiting for sshd to accept connections..."]

        r = FakeRemote([False])
        try:
            session.wait_sshd(r, timeout=20, poll=5, log=lambda s: None)
            assert False
        except ProviderError as exc:
            assert "SSH key" in str(exc) and "ssh_identity" in str(exc)


# ---------------------------------------------------------------- INV-5

def test_inv5_release_notfound_is_success():
    """INV-5: releasing an already-gone machine succeeds silently and forgets it."""
    _reset_state()
    state.record_intent(RunRecord(run_id="r1", provider="fake", machine_id="ghost", machine_name="n",
                                  job="j", mode="attached", created=0.0, pid=1))
    fake = FakeProvider()  # no machine "ghost" => NotFound
    logs: List[str] = []
    with _fake_clock() as clock:
        assert session.release_with_retry(fake, "ghost", log=logs.append) is True
    assert clock.sleeps == []
    assert "  already gone." in logs
    assert state.tracked_machine_ids() == []


def test_inv5_release_retries_transient_failures_with_backoff():
    """INV-5: transient failures are retried with 2**attempt backoff, then succeed."""
    _reset_state()
    fake = FakeProvider()
    fake.add_machine("m1")
    fake.release_failures = 2
    state.record_intent(RunRecord(run_id="r1", provider="fake", machine_id="m1", machine_name="n",
                                  job="j", mode="attached", created=0.0, pid=1))
    with _fake_clock() as clock:
        assert session.release_with_retry(fake, "m1", log=lambda s: None) is True
    assert clock.sleeps == [1, 2]
    assert fake.released == ["m1"]
    assert state.tracked_machine_ids() == []


def test_inv5_release_total_failure_prints_kill_command():
    """INV-5: after all attempts fail, the id and a manual kill command are printed loudly."""
    _reset_state()
    fake = FakeProvider()
    fake.add_machine("m1")
    fake.release_failures = 99
    state.record_intent(RunRecord(run_id="r1", provider="fake", machine_id="m1", machine_name="n",
                                  job="j", mode="attached", created=0.0, pid=1))
    buf = io.StringIO()
    with _fake_clock() as clock, contextlib.redirect_stdout(buf):
        ok = session.release_with_retry(fake, "m1")  # default log => stdout
    out = buf.getvalue()
    assert ok is False
    assert clock.sleeps == [1, 2, 4]
    assert "!! COULD NOT TERMINATE MACHINE m1" in out
    assert "python3 run.py kill m1" in out
    assert fake.released == []
    assert state.tracked_machine_ids() == ["m1"], "keep the record so `orphans` still finds it"


# ---------------------------------------------------------------- INV-6

def _attached(fake: FakeProvider, **kw) -> Tuple[session.AttachedSession, List[str]]:
    logs: List[str] = []
    return session.AttachedSession(fake, fake.machines["m1"], run_id="r1", log=logs.append, **kw), logs


def test_inv6_attached_releases_on_success():
    """INV-6: clean exit releases."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, _ = _attached(fake)
    with _fake_clock(), s:
        pass
    assert fake.released == ["m1"] and s.released is True


def test_inv6_attached_releases_on_exception_and_propagates():
    """INV-6: exception in the body still releases and is not swallowed."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, _ = _attached(fake)
    try:
        with _fake_clock(), s:
            raise ValueError("job blew up")
        assert False, "exception was swallowed"
    except ValueError as exc:
        assert "job blew up" in str(exc)
    assert fake.released == ["m1"]


def test_inv6_attached_releases_on_keyboard_interrupt():
    """INV-6: Ctrl-C releases and the KeyboardInterrupt propagates."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, _ = _attached(fake)
    try:
        with _fake_clock(), s:
            raise KeyboardInterrupt()
        assert False, "KeyboardInterrupt was swallowed"
    except KeyboardInterrupt:
        pass
    assert fake.released == ["m1"]


def test_inv6_attached_keep_alive_does_not_release_and_warns():
    """INV-6: keep_alive is the only opt-out and it prints the kill command."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, logs = _attached(fake, keep_alive=True)
    with _fake_clock(), s:
        pass
    assert fake.released == [] and s.released is None
    joined = "\n".join(logs)
    assert "!! Machine m1 left RUNNING" in joined and "still billing" in joined
    assert "python3 run.py kill m1" in joined


def test_inv6_attached_release_failure_does_not_mask_body_exception():
    """INV-6: if release itself fails after the body raised, the body's exception still propagates."""
    fake = FakeProvider()
    fake.add_machine("m1")
    fake.release_failures = 99
    s, logs = _attached(fake)
    try:
        with _fake_clock(), s:
            raise RuntimeError("original")
        assert False
    except RuntimeError as exc:
        assert "original" in str(exc)
    assert s.released is False and any("COULD NOT TERMINATE" in l for l in logs)


# ---------------------------------------------------------------- INV-7

def _detached(fake: FakeProvider) -> Tuple[session.DetachedSession, List[str]]:
    logs: List[str] = []
    return session.DetachedSession(fake, fake.machines["m1"], run_id="r1", log=logs.append), logs


def test_inv7_detached_confirmed_watchdog_is_not_released():
    """INV-7: watchdog confirmed + clean exit => machine left running, status hint logged."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, logs = _detached(fake)
    assert s.watchdog_confirmed is False
    with _fake_clock(), s:
        s.confirm_watchdog()
    assert fake.released == []
    assert any("left running under watchdog" in l and "podrun status r1" in l for l in logs)


def test_inv7_detached_unconfirmed_watchdog_falls_back_to_release():
    """INV-7: no confirmed watchdog => attached semantics, release."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, logs = _detached(fake)
    with _fake_clock(), s:
        pass
    assert fake.released == ["m1"]
    assert any("not confirmed" in l for l in logs)


def test_inv7_detached_body_exception_releases_and_propagates():
    """INV-7: body raised (even after confirm) => release, exception propagates."""
    fake = FakeProvider()
    fake.add_machine("m1")
    s, logs = _detached(fake)
    try:
        with _fake_clock(), s:
            s.confirm_watchdog()
            raise RuntimeError("watchdog install exploded")
        assert False
    except RuntimeError:
        pass
    assert fake.released == ["m1"]
    assert any("releasing" in l for l in logs)


# ---------------------------------------------------------------- INV-4

def test_inv4_find_orphans_only_ours_minus_gone():
    """INV-4: only what list_owned returns (tag / prefix / tracked id), with GONE dropped."""
    _reset_state()
    fake = FakeProvider()
    fake.add_machine("tagged", name="user-named", tags={TAG_OWNER_KEY: TAG_OWNER_VALUE})
    fake.add_machine("prefixed", name=NAME_PREFIX + "x")
    fake.add_machine("tracked", name="user-named-2")
    fake.add_machine("dead", name=NAME_PREFIX + "dead", status="terminated")
    fake.add_machine("hand-made", name="my-own-box")
    state.record_intent(RunRecord(run_id="r1", provider="fake", machine_id="tracked", machine_name="n",
                                  job="j", mode="attached", created=0.0, pid=1))
    ids = sorted(m.id for m in session.find_orphans(fake))
    assert ids == ["prefixed", "tagged", "tracked"], ids


# ---------------------------------------------------------------- end-to-end

def test_end_to_end_acquire_wait_release_leaves_clean_state():
    """Whole path: preflight, acquire, wait_ready, attached session, release, state empty."""
    _reset_state()
    fake = FakeProvider(offers=[_offer("A100", 1.0)])
    fake.describe_404_after_release = True
    ep = Endpoint(host="h", port=22, user="root")
    logs: List[str] = []
    with _fake_clock():
        session.preflight_or_raise(fake)
        m = _acquire(fake, run_id="r1", log=logs.append)
        fake.phase_script[m.id] = [("booting", None), ("running", ep)]
        got = session.wait_ready(fake, m, run_id="r1", log=logs.append)
        assert got == ep
        with session.AttachedSession(fake, m, run_id="r1", log=logs.append):
            pass
    assert fake.released == [m.id]
    assert state.list_runs() == []
    try:
        fake.describe(m.id)
        assert False
    except NotFound:
        pass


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
