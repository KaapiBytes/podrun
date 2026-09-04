"""Machine lifecycle: acquire, wait until usable, always release.

The organising concern here is not correctness, it is billing. A machine
bills for as long as it exists, so every failure path must still reach a
release. Three mechanisms cover that:

  * `AttachedSession` is a context manager whose __exit__ releases unless the
    caller explicitly asked to keep the machine (INV-6).

  * `DetachedSession` releases unless the caller confirmed that the
    instance-side watchdog is running (INV-7). No watchdog, no detach.

  * Before anything is created, an intent record goes to the local state
    file (INV-2). If this process is SIGKILLed between acquire and release --
    the one case a context manager cannot cover -- `podrun orphans` finds
    the machine from that file and from the provider's list_owned.

Everything here talks to a `Provider` through the Protocol only. There is no
provider-name conditional anywhere in this module (INV-11); if a provider
needs different behaviour, it expresses it through `phase()` / `endpoint()` /
`NoCapacity` / `NotFound`, not through a branch here.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional

from ..providers import NoCapacity, NotFound, Provider, ProviderError
from . import state
from .transport import Remote
from .types import (NAME_PREFIX, TAG_OWNER_KEY, TAG_OWNER_VALUE, TAG_RUN_KEY,
                    Endpoint, Machine, MachineReq, Offer, Phase, RunRecord)

Log = Callable[[str], None]

# Injectable for tests: a FAILED-phase test must not wait 900 real seconds.
_sleep = time.sleep
_now = time.time

# The manual escape hatch printed whenever a machine may be left billing.
KILL_COMMAND = "python3 run.py kill {machine_id}"


def _default_log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- naming / tags


def standard_tags(run_id: str) -> Dict[str, str]:
    """The tag set every acquire carries (INV-3)."""
    return {TAG_OWNER_KEY: TAG_OWNER_VALUE, TAG_RUN_KEY: run_id}


def machine_name(run_id: str) -> str:
    """Name prefix is the second half of INV-3: findable even if tags are lost."""
    return NAME_PREFIX + run_id


# ---------------------------------------------------------------- preflight


def preflight_or_raise(provider: Provider) -> None:
    """Refuse to spend if the provider reports blockers (INV-1)."""
    blockers = list(provider.preflight() or [])
    if blockers:
        lines = "\n".join(f"  - {b}" for b in blockers)
        raise ProviderError(
            0,
            f"preflight failed for provider {provider.name!r}; nothing was created:\n{lines}",
        )


# ---------------------------------------------------------------- acquire


def _price_key(offer: Offer):
    # INV-9: ascending by price, unknown price last.
    return (offer.price_per_hour is None, offer.price_per_hour or 0.0)


def acquire_machine(provider: Provider, req: MachineReq, *, run_id: str, job_name: str,
                    mode: str, env: Dict[str, str], user_data: Optional[str],
                    store_name: Optional[str] = None, log: Log = _default_log) -> Machine:
    """Walk the provider's offers cheapest-first and return the first machine
    it actually gives us.

    Each attempt writes its own intent record before calling `acquire`
    (INV-2, INV-10); the machine id is written the moment `acquire` returns.
    `NoCapacity` moves to the next offer, anything else aborts (INV-9).
    """
    offers = list(provider.candidates(req))
    if not offers:
        raise ProviderError(
            0,
            f"no capacity for {req.gpu} x{req.gpu_count}"
            + (f" in {', '.join(req.regions)}" if req.regions else "")
            + f" on {provider.name}",
        )
    # Providers are supposed to sort (INV-9); sort again so a provider bug
    # cannot make us pay more than we had to.
    offers.sort(key=_price_key)

    name = machine_name(run_id)
    tags = standard_tags(run_id)
    refused: List[str] = []

    for offer in offers:
        # INV-2 / INV-10: one intent record per attempt, written *before* the
        # provider is asked to create anything. machine_id stays None until
        # acquire returns.
        state.record_intent(RunRecord(
            run_id=run_id,
            provider=provider.name,
            machine_id=None,
            machine_name=name,
            job=job_name,
            mode=mode,
            created=_now(),
            pid=os.getpid(),
            endpoint=None,
            store=store_name,
            extra={"offer": offer.label()},
        ))
        log(f"Trying {offer.label()}")
        try:
            machine = provider.acquire(offer, name=name, tags=tags, env=env, user_data=user_data)
        except NoCapacity as exc:
            log(f"  no capacity: {exc}")
            refused.append(offer.label())
            continue
        # Any other error is fatal (INV-9): re-raise. The intent record stays
        # on disk so `orphans` can check whether the provider created
        # something despite the error.
        if not machine or not machine.id:
            raise ProviderError(0, f"acquire returned no machine id for {offer.label()}: {machine!r}")
        # INV-2: id on disk the moment we have it, before anything else.
        state.set_machine(run_id, machine.id, machine.name or name)
        log(f"  machine id: {machine.id}")
        return machine

    raise ProviderError(0, "every candidate refused: " + "; ".join(refused))


# ---------------------------------------------------------------- waiting


def wait_ready(provider: Provider, machine: Machine, *, timeout: int = 900, poll: int = 6,
               run_id: Optional[str] = None, log: Log = _default_log) -> Endpoint:
    """Block until the provider says READY and has an endpoint.

    A terminal-bad phase raises immediately (INV-8) rather than burning the
    timeout on a machine that will never come up. READY alone is not enough:
    some providers publish the ssh endpoint after they flip to running, so we
    keep polling until `endpoint()` is non-None. Even then the caller still
    probes sshd (INV-12) -- see `wait_sshd`.
    """
    deadline = _now() + timeout
    last_status: Optional[str] = None
    last_phase: Optional[Phase] = None

    while True:
        try:
            m = provider.describe(machine.id)
            phase = provider.phase(m)
            status = m.status
        except NotFound:
            phase = Phase.GONE
            status = "not found"

        if status != last_status:
            log(f"  machine status: {status}")
            last_status = status
            last_phase = phase

        if phase in (Phase.FAILED, Phase.GONE):
            # INV-8: do not wait for the deadline.
            raise ProviderError(0, f"machine {machine.id} entered {status} ({phase.value}) before it was usable")

        if phase is Phase.READY:
            ep = provider.endpoint(m)
            if ep is not None:
                if run_id:
                    state.set_endpoint(run_id, ep)
                return ep

        if _now() >= deadline:
            break
        _sleep(poll)

    raise ProviderError(
        0,
        f"timed out after {timeout}s waiting for an SSH endpoint. The machine reached "
        f"{last_status}, but no endpoint appeared -- that usually means the ssh port "
        "was not published, or no public address was assigned. The machine is still "
        f"running; the session will release it, or kill it with: {KILL_COMMAND.format(machine_id=machine.id)}",
    )


def wait_sshd(remote: Remote, *, timeout: int = 300, poll: int = 5, log: Log = _default_log) -> None:
    """Poll until sshd accepts our key (INV-12).

    The provider's endpoint appears before sshd inside the instance is
    listening, so readiness is only real once `remote.probe()` succeeds.
    """
    deadline = _now() + timeout
    announced = False
    while True:
        if remote.probe():
            return
        if not announced:
            log("  waiting for sshd to accept connections...")
            announced = True
        if _now() >= deadline:
            break
        _sleep(poll)
    raise ProviderError(
        0,
        "the machine is running and exposes SSH, but the connection was refused or "
        "rejected. Most often the account has no registered SSH key matching "
        "your local private key -- check the provider's registered SSH keys "
        "(`podrun keys`) and your config's ssh_identity.",
    )


# ---------------------------------------------------------------- release


def release_with_retry(provider: Provider, machine_id: str, *, run_id: Optional[str] = None,
                       log: Log = _default_log, attempts: int = 4) -> bool:
    """Terminate `machine_id`, retrying with backoff (INV-5).

    NotFound means it is already gone: that is success. On final failure the
    id and a manual kill command are printed loudly and False is returned;
    the state record is kept so `orphans` still knows about it.
    """
    if not machine_id:
        return True
    log(f"Terminating machine {machine_id}...")
    for attempt in range(attempts):
        try:
            provider.release(machine_id)
            state.forget_machine(machine_id)
            log("  terminated.")
            return True
        except Exception as exc:  # noqa: BLE001 -- anything, this is the money path
            if isinstance(exc, NotFound) or getattr(exc, "status", None) == 404:
                state.forget_machine(machine_id)  # already gone (INV-5)
                log("  already gone.")
                return True
            if attempt == attempts - 1:
                log("")
                log(f"!! COULD NOT TERMINATE MACHINE {machine_id}: {exc}")
                log(f"!! It may still be billing. Terminate it in the {provider.name} console,")
                log(f"!! or retry with: {KILL_COMMAND.format(machine_id=machine_id)}")
                return False
            log(f"  release failed ({exc}); retrying in {2 ** attempt}s")
            _sleep(2 ** attempt)
    return False  # unreachable when attempts >= 1; kept for type honesty


# ---------------------------------------------------------------- sessions


class AttachedSession:
    """Owns a machine for the duration of a `with` block (INV-6).

    On exit the machine is released unless `keep_alive` was set, *including*
    when the body raised or the user hit Ctrl-C. That is deliberate: an
    exception mid-job is exactly when a machine is most likely to be
    forgotten and left billing. The exception is never swallowed.
    """

    def __init__(self, provider: Provider, machine: Machine, *, keep_alive: bool = False,
                 run_id: Optional[str] = None, log: Log = _default_log):
        self.provider = provider
        self.machine = machine
        self.keep_alive = keep_alive
        self.run_id = run_id
        self.log = log
        self.released: Optional[bool] = None  # None = not attempted

    def __enter__(self) -> "AttachedSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.keep_alive:
            # INV-6: the only opt-out, and it prints the kill command.
            self.log("")
            self.log(f"!! Machine {self.machine.id} left RUNNING (--keep-alive) and is still billing.")
            self.log(f"   Terminate it with: {KILL_COMMAND.format(machine_id=self.machine.id)}")
            return False
        self.released = release_with_retry(self.provider, self.machine.id, run_id=self.run_id, log=self.log)
        return False  # never swallow the exception


class DetachedSession:
    """A machine that is meant to outlive this process (INV-7).

    Leaving the block does *not* release -- provided the caller has called
    `confirm_watchdog()` to say the instance-side watchdog is running and
    the body did not raise. Otherwise nothing is guarding the bill and we
    fall back to attached semantics: release.
    """

    def __init__(self, provider: Provider, machine: Machine, *, run_id: Optional[str] = None,
                 log: Log = _default_log):
        self.provider = provider
        self.machine = machine
        self.run_id = run_id
        self.log = log
        self.watchdog_confirmed = False
        self.released: Optional[bool] = None

    def confirm_watchdog(self) -> None:
        """Call only after the watchdog process is verified running."""
        self.watchdog_confirmed = True

    def __enter__(self) -> "DetachedSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.log(f"Detached setup failed ({exc_type.__name__}); releasing machine {self.machine.id} instead of leaving it running.")
            self.released = release_with_retry(self.provider, self.machine.id, run_id=self.run_id, log=self.log)
            return False
        if not self.watchdog_confirmed:
            # INV-7 fallback: no confirmed watchdog means nothing would ever stop the bill.
            self.log(f"Watchdog was not confirmed running; releasing machine {self.machine.id} instead of leaving it running.")
            self.released = release_with_retry(self.provider, self.machine.id, run_id=self.run_id, log=self.log)
            return False
        self.released = False
        ref = self.run_id or self.machine.id
        self.log(f"Machine {self.machine.id} left running under watchdog; `podrun status {ref}` to check")
        return False


# ---------------------------------------------------------------- orphans


def find_orphans(provider: Provider) -> List[Machine]:
    """Machines that look like ours and are still alive.

    Matching (tag, name prefix, or state file) is the provider's job (INV-4);
    here we only feed it the ids we track and drop anything already gone.
    """
    out: List[Machine] = []
    for m in provider.list_owned(state.tracked_machine_ids()):
        if provider.phase(m) is Phase.GONE:
            continue
        out.append(m)
    return out
