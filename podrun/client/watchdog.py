"""Instance-side watchdog: self-terminate on max-lifetime or idle-timeout.

    python3 -m podrun.client.watchdog

INV-20: this is its own process and is independent of the client. It reads
only the heartbeat file's mtime and the wall clock, and terminates the machine
through the provider API whether or not the user's job ever imported
`podrun.client`. It imports stdlib plus `podrun.providers` -- never
`podrun.client.run`.

Environment (set by the laptop side; see docs/execution-model.md):

    PODRUN_PROVIDER            provider name for `get_provider`   (required)
    PODRUN_MACHINE_ID          this machine's id                  (required)
    PODRUN_PROVIDER_TOKEN      credential able to release it      (required)
    PODRUN_MAX_LIFETIME_MIN    default 720
    PODRUN_IDLE_TIMEOUT_MIN    default 30 (also the no-heartbeat grace period)
    PODRUN_HEARTBEAT           heartbeat file; default $PODRUN_PODRUN/heartbeat
    PODRUN_STARTED             epoch seconds the run started; default now
    PODRUN_PODRUN              our directory; watchdog.log is appended there
    PODRUN_WATCHDOG_POLL_SEC   default 30

Exit codes: 0 terminated (or nothing to do with once=True), 1 termination
failed after retries, 2 configuration error (nothing is terminated).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Callable, List, Optional

from podrun.providers import NotFound, get_provider, provider_names

DEFAULT_MAX_LIFETIME_MIN = 720.0
DEFAULT_IDLE_TIMEOUT_MIN = 30.0
DEFAULT_POLL_SEC = 30.0
REQUIRED = ("PODRUN_PROVIDER", "PODRUN_MACHINE_ID", "PODRUN_PROVIDER_TOKEN")

# Module attributes so tests can monkeypatch time and the filesystem.
_now: Callable[[], float] = time.time
_sleep: Callable[[float], None] = time.sleep


def _mtime(path: str) -> Optional[float]:
    """Heartbeat mtime, or None when the file is missing/unreadable."""
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


Log = Callable[[str], None]


def make_log(podrun_dir: Optional[str]) -> Log:
    """A logger writing to stderr and, when `podrun_dir` is set, appending
    to `<podrun_dir>/watchdog.log`. File errors never propagate."""
    log_path = os.path.join(podrun_dir, "watchdog.log") if podrun_dir else None

    def log(msg: str) -> None:
        line = f"[podrun-watchdog] {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}"
        try:
            print(line, file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001
            pass
        if log_path:
            try:
                os.makedirs(podrun_dir, exist_ok=True)
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:  # noqa: BLE001
                pass

    return log


def decide(now: float, started: float, heartbeat_mtime: Optional[float],
           max_lifetime_s: float, idle_timeout_s: float) -> Optional[str]:
    """Pure policy (INV-20): a reason to terminate, or None.

    - `max-lifetime`  now - started >= max_lifetime_s
    - `idle`          heartbeat present and now - mtime >= idle_timeout_s
    - `no-heartbeat`  heartbeat absent and now - started >= idle_timeout_s
                      (the idle timeout doubles as the start-up grace period)
    """
    if now - started >= max_lifetime_s:
        return "max-lifetime"
    if heartbeat_mtime is not None:
        if now - heartbeat_mtime >= idle_timeout_s:
            return "idle"
        return None
    if now - started >= idle_timeout_s:
        return "no-heartbeat"
    return None


def terminate(provider_name: str, machine_id: str, token: str, log: Log,
              attempts: int = 5, backoff_s: float = 2.0) -> bool:
    """Release `machine_id` through the provider API with retries and
    exponential backoff. NotFound counts as success (INV-5). Returns whether
    the machine is known to be gone."""
    for attempt in range(1, attempts + 1):
        try:
            get_provider(provider_name, {"api_key": token}).release(machine_id)
            log(f"release {machine_id} on {provider_name}: ok (attempt {attempt}/{attempts})")
            return True
        except NotFound:
            log(f"release {machine_id} on {provider_name}: already gone (attempt {attempt}/{attempts})")
            return True
        except Exception as exc:  # noqa: BLE001
            log(f"release {machine_id} on {provider_name} failed "
                f"(attempt {attempt}/{attempts}): {type(exc).__name__}: {exc}")
            if attempt < attempts:
                _sleep(backoff_s * (2 ** (attempt - 1)))
    log(f"GIVING UP: machine {machine_id} on {provider_name} is still billing. "
        f"Kill it by hand: podrun kill --provider {provider_name} {machine_id}")
    return False


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def main(argv: Optional[List[str]] = None, *, once: bool = False) -> int:
    env = os.environ
    podrun_dir = env.get("PODRUN_PODRUN") or None
    log = make_log(podrun_dir)

    # Configuration errors never terminate anything: exit 2 and say why.
    missing = [k for k in REQUIRED if not env.get(k)]
    if missing:
        msg = f"watchdog misconfigured, missing {', '.join(missing)}; not starting"
        print(f"[podrun-watchdog] error: {msg}", file=sys.stderr, flush=True)
        log(msg)
        return 2
    provider_name = env["PODRUN_PROVIDER"]
    machine_id = env["PODRUN_MACHINE_ID"]
    token = env["PODRUN_PROVIDER_TOKEN"]
    if provider_name not in provider_names():
        msg = (f"watchdog misconfigured, unknown PODRUN_PROVIDER={provider_name!r} "
               f"(known: {', '.join(provider_names())}); not starting")
        print(f"[podrun-watchdog] error: {msg}", file=sys.stderr, flush=True)
        log(msg)
        return 2
    try:
        max_lifetime_s = _float_env("PODRUN_MAX_LIFETIME_MIN", DEFAULT_MAX_LIFETIME_MIN) * 60.0
        idle_timeout_s = _float_env("PODRUN_IDLE_TIMEOUT_MIN", DEFAULT_IDLE_TIMEOUT_MIN) * 60.0
        poll_s = _float_env("PODRUN_WATCHDOG_POLL_SEC", DEFAULT_POLL_SEC)
        started = _float_env("PODRUN_STARTED", _now())
    except ValueError as exc:
        msg = f"watchdog misconfigured, bad numeric value: {exc}; not starting"
        print(f"[podrun-watchdog] error: {msg}", file=sys.stderr, flush=True)
        log(msg)
        return 2

    heartbeat = env.get("PODRUN_HEARTBEAT") or (os.path.join(podrun_dir, "heartbeat") if podrun_dir else None)
    if not heartbeat:
        log("no PODRUN_HEARTBEAT and no PODRUN_PODRUN: running on max-lifetime and no-heartbeat grace only")

    log(f"up: provider={provider_name} machine={machine_id} max_lifetime={max_lifetime_s / 60:g}min "
        f"idle_timeout={idle_timeout_s / 60:g}min heartbeat={heartbeat} started={started:.0f} poll={poll_s:g}s")

    while True:
        now = _now()
        hb = _mtime(heartbeat) if heartbeat else None
        reason = decide(now, started, hb, max_lifetime_s, idle_timeout_s)
        if reason:
            age = "none" if hb is None else f"{now - hb:.0f}s ago"
            log(f"terminating: reason={reason} uptime={now - started:.0f}s heartbeat={age}")
            return 0 if terminate(provider_name, machine_id, token, log) else 1
        if once:
            return 0
        _sleep(poll_s)


if __name__ == "__main__":
    sys.exit(main())
