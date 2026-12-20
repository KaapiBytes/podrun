"""Bash generators for everything the laptop runs on the instance.

Every function returns a bash string that passes `bash -n` (INV-14). The
rule for paths: they reach the shell as *exported environment variables*
set in a prelude, each value `shlex.quote`d. Scripts then refer to
`"$PODRUN_WORKDIR"` and friends. Nothing is ever string-spliced into a
command or a heredoc -- `shlex.quote` leaves a bare word when nothing
needs escaping, which inside a heredoc would be a syntax error, and a
path with a space spliced into `cd /work space` is two arguments.

Heredocs are always quoted (`<<'TAG'`) so nothing expands at write time.

The prelude also sources `/etc/podrun.env`, which is where the provider's
env mechanism lands secrets and the store's non-secret env (INV-15): an
ssh session does not inherit the container's environment, so the file is
the one place both the launcher and a later `podrun attach` agree on.
"""

from __future__ import annotations

import re
import shlex
from typing import Dict, Optional

from .types import JobSpec, Layout, Watchdog

PODRUN_ENV_FILE = "/etc/podrun.env"
_JOB_HEREDOC = "__PODRUN_JOB_SH__"
_PY_HEREDOC = "__PODRUN_PY__"
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Files under layout.podrun. Keep in sync with podrun/client (heartbeat,
# status.json) and the status probe below.
HEARTBEAT_FILE = "heartbeat"
STATUS_FILE = "status.json"
RUN_PID_FILE = "run.pid"
RUN_LOG_FILE = "run.log"
RUN_EXIT_FILE = "run.exit"
JOB_SH_FILE = "job.sh"
WATCHDOG_PID_FILE = "watchdog.pid"
WATCHDOG_LOG_FILE = "watchdog.log"


def _export(name: str, value: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"not a valid environment variable name: {name!r}")
    return f"export {name}={shlex.quote(str(value))}"


# ---------------------------------------------------------------- prelude


def env_prelude(layout: Layout, run_id: str, extra_env: Optional[Dict[str, str]] = None) -> str:
    """Common head of every script: strict mode, secrets file, layout env,
    PYTHONPATH for the shipped package, dirs created, caches on the volume."""
    lines = [
        "set -euo pipefail",
        f"if [ -f {PODRUN_ENV_FILE} ]; then set -a; . {PODRUN_ENV_FILE}; set +a; fi",
        _export("PODRUN_RUN_ID", run_id),
        _export("PODRUN_WORKDIR", layout.workdir),
        _export("PODRUN_DATA", layout.data),
        _export("PODRUN_OUT", layout.out),
        _export("PODRUN_CACHE", layout.cache),
        _export("PODRUN_PODRUN", layout.podrun),
        'export PYTHONPATH="$PODRUN_PODRUN/pkg${PYTHONPATH:+:$PYTHONPATH}"',
    ]
    for k, v in (extra_env or {}).items():
        lines.append(_export(k, v))
    lines += [
        'mkdir -p "$PODRUN_WORKDIR" "$PODRUN_DATA" "$PODRUN_OUT" "$PODRUN_CACHE" "$PODRUN_PODRUN"',
        'export TORCH_HOME="$PODRUN_CACHE/torch" HF_HOME="$PODRUN_CACHE/huggingface"',
        'mkdir -p "$TORCH_HOME" "$HF_HOME"',
    ]
    return "\n".join(lines) + "\n"


def _section(title: str) -> str:
    return f'echo "--- {title} ---"'


# ---------------------------------------------------------------- setup

_PY_CHECK = f"""python3 - <<'{_PY_HEREDOC}'
import os, sys
want = tuple(int(x) for x in os.environ["PODRUN_MIN_PYTHON"].split("."))
have = sys.version_info[:len(want)]
if have < want:
    sys.exit("FATAL: this image ships Python %s; the job needs >= %s. Choose a newer image."
             % (sys.version.split()[0], os.environ["PODRUN_MIN_PYTHON"]))
require_cuda = os.environ.get("PODRUN_REQUIRE_CUDA", "1") != "0"
try:
    import torch
except ImportError:
    if require_cuda:
        sys.exit("FATAL: no torch in this image. Use a PyTorch image, or set env PODRUN_REQUIRE_CUDA=0.")
    print("torch: not installed (PODRUN_REQUIRE_CUDA=0, continuing)")
else:
    print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
    elif require_cuda:
        sys.exit("FATAL: torch cannot see the GPU. A '+cpu' version above means a CPU-only wheel. "
                 "Set env PODRUN_REQUIRE_CUDA=0 to run anyway.")
{_PY_HEREDOC}
"""


def build_setup_script(job_rendered: JobSpec, layout: Layout, run_id: str,
                       store_setup_cmd: Optional[str] = None) -> str:
    """Environment prep: sanity-check the interpreter and GPU, install the
    store's tooling, then the job's own `setup`.

    Minimum python is the job var `min_python` (default "3.9"). The CUDA
    assertion is on by default; a job that does not need a GPU sets
    `env.PODRUN_REQUIRE_CUDA = "0"`.
    """
    min_py = job_rendered.vars.get("min_python", "3.9")
    if not re.match(r"^\d+(\.\d+)*$", min_py):
        raise ValueError(f"vars.min_python must look like '3.11', got {min_py!r}")
    parts = [
        env_prelude(layout, run_id, job_rendered.env),
        'cd "$PODRUN_WORKDIR"',
        _section("python / torch"),
        "python3 -V",
        _export("PODRUN_MIN_PYTHON", min_py),
        _PY_CHECK,
    ]
    if store_setup_cmd:
        parts += [_section("store setup"), store_setup_cmd]
    if job_rendered.setup.strip():
        parts += [_section(f"setup: {job_rendered.name}"), job_rendered.setup]
    return "\n".join(parts) + "\n"


def build_source_script(job: JobSpec, layout: Layout, run_id: str) -> str:
    return "\n".join([env_prelude(layout, run_id, job.env), 'cd "$PODRUN_WORKDIR"',
                      _section(f"source: {job.name}"), job.source]) + "\n"


# ---------------------------------------------------------------- run


def _job_sh_body(job_rendered: JobSpec, layout: Layout, run_id: str) -> str:
    """The standalone script a detached job runs under nohup. It re-does the
    prelude itself so a relaunch (resume, or a watchdog-less shell) does not
    depend on the launcher's environment; and it records its exit status so
    the status probe can report it after the process is gone."""
    return (
        "#!/usr/bin/env bash\n"
        + env_prelude(layout, run_id, job_rendered.env)
        + f'trap \'echo "$?" > "$PODRUN_PODRUN/{RUN_EXIT_FILE}"\' EXIT\n'
        + 'cd "$PODRUN_WORKDIR"\n'
        + f'rm -f "$PODRUN_PODRUN/{RUN_EXIT_FILE}"\n'
        + job_rendered.run
        + "\n"
    )


def build_run_script(job_rendered: JobSpec, layout: Layout, run_id: str, detached: bool) -> str:
    """Attached: run the job inline, output streams back over ssh.

    Detached: write the job to `$PODRUN_PODRUN/job.sh` via a quoted heredoc,
    launch it under nohup, record the pid, and confirm after 2 s that it is
    still alive so an immediate crash fails this call rather than being
    discovered by `podrun status` an hour later.
    """
    head = [env_prelude(layout, run_id, job_rendered.env), 'cd "$PODRUN_WORKDIR"']
    if not detached:
        return "\n".join(head + [_section(f"run: {job_rendered.name}"), job_rendered.run]) + "\n"

    body = _job_sh_body(job_rendered, layout, run_id)
    if any(line.strip() == _JOB_HEREDOC for line in body.splitlines()):
        raise ValueError(f"job.run must not contain a line equal to the heredoc delimiter {_JOB_HEREDOC}")
    pid = f'"$PODRUN_PODRUN/{RUN_PID_FILE}"'
    tail = [
        _section(f"launch detached: {job_rendered.name}"),
        f'if [ -f {pid} ] && kill -0 "$(cat {pid})" 2>/dev/null; then',
        f'  echo "FATAL: a job is already running (pid $(cat {pid})); use resume/attach" >&2; exit 1',
        "fi",
        f'cat > "$PODRUN_PODRUN/{JOB_SH_FILE}" <<\'{_JOB_HEREDOC}\'',
        body.rstrip("\n"),
        _JOB_HEREDOC,
        f'chmod +x "$PODRUN_PODRUN/{JOB_SH_FILE}"',
        '_SETSID=""; command -v setsid >/dev/null 2>&1 && _SETSID=setsid  # own session: survive sshd tearing down the process group',
        f'nohup $_SETSID bash "$PODRUN_PODRUN/{JOB_SH_FILE}" > "$PODRUN_PODRUN/{RUN_LOG_FILE}" 2>&1 &',
        f"echo $! > {pid}",
        "sleep 2",
        f'if ! kill -0 "$(cat {pid})" 2>/dev/null; then',
        f'  echo "FATAL: job exited within 2s; tail of {RUN_LOG_FILE}:" >&2',
        f'  tail -n 40 "$PODRUN_PODRUN/{RUN_LOG_FILE}" >&2 || true',
        "  exit 1",
        "fi",
        f'echo "started pid $(cat {pid}), log: $PODRUN_PODRUN/{RUN_LOG_FILE}"',
    ]
    return "\n".join(head + tail) + "\n"


# ---------------------------------------------------------------- verify / save


def build_verify_script(job_rendered: JobSpec, layout: Layout, run_id: str) -> Optional[str]:
    """Check the output on the instance while it still exists: cheaper to
    find a bad file here than after termination."""
    if not job_rendered.verify or not job_rendered.verify.strip():
        return None
    return "\n".join([
        env_prelude(layout, run_id, job_rendered.env),
        'cd "$PODRUN_WORKDIR"',
        _section(f"verify: {job_rendered.name}"),
        job_rendered.verify,
    ]) + "\n"


def build_save_script(layout: Layout, run_id: str, save_cmd: Optional[str]) -> Optional[str]:
    """Push outputs via the store (`Store.save_cmd`). None when the store has
    nothing to do on the instance (the ssh store collects over ssh instead)."""
    if not save_cmd:
        return None
    return "\n".join([
        env_prelude(layout, run_id, {}),
        'cd "$PODRUN_WORKDIR"',
        _section("save outputs"),
        save_cmd,
    ]) + "\n"


# ---------------------------------------------------------------- watchdog


def build_watchdog_script(layout: Layout, run_id: str, *, provider_name: str, machine_id: str,
                          watchdog: Watchdog, provider_token_env: str = "PODRUN_PROVIDER_TOKEN") -> str:
    """Start `podrun.client.watchdog` as its own nohup process and confirm it
    is alive (INV-7, INV-20). The provider name and machine id are data the
    watchdog needs to call `release()` on itself; core does not branch on
    them (INV-11). The token itself is expected in `/etc/podrun.env` under
    `provider_token_env`; the script refuses to start without it, which
    makes the session fall back to attached semantics rather than leaving
    an unguarded machine.
    """
    pid = f'"$PODRUN_PODRUN/{WATCHDOG_PID_FILE}"'
    lines = [
        env_prelude(layout, run_id, {}),
        _export("PODRUN_PROVIDER", provider_name),
        _export("PODRUN_MACHINE_ID", machine_id),
        _export("PODRUN_MAX_LIFETIME_MIN", str(int(watchdog.max_lifetime_min))),
        _export("PODRUN_IDLE_TIMEOUT_MIN", str(int(watchdog.idle_timeout_min))),
        _export("PODRUN_PROVIDER_TOKEN_ENV", provider_token_env),
        f'export PODRUN_HEARTBEAT="$PODRUN_PODRUN/{HEARTBEAT_FILE}"',
        'export PODRUN_STARTED="$(date +%s)"',
        'if [ -z "${!PODRUN_PROVIDER_TOKEN_ENV:-}" ]; then',
        f'  echo "FATAL: $PODRUN_PROVIDER_TOKEN_ENV is not set in {PODRUN_ENV_FILE}; '
        'the watchdog cannot self-terminate" >&2',
        "  exit 1",
        "fi",
        'touch "$PODRUN_HEARTBEAT"',
        _section("watchdog"),
        f'if [ -f {pid} ] && kill -0 "$(cat {pid})" 2>/dev/null; then',
        f'  echo "watchdog already running (pid $(cat {pid}))"; exit 0',
        "fi",
        '_SETSID=""; command -v setsid >/dev/null 2>&1 && _SETSID=setsid  # own session: survive sshd tearing down the process group',
        f'nohup $_SETSID python3 -m podrun.client.watchdog > "$PODRUN_PODRUN/{WATCHDOG_LOG_FILE}" 2>&1 &',
        f"echo $! > {pid}",
        "sleep 1",
        f'if ! kill -0 "$(cat {pid})" 2>/dev/null; then',
        f'  echo "FATAL: watchdog exited within 1s; log:" >&2',
        f'  cat "$PODRUN_PODRUN/{WATCHDOG_LOG_FILE}" >&2 || true',
        "  exit 1",
        "fi",
        f'echo "watchdog pid $(cat {pid}): max-lifetime ${{PODRUN_MAX_LIFETIME_MIN}}m, '
        'idle-timeout ${PODRUN_IDLE_TIMEOUT_MIN}m"',
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- status probe

PROBE_SEPARATOR = "---PODRUN-PROBE---"


def build_status_probe_script(layout: Layout) -> str:
    """Used by `podrun attach` / `status` over ssh. Prints:

        <contents of status.json, or {}>
        ---PODRUN-PROBE---
        run_alive=0|1
        run_pid=<pid or ->
        run_exit=<code or ->
        heartbeat_age_s=<seconds or ->
        watchdog_alive=0|1

    Parse with `parse_status_probe()`. Never fails: no `set -e`, every
    lookup has a fallback, so a fresh machine answers `{}` and zeros.
    """
    pod = '"$PODRUN_PODRUN"'
    return "\n".join([
        "set -uo pipefail",
        _export("PODRUN_PODRUN", layout.podrun),
        f'if [ -s {pod}/{STATUS_FILE} ]; then cat {pod}/{STATUS_FILE}; else echo "{{}}"; fi',
        "echo",
        f"echo {PROBE_SEPARATOR}",
        f'pid=$(cat {pod}/{RUN_PID_FILE} 2>/dev/null || true)',
        'if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo run_alive=1; else echo run_alive=0; fi',
        'echo "run_pid=${pid:--}"',
        f'echo "run_exit=$(cat {pod}/{RUN_EXIT_FILE} 2>/dev/null || echo -)"',
        f'hb={pod}/{HEARTBEAT_FILE}',
        'if [ -f "$hb" ]; then',
        '  m=$(stat -c %Y "$hb" 2>/dev/null || stat -f %m "$hb" 2>/dev/null || echo 0)',
        '  echo "heartbeat_age_s=$(( $(date +%s) - m ))"',
        "else",
        '  echo "heartbeat_age_s=-"',
        "fi",
        f'wpid=$(cat {pod}/{WATCHDOG_PID_FILE} 2>/dev/null || true)',
        'if [ -n "$wpid" ] && kill -0 "$wpid" 2>/dev/null; then echo watchdog_alive=1; else echo watchdog_alive=0; fi',
    ]) + "\n"


def parse_status_probe(text: str) -> Dict[str, object]:
    """Turn the probe's stdout into {"status": dict, "run_alive": bool, ...}.
    A malformed status.json becomes {} rather than an exception: the probe
    must not be the thing that breaks `podrun status`."""
    import json

    head, _sep, tail = text.partition(PROBE_SEPARATOR)
    try:
        status = json.loads(head.strip() or "{}")
        if not isinstance(status, dict):
            status = {}
    except ValueError:
        status = {}
    out: Dict[str, object] = {"status": status, "run_alive": False, "run_pid": None,
                              "run_exit": None, "heartbeat_age_s": None, "watchdog_alive": False}
    for line in tail.splitlines():
        k, eq, v = line.strip().partition("=")
        if not eq:
            continue
        if k in ("run_alive", "watchdog_alive"):
            out[k] = v == "1"
        elif k in ("run_pid", "run_exit", "heartbeat_age_s"):
            out[k] = int(v) if v.lstrip("-").isdigit() and v != "-" else None
    return out
