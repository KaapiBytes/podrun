"""Command line for podrun.

This is the only module that knows about *both* a provider and a store; it
wires `core/` (session, transport, staging, scripts), the selected provider
and the selected store together for one job. Everything money-related is
delegated to `core/session.py` -- preflight (INV-1), intent-before-acquire
(INV-2), release-on-exit (INV-6), watchdog-or-release (INV-7).

    python3 run.py run <job> [--dry-run] [--yes] [--detach] ...
    python3 run.py status|attach|resume|fetch <run_id>
    python3 run.py gpus | keys | orphans [--terminate] | kill <machine_id>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .core import state
from .core.jobspec import JobSpecError, default_layout, load_job, render_job
from .core.scripts import (RUN_LOG_FILE, build_run_script, build_save_script,
                           build_setup_script, build_source_script, build_status_probe_script,
                           build_verify_script, build_watchdog_script,
                           env_prelude, parse_status_probe)
from .core.session import (KILL_COMMAND, AttachedSession, DetachedSession,
                           acquire_machine, find_orphans, preflight_or_raise,
                           release_with_retry, wait_ready, wait_sshd)
from .core.staging import CODE_EXCLUDES, dir_size, human, upload_code, upload_podrun
from .core.transport import Remote, RemoteError, identity_blockers
from .core.types import (Endpoint, Input, JobSpec, Layout, MachineReq, Phase,
                         RunRecord)
from .providers import NotFound, Provider, ProviderError, get_provider, provider_names
from .stores import Store, StoreError, get_store, verify_sink_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config.json"
JOBS_DIR = REPO_ROOT / "jobs"

_MACHINE_KEYS = {f.name for f in dataclasses.fields(MachineReq)}


class CliError(RuntimeError):
    """A usage / configuration problem. Printed bare, exit 1, nothing created."""


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- config


def _strip_comments(obj: Any) -> Any:
    """Keys starting with `_` are comments, at every level."""
    if isinstance(obj, dict):
        return {k: _strip_comments(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_comments(v) for v in obj]
    return obj


def load_config(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise CliError(
            f"No config at {path}.\n"
            "Copy config.example.json to config.json and edit it, then retry."
        )
    try:
        cfg = json.loads(path.read_text())
    except ValueError as exc:
        raise CliError(f"{path} is not valid JSON: {exc}")
    if not isinstance(cfg, dict):
        raise CliError(f"{path}: top level must be an object")
    cfg = _strip_comments(cfg)

    for key in ("provider", "store", "machine"):
        if key not in cfg:
            raise CliError(f"{path} is missing the required '{key}' key.")
    if not isinstance(cfg["machine"], dict):
        raise CliError(f"{path}: 'machine' must be an object (the default MachineReq).")
    _block(cfg, "providers", cfg["provider"], path)
    _block(cfg, "stores", cfg["store"], path)
    cfg["_path"] = str(path)
    return cfg


def _block(cfg: dict, section: str, name: str, path: Optional[Path] = None) -> dict:
    """`cfg[section][name]`, or a usable error naming what is missing."""
    where = path or cfg.get("_path") or "config"
    blocks = cfg.get(section)
    if not isinstance(blocks, dict) or name not in blocks:
        raise CliError(f"{where}: {section}.{name} block is required ({section[:-1]} {name!r} is selected).")
    block = blocks[name]
    if not isinstance(block, dict):
        raise CliError(f"{where}: {section}.{name} must be an object.")
    return block


# Display name and where to mint a key, per provider. Only used for error
# text, but this is the first thing a new user sees, so spell it properly.
_CONSOLE = {
    "runpod": ("RunPod", "https://console.runpod.io/user/settings -> API Keys"),
    "lambda": ("Lambda", "https://cloud.lambda.ai/api-keys"),
}


def api_key(provider_name: str, pcfg: dict) -> str:
    var = f"{provider_name.upper()}_API_KEY"
    key = os.environ.get(var) or pcfg.get("api_key") or ""
    if not key:
        label, where = _CONSOLE.get(provider_name, (provider_name, "the provider's console"))
        raise CliError(
            f"No {label} API key. Every command except `--dry-run` needs one.\n"
            f"  export {var}='...'   (preferred -- keeps it out of the config file)\n"
            f"  or set providers.{provider_name}.api_key in your config.\n"
            f"Create one at {where}."
        )
    return str(key)


def _provider(cfg: dict, name: str) -> Provider:
    if name not in provider_names():
        raise CliError(f"unknown provider {name!r}; known: {', '.join(provider_names())}")
    block = _block(cfg, "providers", name)
    return get_provider(name, {**block, "api_key": api_key(name, block)})


def _store(cfg: dict, name: str) -> Store:
    return get_store(name, _block(cfg, "stores", name))


def _provider_name(args, cfg: dict, fallback: Optional[str] = None) -> str:
    return getattr(args, "provider", None) or fallback or cfg["provider"]


def _store_name(args, cfg: dict, fallback: Optional[str] = None) -> str:
    return getattr(args, "store", None) or fallback or cfg["store"]


def _local_out(cfg: dict, store_name: str, run_id: str) -> Path:
    configured = _block(cfg, "stores", store_name).get("local_out")
    if configured:
        return Path(str(configured)).expanduser()
    return Path("~/podrun-out").expanduser() / run_id


# ---------------------------------------------------------------- jobs


def resolve_job_path(arg: str) -> Path:
    """A path, or a bare name looked up as jobs/<name>.json."""
    p = Path(arg).expanduser()
    if p.is_file():
        return p
    candidates = [JOBS_DIR / f"{arg}.json", JOBS_DIR / arg]
    for c in candidates:
        if c.is_file():
            return c
    raise JobSpecError(f"job not found: {arg} (looked at {p} and {candidates[0]})")


def _machine_overrides(job_path: Path) -> Dict[str, Any]:
    """The keys the job's `machine` block actually spells out, so the overlay
    on the config default is per-field (a job that says only `gpu` keeps the
    config's image and volume)."""
    try:
        raw = _strip_comments(json.loads(Path(job_path).read_text()))
    except (OSError, ValueError):
        return {}
    m = raw.get("machine") if isinstance(raw, dict) else None
    return dict(m) if isinstance(m, dict) else {}


def build_machine_req(cfg_machine: dict, job_overrides: Dict[str, Any]) -> MachineReq:
    merged: Dict[str, Any] = dict(cfg_machine)
    merged.update(job_overrides)
    bad = sorted(set(merged) - _MACHINE_KEYS)
    if bad:
        raise CliError(f"machine: unknown key(s) {', '.join(bad)}; known: {', '.join(sorted(_MACHINE_KEYS))}")
    if not merged.get("gpu"):
        raise CliError("machine.gpu is required (config 'machine' block or the job's 'machine' block). "
                       "Find ids with: python3 run.py gpus")
    merged["regions"] = tuple(str(r) for r in (merged.get("regions") or ()))
    return MachineReq(**merged)


def _layout_for(cfg: dict, job_name: str) -> Layout:
    return default_layout(job_name, cfg.get("instance_root", "/workspace"))


def _layout_from_record(cfg: dict, rec: RunRecord) -> Layout:
    saved = (rec.extra or {}).get("layout")
    if isinstance(saved, dict):
        try:
            return Layout(**saved)
        except TypeError:
            pass
    return _layout_for(cfg, rec.job)


def _job_path_from_record(rec: RunRecord) -> Path:
    saved = (rec.extra or {}).get("job_path")
    if saved and Path(saved).is_file():
        return Path(saved)
    return resolve_job_path(rec.job)


def _check_inputs_offline(store: Store, inputs: List[Input]) -> Tuple[str, List[str]]:
    """What can be checked without touching a machine: local paths exist
    (ssh store) or refs parse (hf store). Returns (headline, problems)."""
    if store.name == "ssh":
        missing = [i.ref for i in inputs if not Path(i.ref).expanduser().exists()]
        return "these input paths do not exist locally:", missing
    if store.name == "hf":
        from .stores.hf import parse_ref
        bad = []
        for i in inputs:
            try:
                parse_ref(i.ref)
            except StoreError as exc:
                bad.append(str(exc))
        return "these input refs are malformed:", bad
    return "", []


def build_instance_env(store: Store, rendered: JobSpec, run_id: str, *, detached: bool,
                       provider_name: str, provider_key: Optional[str], resume: bool = False) -> Dict[str, str]:
    """Everything the instance gets through the provider's env mechanism.

    Secrets are copied from *this* environment, never from a file in the
    code tree (INV-15); a missing one fails here, before anything is
    created. The provider token only travels on detached runs, where the
    watchdog needs it to terminate the machine; an attached run has the
    laptop for that and gets no credential it does not need.
    """
    env: Dict[str, str] = {}
    env.update(store.instance_env(run_id))
    env.update(rendered.env)
    for key in store.secret_env_keys():
        value = os.environ.get(key)
        if not value:
            raise CliError(
                f"{key} is not set in your environment, and the {store.name} store needs it "
                f"on the instance.\n  export {key}='...'\nNothing was created."
            )
        env[key] = value
    env["PODRUN_RUN_ID"] = run_id
    if resume:
        env["PODRUN_RESUME"] = "1"
    if detached:
        env["PODRUN_PROVIDER"] = provider_name
        env["PODRUN_PROVIDER_TOKEN"] = provider_key or ""
    return env


# ---------------------------------------------------------------- plan


def _input_bytes(store: Store, inputs: List[Input]) -> Optional[int]:
    if store.name != "ssh":
        return None
    total = 0
    for i in inputs:
        p = Path(i.ref).expanduser()
        if p.is_dir():
            total += dir_size(p, tuple(i.excludes))
        elif p.exists():
            total += p.stat().st_size
    return total


def _print_plan(*, job: JobSpec, rendered: JobSpec, req: MachineReq, layout: Layout,
                provider_name: str, store: Store, run_id: str, detached: bool,
                local_out: Path) -> None:
    code_bytes = dir_size(job.code_local, tuple(CODE_EXCLUDES) + tuple(job.code_excludes))
    in_bytes = _input_bytes(store, rendered.inputs)

    print("PLAN")
    print(f"  run          {run_id}")
    print(f"  machine      podrun-{run_id}")
    print(f"  gpu          {req.gpu} x{req.gpu_count}")
    print(f"  regions      {', '.join(req.regions) if req.regions else 'any'}")
    print(f"  image        {req.image or '(provider default)'}")
    print(f"  disks        {req.disk_gb} GB container"
          + (f" + {req.volume_gb} GB volume at {req.volume_path}" if req.volume_gb else " (no volume)"))
    print(f"  provider     {provider_name}")
    print(f"  store        {store.name}")
    print(f"  code         {job.code_local}  ->  {layout.workdir}  ({human(code_bytes)})")
    n = len(rendered.inputs)
    if in_bytes is not None:
        print(f"  inputs       {n} path(s), {human(in_bytes)}  ->  {layout.data}")
    else:
        print(f"  inputs       {n} ref(s), pulled by the instance  ->  {layout.data}")
    for i in rendered.inputs:
        note = f"  (excluding {', '.join(i.excludes)})" if i.excludes else ""
        print(f"                 {i.ref}  ->  {i.dest}{note}")
    if rendered.source:
        print("  source       on-instance command after setup, before run")
    if rendered.outputs:
        dest = local_out if store.save_cmd(layout, rendered.outputs, run_id) is None else f"{store.name} store, then {local_out}"
        print(f"  sinks        {len(rendered.outputs)} file(s)  ->  {dest}")
        for o in rendered.outputs:
            print(f"                 {o.src}")
    else:
        print("  outputs      none declared")
    print(f"  mode         {'detached' if detached else 'attached'}")
    if detached:
        wd = job.watchdog
        print(f"  watchdog     max-lifetime {wd.max_lifetime_min} min, idle-timeout {wd.idle_timeout_min} min")


def _confirm() -> bool:
    print("\nThis creates a billable GPU machine.")
    try:
        if input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted; nothing created.")
            return False
    except EOFError:
        print("Aborted (no tty; pass --yes to run unattended).")
        return False
    return True


# ---------------------------------------------------------------- run / resume


def _collect(store: Store, remote: Optional[Remote], job: JobSpec, layout: Layout,
             run_id: str, local_out: Path) -> List[Path]:
    if not job.sink_manifest:
        return store.collect(remote, job.outputs, layout, run_id, local_out)

    # Keep partial downloads out of the result directory. Publish the manifest
    # last so a consumer can use it to verify the complete set.
    local_out.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        with tempfile.TemporaryDirectory(dir=local_out, prefix=".podrun-") as tmp:
            staging = Path(tmp)
            try:
                store.collect(remote, job.outputs, layout, run_id, staging)
                files = [staging / o.src for o in job.outputs]
                root = staging.resolve()
                for path in files:
                    if not path.is_file() or path.resolve() != root / path.relative_to(staging):
                        raise StoreError(f"expected a downloaded regular file: {path.relative_to(staging)}")
                manifest = staging / job.sink_manifest
                verify_sink_manifest(manifest, files)
            except (RemoteError, StoreError, OSError) as exc:
                if attempt:
                    raise CliError(f"sink transfer failed twice: {exc}") from exc
                _log(f"Sink transfer failed: {exc}. Retrying once.")
                continue
            for path in sorted(files, key=lambda p: p == manifest):
                target = local_out / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
            _log(f"Verified SHA-256 for {len(files) - 1} downloaded sink files.")
            return [local_out / o.src for o in job.outputs]


def _execute(args, cfg: dict, job: JobSpec, job_path: Path, *, run_id: Optional[str],
             detached: bool, resume: bool, store_name: Optional[str] = None) -> int:
    """The whole pipeline for `run` and `resume`. `run_id=None` mints one."""
    provider_name = _provider_name(args, cfg)
    store_name = _store_name(args, cfg, store_name)
    store = _store(cfg, store_name)
    req = build_machine_req(cfg["machine"], _machine_overrides(job_path))
    layout = _layout_for(cfg, job.name)
    run_id = run_id or state.new_run_id(job.name)
    rendered = render_job(job, layout, run_id)
    mode = "detached" if detached else "attached"
    local_out = _local_out(cfg, store_name, run_id)
    headline, problems = _check_inputs_offline(store, rendered.inputs)

    def plan() -> None:
        _print_plan(job=job, rendered=rendered, req=req, layout=layout, provider_name=provider_name,
                    store=store, run_id=run_id, detached=detached, local_out=local_out)

    # --dry-run stays entirely offline: it is what you reach for when you are
    # not sure the job is right, and it must not need a working API key.
    if args.dry_run:
        plan()
        if problems:
            print(f"\nMISSING -- {headline}")
            for p in problems:
                print(f"  {p}")
            return 2
        unset = [k for k in store.secret_env_keys() if not os.environ.get(k)]
        if unset:
            print(f"\nNOTE: {', '.join(unset)} not set; a real run refuses before creating anything.")
        print("\n--dry-run: nothing created, nothing billed.")
        print("(The account's SSH keys were not checked -- that needs the API. Use `keys`.)")
        return 0

    provider = _provider(cfg, provider_name)

    # INV-1: fail before spending money. No usable SSH key means the machine
    # would be created, billed, and unreachable. Two halves to that: the
    # provider must have a key registered, and *our* key must be usable
    # without a prompt. The second is local and free, so check it first.
    local_blockers = identity_blockers(cfg.get("ssh_identity"))
    if local_blockers:
        print("REFUSING TO CREATE A MACHINE:", file=sys.stderr)
        for b in local_blockers:
            print(f"  - {b}", file=sys.stderr)
        return 2

    try:
        preflight_or_raise(provider)
    except ProviderError as exc:
        print(f"REFUSING TO CREATE A MACHINE: {exc}", file=sys.stderr)
        print("A machine created now would bill you and be unreachable. Fix the above,",
              file=sys.stderr)
        print("then re-run. See `python3 run.py keys`.", file=sys.stderr)
        return 2

    if problems:
        print(f"REFUSING TO CREATE A MACHINE: {headline}", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 2

    # INV-15: secrets are resolved (and missing ones refused) before acquire.
    instance_env = build_instance_env(
        store, rendered, run_id, detached=detached, provider_name=provider.name,
        provider_key=api_key(provider_name, _block(cfg, "providers", provider_name)) if detached else None,
        resume=resume,
    )

    plan()
    if not args.yes and not _confirm():
        return 1

    started = time.time()
    results: List[Path] = []
    save_cmd = store.save_cmd(layout, rendered.outputs, run_id)

    machine = acquire_machine(provider, req, run_id=run_id, job_name=job.name, mode=mode,
                              env=instance_env, user_data=None, store_name=store.name, log=_log)
    _remember(run_id, layout=dataclasses.asdict(layout), job_path=str(job_path))

    if detached:
        session: Any = DetachedSession(provider, machine, run_id=run_id, log=_log)
    else:
        session = AttachedSession(provider, machine, keep_alive=args.keep_alive, run_id=run_id, log=_log)

    with session:
        endpoint = wait_ready(provider, machine, timeout=int(cfg.get("provision_timeout", 900)),
                              run_id=run_id, log=_log)
        remote = Remote(endpoint.host, endpoint.port, endpoint.user, identity=cfg.get("ssh_identity"))
        print(f"  ssh: {remote.describe()}")
        wait_sshd(remote, timeout=int(cfg.get("sshd_timeout", 300)), log=_log)
        print("  connected.\n")

        upload_podrun(layout=layout, remote=remote)
        upload_code(remote, job.code_local, layout, extra_excludes=job.code_excludes)
        store.stage(remote, rendered.inputs, layout, force=args.force_stage)
        print()

        remote.run(build_setup_script(rendered, layout, run_id, store.setup_cmd()))
        if rendered.source:
            remote.run(build_source_script(rendered, layout, run_id))
        print()
        remote.run(build_run_script(rendered, layout, run_id, detached=detached))
        print()

        if detached:
            # INV-7: the watchdog must be confirmed before the CLI lets go.
            remote.run(build_watchdog_script(layout, run_id, provider_name=provider.name,
                                             machine_id=machine.id, watchdog=job.watchdog))
            session.confirm_watchdog()
            _remember(run_id, detached=True)
        else:
            if not args.skip_verify:
                verify = build_verify_script(rendered, layout, run_id)
                if verify is not None:
                    remote.run(verify)
                    print()
            save = build_save_script(layout, run_id, save_cmd)
            if save is not None:
                remote.run(save)
                print()
            else:
                # INV-17: the ssh store pulls outputs while the machine exists.
                results = _collect(store, remote, rendered, layout, run_id, local_out)
                print()

    if detached:
        wd = job.watchdog
        print()
        print(f"Run {run_id} is running detached on machine {machine.id} ({provider.name}).")
        print(f"The watchdog terminates it after {wd.max_lifetime_min} min, or {wd.idle_timeout_min} min "
              "without a heartbeat -- this CLI will not.")
        print(f"  status:  python3 run.py status {run_id}")
        print(f"  logs:    python3 run.py attach {run_id}")
        print(f"  fetch:   python3 run.py fetch {run_id}")
        print(f"  kill:    {KILL_COMMAND.format(machine_id=machine.id)}")
        return 0

    if session.released is False:
        raise CliError(f"Could not confirm termination of {machine.id} on {provider.name}.")

    # A store with an instance-side save can deliver after release.
    if save_cmd is not None:
        results = _collect(store, None, rendered, layout, run_id, local_out)

    elapsed = time.time() - started
    print(f"\nDone in {elapsed / 60:.1f} min.")
    for p in results:
        if p.exists():
            print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"  {p}  (MISSING -- expected but not downloaded)")
    return 0


def _remember(run_id: str, **extra: Any) -> None:
    """Merge into the record's `extra` (state.update replaces whole fields)."""
    rec = state.get_run(run_id)
    merged = dict(rec.extra) if rec else {}
    merged.update(extra)
    state.update(run_id, extra=merged)


def cmd_run(args, cfg: dict) -> int:
    job_path = resolve_job_path(args.job)
    job = load_job(job_path)
    detached = bool(args.detach) or job.mode == "detached"
    return _execute(args, cfg, job, job_path, run_id=None, detached=detached, resume=False)


def cmd_resume(args, cfg: dict) -> int:
    rec = _record(args.run_id)
    if rec.machine_id:
        provider = _provider(cfg, rec.provider)
        try:
            m = provider.describe(rec.machine_id)
            if provider.phase(m) is not Phase.GONE:
                raise CliError(
                    f"machine {rec.machine_id} for run {rec.run_id} is still alive ({m.status}).\n"
                    f"Check it with `python3 run.py status {rec.run_id}`, or kill it first:\n"
                    f"  {KILL_COMMAND.format(machine_id=rec.machine_id)}"
                )
        except NotFound:
            pass
    job_path = _job_path_from_record(rec)
    job = load_job(job_path)
    print(f"Resuming {rec.run_id} ({job.name}) from {job_path}; the instance-side client picks up "
          "the latest checkpoint from the store.")
    args.detach = True
    return _execute(args, cfg, job, job_path, run_id=rec.run_id, detached=True, resume=True,
                    store_name=rec.store)


# ---------------------------------------------------------------- status / attach / fetch


def _record(run_id: str) -> RunRecord:
    rec = state.get_run(run_id)
    if rec is None:
        known = ", ".join(r.run_id for r in state.list_runs()) or "(none)"
        raise CliError(f"no run {run_id!r} in {state.state_file()}. Known runs: {known}")
    return rec


def _live_machine(provider: Provider, rec: RunRecord, verb: str):
    """The run's machine, or a CliError explaining why there is nothing to `verb`."""
    mid = rec.machine_id or (rec.extra or {}).get("killed_machine")
    if not mid:
        raise CliError(f"run {rec.run_id} has no machine id recorded; nothing to {verb}.")
    machine = None
    if rec.machine_id:
        try:
            machine = provider.describe(rec.machine_id)
        except NotFound:
            machine = None
    if machine is None or provider.phase(machine) is Phase.GONE:
        raise CliError(f"machine {mid} for run {rec.run_id} is gone; nothing to {verb}. "
                       "Try `status`, `fetch` or `resume`.")
    return machine


def _release_keeping_runs(provider: Provider, machine_id: str) -> bool:
    """`release_with_retry`, but a *detached* run whose machine this was
    stays in the state file with `machine_id=None`, so `resume` and `fetch`
    still know the job and the run id after a `kill`. Attached runs are
    forgotten with their machine, as before."""
    kept = [r for r in state.list_runs() if r.machine_id == machine_id and r.mode == "detached"]
    ok = release_with_retry(provider, machine_id, log=_log)
    if ok:
        for r in kept:
            r.machine_id = None
            r.endpoint = None
            r.extra = {**(r.extra or {}), "killed_machine": machine_id}
            state.record_intent(r)
    return ok


def _endpoint_for(provider: Provider, machine, rec: RunRecord) -> Optional[Endpoint]:
    ep = provider.endpoint(machine) if machine is not None else None
    if ep is None and rec.endpoint:
        try:
            ep = Endpoint(**rec.endpoint)
        except TypeError:
            ep = None
    return ep


def _remote_for(cfg: dict, ep: Endpoint) -> Remote:
    return Remote(ep.host, ep.port, ep.user, identity=cfg.get("ssh_identity"))


def _age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 90:
        return f"{seconds}s"
    if seconds < 5400:
        return f"{seconds // 60}m"
    return f"{seconds / 3600:.1f}h"


def cmd_status(args, cfg: dict) -> int:
    rec = _record(args.run_id)
    print(f"run          {rec.run_id}")
    print(f"job          {rec.job}")
    print(f"provider     {rec.provider}")
    print(f"store        {rec.store or '?'}")
    print(f"mode         {rec.mode}")
    print(f"started      {_age(time.time() - rec.created)} ago")
    killed = (rec.extra or {}).get("killed_machine")
    machine = None
    phase = Phase.GONE
    if rec.machine_id:
        print(f"machine      {rec.machine_id}")
        provider = _provider(cfg, rec.provider)
        try:
            machine = provider.describe(rec.machine_id)
            phase = provider.phase(machine)
            price = f"  ${machine.price_per_hour:.3f}/hr" if machine.price_per_hour is not None else ""
            print(f"phase        {phase.value} ({machine.status}){price}")
        except NotFound:
            print("phase        gone (provider reports not found)")
    elif killed:
        print(f"machine      {killed} (killed; `python3 run.py resume {rec.run_id}` relaunches it)")
    else:
        print("machine      (no id recorded -- acquire never returned; check `orphans`)")

    layout = _layout_from_record(cfg, rec)
    if phase is Phase.READY:
        ep = _endpoint_for(provider, machine, rec)
        if ep is None:
            print("probe        no ssh endpoint known yet")
        else:
            try:
                info = parse_status_probe(_remote_for(cfg, ep).capture(build_status_probe_script(layout)))
            except RemoteError as exc:
                print(f"probe        failed: {exc}")
            else:
                _print_probe(info)
        return 0

    if phase is Phase.GONE and rec.store == "hf":
        store = _store(cfg, "hf")
        pull = getattr(store, "pull_file", None)
        if pull is not None:
            with tempfile.TemporaryDirectory() as td:
                try:
                    doc = json.loads(Path(pull(rec.run_id, "status.json", Path(td) / "status.json")).read_text())
                except (StoreError, ValueError, OSError) as exc:
                    print(f"status.json  not readable from the bucket: {exc}")
                else:
                    print("status.json  (from the bucket; the machine is gone)")
                    _print_status_doc(doc)
    return 0


def _print_status_doc(doc: Dict[str, Any]) -> None:
    for k in sorted(doc):
        if k in ("heartbeat", "updated") and isinstance(doc[k], (int, float)):
            print(f"  {k:12} {_age(time.time() - doc[k])} ago")
        else:
            print(f"  {k:12} {doc[k]}")


def _print_probe(info: Dict[str, Any]) -> None:
    status = info.get("status") or {}
    if isinstance(status, dict) and status:
        print("status.json")
        _print_status_doc(status)
    alive = info.get("run_alive")
    pid = info.get("run_pid")
    print(f"run.pid      {pid if pid is not None else '-'}  ({'alive' if alive else 'not running'})")
    exit_code = info.get("run_exit")
    print(f"exit code    {exit_code if exit_code is not None else '- (still running or never finished)'}")
    hb = info.get("heartbeat_age_s")
    print(f"heartbeat    {_age(hb) + ' ago' if hb is not None else 'never'}")
    print(f"watchdog     {'alive' if info.get('watchdog_alive') else 'NOT running'}")


def cmd_attach(args, cfg: dict) -> int:
    rec = _record(args.run_id)
    provider = _provider(cfg, rec.provider)
    machine = _live_machine(provider, rec, "attach to")
    ep = _endpoint_for(provider, machine, rec)
    if ep is None:
        raise CliError(f"machine {rec.machine_id} is {machine.status} and has no ssh endpoint yet.")
    layout = _layout_from_record(cfg, rec)
    remote = _remote_for(cfg, ep)
    print(f"Following {layout.podrun}/{RUN_LOG_FILE} on {rec.machine_id}; Ctrl-C detaches and leaves the machine alone.\n")
    script = env_prelude(layout, rec.run_id) + f'tail -n 50 -f "$PODRUN_PODRUN/{RUN_LOG_FILE}"\n'
    try:
        remote.run(script, check=False)
    except KeyboardInterrupt:
        print("\nDetached. The machine is still running.", file=sys.stderr)
        return 130
    return 0


def cmd_fetch(args, cfg: dict) -> int:
    rec = _record(args.run_id)
    store_name = _store_name(args, cfg, rec.store)
    store = _store(cfg, store_name)
    # Older completed jobs may have sourced their dataset inside setup.
    job = load_job(_job_path_from_record(rec), check_code_dir=False, require_source=False)
    layout = _layout_from_record(cfg, rec)
    rendered = render_job(job, layout, rec.run_id)
    local_out = _local_out(cfg, store_name, rec.run_id)

    remote: Optional[Remote] = None
    if store.save_cmd(layout, rendered.outputs, rec.run_id) is None:
        # Outputs only exist on the machine: it has to be alive.
        provider = _provider(cfg, rec.provider)
        try:
            machine = _live_machine(provider, rec, "fetch from")
        except CliError as exc:
            raise CliError(f"{exc}\nThe {store.name} store keeps outputs on the machine, so they went "
                           "with it. Use the hf store for runs whose outputs must outlive the machine.")
        ep = _endpoint_for(provider, machine, rec)
        if ep is None:
            raise CliError(f"machine {rec.machine_id} is {machine.status} with no ssh endpoint; cannot fetch yet.")
        remote = _remote_for(cfg, ep)

    results = _collect(store, remote, rendered, layout, rec.run_id, local_out)
    for p in results:
        if p.exists():
            print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"  {p}  (MISSING -- expected but not downloaded)")
    return 0


# ---------------------------------------------------------------- account commands


def cmd_gpus(args, cfg: dict) -> int:
    provider = _provider(cfg, _provider_name(args, cfg))
    rows = list(provider.catalog())
    rows.sort(key=lambda r: (r.get("price_per_hour") is None, r.get("price_per_hour") or 0.0))
    # Providers report placement differently: Lambda enumerates regions with
    # capacity, RunPod places for you and reports an availability band. Label
    # the column for whichever this provider actually returned.
    last_col = "REGIONS" if any(r.get("regions") for r in rows) else "AVAILABILITY"
    print(f"{'ID':38} {'GPUS':>4} {'VRAM':>6} {'$/HR':>8}  {last_col}")
    for r in rows:
        price = r.get("price_per_hour")
        vram = r.get("vram_gb")
        gpus = r.get("gpus")
        regions = ", ".join(str(x) for x in (r.get("regions") or []))
        if not regions and r.get("availability") is not None:
            regions = str(r["availability"])
        gpus_s = str(gpus) if gpus is not None else "-"
        vram_s = f"{vram} GB" if vram is not None else "-"
        price_s = f"{price:.3f}" if isinstance(price, (int, float)) else "-"
        print(f"{str(r.get('id', '?')):38} {gpus_s:>4} {vram_s:>6} {price_s:>8}  {regions}")
    print(f"\nUse an ID verbatim as machine.gpu in config.json or in a job's machine block ({provider.name}).")
    if last_col == "AVAILABILITY":
        print("Prefer HIGH or MEDIUM: a LOW/NONE type is likely to refuse the launch.")
    return 0


def _ssh_key_labels(provider: Provider) -> List[str]:
    """Display only. The Protocol's contract is `preflight`; this peeks at
    the two known key-list endpoints for a friendlier `keys` and gives up
    quietly for anything else."""
    http = getattr(provider, "http", None)
    if http is None:
        return []
    try:
        if provider.name == "runpod":
            data = http.get("/v2/account/ssh-keys") or {}
            keys = data.get("keys", []) if isinstance(data, dict) else data
        elif provider.name == "lambda":
            data = http.get("/api/v1/ssh-keys")
            keys = data.get("data", []) if isinstance(data, dict) else data
        else:
            return []
    except ProviderError:
        return []
    labels = []
    for k in keys or []:
        if isinstance(k, dict):
            labels.append(str(k.get("name") or k.get("id") or k.get("publicKey") or k))
        else:
            parts = str(k).split()
            if len(parts) >= 2:
                labels.append(f"{parts[0]:20} ...{parts[1][-12:]}  {parts[2] if len(parts) > 2 else '(no comment)'}")
            else:
                labels.append(str(k))
    return labels


def cmd_keys(args, cfg: dict) -> int:
    provider = _provider(cfg, _provider_name(args, cfg))
    # Both halves of "can we actually reach a machine we pay for": the key the
    # provider will install, and the key we will connect with. Reporting only
    # the first says "ok" while `run` is still doomed to time out at sshd.
    blockers = identity_blockers(cfg.get("ssh_identity")) + list(provider.preflight() or [])
    if blockers:
        print(f"{provider.name}: `run` will REFUSE to create a machine:")
        for b in blockers:
            print(f"  - {b}")
        return 1
    print(f"{provider.name}: ok -- a usable SSH key is registered; `run` will not be blocked here.")
    for label in _ssh_key_labels(provider):
        print(f"  {label}")
    return 0


def cmd_orphans(args, cfg: dict) -> int:
    provider = _provider(cfg, _provider_name(args, cfg))
    machines = find_orphans(provider)
    if not machines:
        print(f"No podrun-created machines are alive on {provider.name}. Nothing is billing.")
        return 0
    print(f"{len(machines)} podrun machine(s) still alive on {provider.name}:\n")
    for m in machines:
        cost = f"${m.price_per_hour:.3f}/hr" if m.price_per_hour is not None else "?"
        print(f"  {m.id:22} {m.status:14} {cost:12} {m.name}")
    if not args.terminate:
        print("\nRe-run with --terminate to kill them.")
        return 1
    rc = 0
    for m in machines:
        if not _release_keeping_runs(provider, m.id):
            rc = 1
    return rc


def cmd_kill(args, cfg: dict) -> int:
    provider = _provider(cfg, _provider_name(args, cfg))
    return 0 if _release_keeping_runs(provider, args.machine_id) else 1


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="podrun",
        description="Rent a GPU, ship a job to it, get the results back, stop paying.",
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help=f"Config JSON (default: {DEFAULT_CONFIG.name})")
    sub = p.add_subparsers(dest="command", required=True)

    # `--config` is also accepted after the subcommand (`run x --config y`).
    # SUPPRESS keeps the subparser from overwriting the top-level default.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    prov = argparse.ArgumentParser(add_help=False, parents=[common])
    prov.add_argument("--provider", choices=provider_names(), default=None,
                      help="override the config's provider")
    stor = argparse.ArgumentParser(add_help=False)
    stor.add_argument("--store", choices=["ssh", "hf"], default=None,
                      help="override the config's store")

    r = sub.add_parser("run", parents=[prov, stor],
                       help="create a machine, stage, run, collect, release (or detach)")
    r.add_argument("job", help="jobs/<name>.json, or a path to a job file")
    r.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    r.add_argument("--dry-run", action="store_true",
                   help="print the plan and exit without touching any API")
    r.add_argument("--keep-alive", action="store_true",
                   help="leave the machine running at the end (it keeps billing; for debugging)")
    r.add_argument("--detach", action="store_true",
                   help="launch under nohup + watchdog and return (implied by mode=detached)")
    r.add_argument("--force-stage", action="store_true",
                   help="re-stage inputs even if the instance already has them")
    r.add_argument("--skip-verify", action="store_true", help="skip the on-instance output check")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("status", parents=[common], help="where a run is: machine phase, heartbeat, step, exit code")
    s.add_argument("run_id")
    s.set_defaults(func=cmd_status)

    a = sub.add_parser("attach", parents=[common], help="follow a detached run's log (Ctrl-C leaves it running)")
    a.add_argument("run_id")
    a.set_defaults(func=cmd_attach)

    rs = sub.add_parser("resume", parents=[prov, stor],
                        help="relaunch a detached run on a fresh machine with the same run id")
    rs.add_argument("run_id")
    rs.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    rs.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    rs.add_argument("--force-stage", action="store_true", help="re-stage inputs")
    rs.set_defaults(func=cmd_resume, keep_alive=False, skip_verify=False, detach=True)

    f = sub.add_parser("fetch", parents=[common, stor], help="bring a run's outputs to this laptop")
    f.add_argument("run_id")
    f.set_defaults(func=cmd_fetch)

    g = sub.add_parser("gpus", parents=[prov], help="list GPU ids, prices and regions")
    g.set_defaults(func=cmd_gpus)

    k = sub.add_parser("keys", parents=[prov], help="check the account's SSH key situation")
    k.set_defaults(func=cmd_keys)

    o = sub.add_parser("orphans", parents=[prov],
                       help="find (and optionally kill) machines this tool left behind")
    o.add_argument("--terminate", action="store_true", help="terminate every machine found")
    o.set_defaults(func=cmd_orphans)

    x = sub.add_parser("kill", parents=[prov], help="terminate one machine by id")
    x.add_argument("machine_id")
    x.set_defaults(func=cmd_kill)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        return args.func(args, cfg)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        print("If a machine was created, `python3 run.py orphans --terminate` will clean it up.",
              file=sys.stderr)
        return 130
    except CliError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (ProviderError, RemoteError, StoreError, FileNotFoundError, JobSpecError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
