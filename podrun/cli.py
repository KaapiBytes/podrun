"""Command line for podrun."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import job as jobmod
from .api import RunPodClient, RunPodError
from .lifecycle import (PodSession, build_spec, find_orphans, forget_pod,
                        wait_for_ssh, wait_for_sshd)
from .remote import Remote, RemoteError

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.json"


# ---------------------------------------------------------------- config


def load_config(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"No config at {path}.\n"
            "Copy config.example.json to config.json and edit the paths, then retry."
        )
    try:
        cfg = json.loads(path.read_text())
    except ValueError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}")

    for section in ("pod", "paths", "job"):
        if section not in cfg:
            raise SystemExit(f"{path} is missing the required '{section}' section.")
    for key in ("image", "gpu_type_id"):
        if not cfg["pod"].get(key):
            raise SystemExit(f"{path}: pod.{key} is required.")
    return cfg


def api_key(cfg: dict) -> str:
    key = os.environ.get("RUNPOD_API_KEY") or cfg.get("api_key") or ""
    if not key:
        raise SystemExit(
            "No RunPod API key.\n"
            "  export RUNPOD_API_KEY='...'   (preferred -- keeps it out of the config file)\n"
            "Create one in the RunPod console under Settings -> API Keys."
        )
    return key


def _client(cfg: dict) -> RunPodClient:
    return RunPodClient(api_key(cfg))


def _local_repo(cfg: dict) -> Path:
    p = Path(cfg["paths"]["local_repo"]).expanduser().resolve()
    if not (p / "scripts" / "embed_cifar100.py").exists():
        raise SystemExit(
            f"paths.local_repo ({p}) does not look like the decimate checkout -- "
            "scripts/embed_cifar100.py is not there."
        )
    return p


# ---------------------------------------------------------------- commands


def cmd_keys(args, cfg) -> int:
    client = _client(cfg)
    keys = client.ssh_keys()
    if not keys:
        print("No SSH public keys registered on this RunPod account.")
        print("Pods created with startSsh would be unreachable, so `run` will refuse to start.")
        print("\nRegister one in the console (Settings -> SSH Public Keys), pasting e.g.:")
        print("  cat ~/.ssh/id_ed25519.pub")
        return 1
    print(f"{len(keys)} registered SSH public key(s):")
    for k in keys:
        parts = k.split()
        label = parts[2] if len(parts) > 2 else "(no comment)"
        print(f"  {parts[0]:20} ...{parts[1][-12:]}  {label}")
    return 0


def cmd_gpus(args, cfg) -> int:
    client = _client(cfg)
    gpus = client.gpus(cloud=args.cloud)
    rows = []
    for g in gpus:
        price = g.get("price") or {}
        per_hr = price.get("onDemand") if isinstance(price, dict) else price
        mem = g.get("memory")
        avail = g.get("availability")
        rows.append((g.get("id", "?"), mem, per_hr, avail))
    rows.sort(key=lambda r: (r[2] is None, r[2] or 0))
    print(f"{'GPU TYPE ID':38} {'VRAM':>6} {'$/HR':>8}  AVAILABILITY")
    for gid, mem, price, avail in rows:
        mem_s = f"{mem} GB" if mem else "-"
        price_s = f"{price:.3f}" if isinstance(price, (int, float)) else "-"
        print(f"{gid:38} {mem_s:>6} {price_s:>8}  {avail if avail is not None else ''}")
    print("\nUse a GPU TYPE ID verbatim as pod.gpu_type_id in the config.")
    return 0


def cmd_orphans(args, cfg) -> int:
    client = _client(cfg)
    pods = find_orphans(client)
    if not pods:
        print("No podrun-created pods are alive. Nothing is billing.")
        return 0
    print(f"{len(pods)} podrun pod(s) still alive:\n")
    for p in pods:
        cost = p.get("cost")
        cost_s = f"${cost:.3f}/hr" if isinstance(cost, (int, float)) else "?"
        print(f"  {p.get('id'):22} {p.get('status'):14} {cost_s:12} {p.get('name','')}")
    if not args.terminate:
        print("\nRe-run with --terminate to kill them.")
        return 1
    rc = 0
    for p in pods:
        pid = p.get("id")
        try:
            client.terminate_pod(pid)
            forget_pod(pid)
            print(f"terminated {pid}")
        except RunPodError as exc:
            print(f"FAILED to terminate {pid}: {exc}", file=sys.stderr)
            rc = 1
    return rc


def cmd_kill(args, cfg) -> int:
    client = _client(cfg)
    try:
        client.terminate_pod(args.pod_id)
    except RunPodError as exc:
        if exc.status == 404:
            forget_pod(args.pod_id)
            print(f"{args.pod_id} does not exist (already terminated).")
            return 0
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    forget_pod(args.pod_id)
    print(f"terminated {args.pod_id}")
    return 0


def _print_plan(cfg: dict, spec: dict, repo: Path) -> None:
    paths, jb = cfg["paths"], cfg["job"]
    uploads = cfg.get("data_uploads", [])
    total = 0
    for u in uploads:
        p = Path(u["local"]).expanduser()
        if p.is_dir():
            total += jobmod.dir_size(p, tuple(u.get("excludes") or ()))
        elif p.exists():
            total += p.stat().st_size

    print("PLAN")
    print(f"  pod          {spec['name']}")
    print(f"  gpu          {spec['gpu']['id']} x{spec['gpu']['count']}  ({spec['cloud']})")
    print(f"  image        {spec['image']}")
    print(f"  disks        {spec['disk']} GB container"
          + (f" + {spec['mounts']['persistent']['size']} GB volume at {spec['mounts']['persistent']['path']}"
             if spec.get("mounts") else " (no volume)"))
    print(f"  ports        {', '.join(spec['ports'])}")
    print(f"  code         {repo}  ->  {paths['remote_repo']}")
    print(f"  data         {len(uploads)} path(s), {jobmod._human(total)}  ->  {paths['remote_data']}")
    print(f"  encoder      {jb['encoder']}  (batch {jb.get('batch_size', 256)}"
          + (", amp" if jb.get("amp") else "") + ")")
    print(f"  result       {jobmod.expected_out_name(jb)}  ->  {paths['local_out']}")


def cmd_run(args, cfg) -> int:
    repo = _local_repo(cfg)
    spec = build_spec(cfg)
    uploads_early = cfg.get("data_uploads", [])

    # --dry-run stays entirely offline: it is what you reach for when you are
    # not sure the config is right, and it should not need a working API key.
    if args.dry_run:
        _print_plan(cfg, spec, repo)
        missing_early = [u["local"] for u in uploads_early
                         if not Path(u["local"]).expanduser().exists()]
        if missing_early:
            print("\nMISSING local upload paths:")
            for m in missing_early:
                print(f"  {m}")
            return 2
        print("\n--dry-run: nothing created, nothing billed.")
        print("(The account's SSH keys were not checked -- that needs the API. Use `keys`.)")
        return 0

    client = _client(cfg)

    # Fail before spending money: no registered key means the pod would be
    # created, billed, and unreachable.
    keys = client.ssh_keys()
    if not keys:
        print("REFUSING TO CREATE A POD: this RunPod account has no registered SSH public key.",
              file=sys.stderr)
        print("A pod created now would bill you and be unreachable. Register one in the",
              file=sys.stderr)
        print("console (Settings -> SSH Public Keys), then re-run. See `podrun keys`.",
              file=sys.stderr)
        return 2

    uploads = cfg.get("data_uploads", [])
    missing = [u["local"] for u in uploads if not Path(u["local"]).expanduser().exists()]
    if missing:
        print("REFUSING TO CREATE A POD: these upload paths do not exist locally:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 2

    _print_plan(cfg, spec, repo)

    if not args.yes:
        print("\nThis creates a billable GPU pod.")
        try:
            if input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Aborted; nothing created.")
                return 1
        except EOFError:
            print("Aborted (no tty; pass --yes to run unattended).")
            return 1

    started = time.time()
    identity = cfg.get("ssh_identity")
    result_paths: List[Path] = []

    with PodSession(client, spec, keep_alive=args.keep_alive) as session:
        endpoint = wait_for_ssh(client, session.pod_id, timeout=cfg.get("provision_timeout", 900))
        remote = Remote(endpoint["host"], endpoint["port"], endpoint["username"], identity=identity)
        print(f"  ssh: {remote.describe()}")
        wait_for_sshd(remote, timeout=cfg.get("sshd_timeout", 300))
        print("  connected.\n")

        jobmod.upload_code(remote, repo, cfg["paths"]["remote_repo"])
        jobmod.upload_data(remote, uploads, cfg["paths"]["remote_data"], force=args.force_upload)
        print()

        remote.run(jobmod.build_setup_script(cfg))
        print()
        remote.run(jobmod.build_embed_script(cfg))
        print()

        if not args.skip_verify:
            remote.run(jobmod.build_verify_script(cfg))
            print()

        local_out = Path(cfg["paths"]["local_out"]).expanduser()
        result_paths = jobmod.download_results(remote, cfg, local_out)
        print()

    elapsed = time.time() - started
    print(f"\nDone in {elapsed/60:.1f} min.")
    for p in result_paths:
        if p.exists():
            print(f"  {p}  ({p.stat().st_size/1e6:.1f} MB)")
        else:
            print(f"  {p}  (MISSING -- expected but not downloaded)")
    return 0


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="podrun",
        description="Launch a RunPod GPU pod, upload Decimate's code and your local CIFAR "
                    "data, run the embedding step, download the result, terminate the pod.",
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help=f"Config JSON (default: {DEFAULT_CONFIG.name})")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="the whole pipeline: create, upload, embed, download, terminate")
    r.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    r.add_argument("--dry-run", action="store_true", help="print the plan and exit without creating a pod")
    r.add_argument("--keep-alive", action="store_true",
                   help="leave the pod running at the end (it keeps billing; use for debugging)")
    r.add_argument("--force-upload", action="store_true",
                   help="re-upload the data even if the pod already has a matching fingerprint")
    r.add_argument("--skip-verify", action="store_true", help="skip the on-pod output check")
    r.set_defaults(func=cmd_run)

    g = sub.add_parser("gpus", help="list GPU type ids, prices and availability")
    g.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default=None)
    g.set_defaults(func=cmd_gpus)

    k = sub.add_parser("keys", help="show the SSH public keys registered on the account")
    k.set_defaults(func=cmd_keys)

    o = sub.add_parser("orphans", help="find (and optionally kill) pods this tool left behind")
    o.add_argument("--terminate", action="store_true", help="terminate every pod found")
    o.set_defaults(func=cmd_orphans)

    x = sub.add_parser("kill", help="terminate one pod by id")
    x.add_argument("pod_id")
    x.set_defaults(func=cmd_kill)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    try:
        return args.func(args, cfg)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        print("If a pod was created, `python3 run.py orphans --terminate` will clean it up.",
              file=sys.stderr)
        return 130
    except (RunPodError, RemoteError, FileNotFoundError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
