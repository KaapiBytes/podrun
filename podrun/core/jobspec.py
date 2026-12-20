"""Job specs: declarative JSON, validated at load time (INV-13).

A job is a JSON file. Commands are bash *templates*; the only substitution
is `{var}` for the documented set below. Nothing in a job is Python.

    {
      "name": "embed_cifar",
      "mode": "attached",                       // or "detached"
      "code": {"local": "~/code/decimate", "excludes": ["docs"]},
      "inputs":  [{"ref": "~/code/decimate/data/raw/cifar-10-batches-py",
                   "dest": "raw/cifar-10-batches-py", "excludes": []}],
      "outputs": [{"src": "cifar10n/embeddings_{encoder}.parquet",
                   "ref": "runs/{run_id}/"}],
      "setup":  "pip install -e '.[embed-pod]'",
      "run":    "python scripts/embed_cifar100.py --data-root {data}/raw "
                "--out {out}/cifar10n/embeddings.parquet --encoder {encoder}",
      "verify": "test -s {out}/cifar10n/embeddings_{encoder}.parquet",
      "env": {},
      "vars": {"encoder": "dinov2_vitb14"},
      "checkpoint_every": null,
      "watchdog": {"max_lifetime_min": 720, "idle_timeout_min": 30},
      "machine": {"gpu": "NVIDIA RTX A4000", "volume_gb": 30}   // optional MachineReq
    }

Rules:

  * Any key starting with `_` (at any level) is a comment and is ignored.
  * A job sources data through staged inputs, a source command, or both.
    It declares at least one sink. `outputs` is the original name for `sinks`.
    An optional `sink_manifest` names a declared SHA256SUMS file.
  * `setup`, `source`, `run`, `verify` may be a string or a list of strings (joined
    with newlines) so multi-line shell reads well in JSON.
  * Template variables: TEMPLATE_VARS (`workdir`, `data`, `out`, `cache`,
    `podrun`, `run_id`) plus the keys of `vars`. They are substituted in
    `setup`, `source`, `run`, `verify`, `sinks[].src`, `sinks[].ref` and `env`
    values. A `{name}` outside that set is a JobSpecError at load time,
    never a KeyError at run time. `{{` and `}}` are literal braces.
  * The same values are also exported to the instance as env vars
    (`PODRUN_WORKDIR`, `PODRUN_DATA`, ...). In shell, `"$PODRUN_OUT"` is
    the space-safe spelling; `{out}` splices the path bare (INV-14 applies
    to *generated* scripts; inside a job's own command the job author owns
    the quoting).
  * Input `ref`/`dest` are not templated: refs are store addresses (a local
    path for the ssh store, `hf://...` for the HF store).
  * `mode` is "attached" (blocking, machine released on exit) or "detached"
    (nohup + watchdog, CLI returns).
  * `code.local` must be an existing directory unless loaded with
    `check_code_dir=False` (e.g. `podrun status` on a laptop without the
    checkout).
"""

from __future__ import annotations

import dataclasses
import json
import string
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Union

from .types import Input, JobSpec, Layout, MachineReq, Output, Watchdog

TEMPLATE_VARS = ("workdir", "data", "out", "cache", "podrun", "run_id")

_MODES = ("attached", "detached")
_TOP_KEYS = {
    "name", "mode", "code", "inputs", "outputs", "setup", "run", "verify",
    "env", "vars", "checkpoint_every", "watchdog", "machine", "source", "sinks", "sink_manifest",
}
_MACHINE_KEYS = {f.name for f in dataclasses.fields(MachineReq)}
_WATCHDOG_KEYS = {f.name for f in dataclasses.fields(Watchdog)}


class JobSpecError(ValueError):
    pass


# ---------------------------------------------------------------- helpers


def _strip_comments(obj: Any) -> Any:
    """Drop `_`-prefixed keys recursively; everything else passes through."""
    if isinstance(obj, dict):
        return {k: _strip_comments(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_comments(v) for v in obj]
    return obj


def _cmd(value: Any, field: str, required: bool) -> Optional[str]:
    """A shell command field: string, list of lines, or absent."""
    if value is None:
        if required:
            raise JobSpecError(f"missing required key {field!r}")
        return None
    if isinstance(value, list):
        if not all(isinstance(v, str) for v in value):
            raise JobSpecError(f"{field!r} must be a string or a list of strings")
        value = "\n".join(value)
    if not isinstance(value, str):
        raise JobSpecError(f"{field!r} must be a string or a list of strings")
    if required and not value.strip():
        raise JobSpecError(f"{field!r} must not be empty")
    return value


def template_fields(template: str) -> List[str]:
    """Field names referenced by `{name}` in a str.format template.

    `{{`/`}}` produce no field. Malformed templates (a lone `}`) raise
    JobSpecError.
    """
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise JobSpecError(f"malformed template {template!r}: {exc}") from exc
    return [name for _lit, name, _spec, _conv in parsed if name is not None]


def check_template(template: str, allowed: Set[str], where: str) -> None:
    """INV-13: unknown `{var}` is a load-time error naming field and var."""
    for name in template_fields(template):
        if name not in allowed:
            hint = "positional '{}' is not allowed" if name == "" else f"unknown variable {{{name}}}"
            raise JobSpecError(
                f"{where}: {hint}; known variables: "
                + ", ".join(sorted(allowed))
            )


def _require_dict(value: Any, field: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise JobSpecError(f"{field!r} must be an object")
    return value


def _str_map(value: Any, field: str) -> Dict[str, str]:
    d = _require_dict(value if value is not None else {}, field)
    out: Dict[str, str] = {}
    for k, v in d.items():
        if not isinstance(k, str) or not k.isidentifier():
            raise JobSpecError(f"{field}: key {k!r} must be an identifier")
        if isinstance(v, bool) or not isinstance(v, (str, int, float)):
            raise JobSpecError(f"{field}.{k}: value must be a string or number")
        out[k] = str(v)
    return out


# ---------------------------------------------------------------- loading


def load_job(path: Union[str, Path], *, check_code_dir: bool = True,
             require_source: bool = True) -> JobSpec:
    path = Path(path).expanduser()
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        raise JobSpecError(f"job file not found: {path}")
    except json.JSONDecodeError as exc:
        raise JobSpecError(f"{path}: not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise JobSpecError(f"{path}: top level must be an object")
    return parse_job(raw, check_code_dir=check_code_dir, source=str(path), require_source=require_source)


def parse_job(raw: Dict[str, Any], *, check_code_dir: bool = True, source: str = "<job>",
              require_source: bool = True) -> JobSpec:
    d = _strip_comments(raw)

    unknown = sorted(set(d) - _TOP_KEYS)
    if unknown:
        raise JobSpecError(f"{source}: unknown key(s) {', '.join(unknown)}; comments must start with '_'")
    for key in ("name", "mode", "code", "run"):
        if key not in d:
            raise JobSpecError(f"{source}: missing required key {key!r}")

    name = d["name"]
    if not isinstance(name, str) or not name or "/" in name or name in (".", ".."):
        raise JobSpecError(f"{source}: 'name' must be a non-empty string without '/'")

    mode = d["mode"]
    if mode not in _MODES:
        raise JobSpecError(f"{source}: 'mode' must be one of {_MODES}, got {mode!r}")

    code = _require_dict(d["code"], "code")
    if "local" not in code:
        raise JobSpecError(f"{source}: 'code.local' is required")
    code_local = Path(str(code["local"])).expanduser()
    if check_code_dir and not code_local.is_dir():
        raise JobSpecError(f"{source}: 'code.local' is not a directory: {code_local}")
    code_excludes = tuple(str(x) for x in (code.get("excludes") or ()))

    vars_ = _str_map(d.get("vars"), "vars")
    clash = sorted(set(vars_) & set(TEMPLATE_VARS))
    if clash:
        raise JobSpecError(f"{source}: 'vars' may not redefine built-in {', '.join(clash)}")
    allowed = set(TEMPLATE_VARS) | set(vars_)

    setup = _cmd(d.get("setup"), "setup", required=False) or ""
    source_cmd = _cmd(d.get("source"), "source", required="source" in d) or ""
    run = _cmd(d.get("run"), "run", required=True) or ""
    verify = _cmd(d.get("verify"), "verify", required=False)
    if verify is not None and not verify.strip():
        verify = None
    check_template(setup, allowed, "setup")
    check_template(source_cmd, allowed, "source")
    check_template(run, allowed, "run")
    if verify is not None:
        check_template(verify, allowed, "verify")

    env = _str_map(d.get("env"), "env")
    for k, v in env.items():
        check_template(v, allowed, f"env.{k}")

    inputs: List[Input] = []
    for i, item in enumerate(d.get("inputs") or []):
        item = _require_dict(item, f"inputs[{i}]")
        for key in ("ref", "dest"):
            if not isinstance(item.get(key), str) or not item[key]:
                raise JobSpecError(f"{source}: inputs[{i}].{key} is required")
        dest = item["dest"].strip("/")
        if not dest or ".." in Path(dest).parts:
            raise JobSpecError(f"{source}: inputs[{i}].dest must be a relative path under the data root")
        inputs.append(Input(ref=item["ref"], dest=dest,
                            excludes=tuple(str(x) for x in (item.get("excludes") or ()))))

    if require_source and not inputs and not source_cmd:
        raise JobSpecError(f"{source}: declare a source command or at least one staged input")
    if "sinks" in d and "outputs" in d:
        raise JobSpecError(f"{source}: use only one of 'sinks' and 'outputs'")
    sink_key = "outputs" if "outputs" in d else "sinks"
    sinks = d.get(sink_key)
    if not isinstance(sinks, list) or not sinks:
        raise JobSpecError(f"{source}: declare at least one sink in '{sink_key}'")
    outputs: List[Output] = []
    for i, item in enumerate(sinks):
        field = f"{sink_key}[{i}]"
        item = _require_dict(item, field)
        src = item.get("src")
        if not isinstance(src, str) or not src.strip():
            raise JobSpecError(f"{source}: {field}.src is required")
        ref = str(item.get("ref") or "")
        check_template(src, allowed, f"{field}.src")
        check_template(ref, allowed, f"{field}.ref")
        outputs.append(Output(src=src, ref=ref))

    manifest = d.get("sink_manifest")
    if manifest is not None and manifest not in [o.src for o in outputs]:
        raise JobSpecError(f"{source}: sink_manifest must name a declared sink")

    ce = d.get("checkpoint_every")
    if ce is not None and (isinstance(ce, bool) or not isinstance(ce, int) or ce <= 0):
        raise JobSpecError(f"{source}: 'checkpoint_every' must be a positive integer or null")

    wd_raw = _require_dict(d.get("watchdog") or {}, "watchdog")
    bad = sorted(set(wd_raw) - _WATCHDOG_KEYS)
    if bad:
        raise JobSpecError(f"{source}: watchdog: unknown key(s) {', '.join(bad)}")
    for k, v in wd_raw.items():
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise JobSpecError(f"{source}: watchdog.{k} must be a positive integer (minutes)")
    watchdog = Watchdog(**wd_raw)

    machine: Optional[MachineReq] = None
    if d.get("machine") is not None:
        m = dict(_require_dict(d["machine"], "machine"))
        bad = sorted(set(m) - _MACHINE_KEYS)
        if bad:
            raise JobSpecError(f"{source}: machine: unknown key(s) {', '.join(bad)}; "
                               f"known: {', '.join(sorted(_MACHINE_KEYS))}")
        if not isinstance(m.get("gpu"), str) or not m["gpu"]:
            raise JobSpecError(f"{source}: machine.gpu is required when 'machine' is given")
        if "regions" in m:
            m["regions"] = tuple(str(r) for r in m["regions"])
        machine = MachineReq(**m)

    return JobSpec(
        name=name, code_local=code_local, code_excludes=code_excludes,
        inputs=inputs, outputs=outputs, setup=setup, run=run, verify=verify,
        mode=mode, env=env, vars=vars_, checkpoint_every=ce,
        watchdog=watchdog, machine=machine, source=source_cmd, sink_manifest=manifest,
    )


# ---------------------------------------------------------------- rendering


def template_mapping(layout: Layout, run_id: str, vars: Dict[str, str]) -> Dict[str, str]:
    m = {
        "workdir": layout.workdir, "data": layout.data, "out": layout.out,
        "cache": layout.cache, "podrun": layout.podrun, "run_id": run_id,
    }
    m.update(vars)
    return m


def render(template: str, layout: Layout, run_id: str, vars: Dict[str, str]) -> str:
    """Substitute `{var}`s. Unknown names raise JobSpecError (belt and
    braces -- load_job already rejected them, INV-13)."""
    try:
        return template.format_map(template_mapping(layout, run_id, vars))
    except (KeyError, IndexError, AttributeError) as exc:
        raise JobSpecError(f"template {template!r}: unknown variable {exc}") from exc


def render_job(job: JobSpec, layout: Layout, run_id: str) -> JobSpec:
    """A copy of `job` with every template substituted."""
    v = job.vars

    def r(t: str) -> str:
        return render(t, layout, run_id, v)

    outputs = [Output(src=r(o.src), ref=r(o.ref)) for o in job.outputs]
    if job.sink_manifest:
        paths = [Path(o.src) for o in outputs]
        if any(not p.parts or p.is_absolute() or ".." in p.parts for p in paths):
            raise JobSpecError("checksummed sink paths must be relative to the output directory")
        if len(set(paths)) != len(paths):
            raise JobSpecError("each checksummed sink must have a distinct path")
    return dataclasses.replace(
        job,
        setup=r(job.setup),
        source=r(job.source),
        sink_manifest=r(job.sink_manifest) if job.sink_manifest else None,
        run=r(job.run),
        verify=r(job.verify) if job.verify is not None else None,
        outputs=outputs,
        env={k: r(val) for k, val in job.env.items()},
        inputs=list(job.inputs),
        vars=dict(job.vars),
    )


def default_layout(job_name: str, root: str = "/workspace") -> Layout:
    """Where a job lives on the instance. `root` is the persistent volume
    mount when there is one (MachineReq.volume_path), so `data` and
    `cache` survive a re-run on the same volume."""
    root = root.rstrip("/") or "/"
    workdir = f"{root}/{job_name}"
    return Layout(
        workdir=workdir,
        data=f"{root}/data",
        out=f"{root}/out/{job_name}",
        cache=f"{root}/.cache",
        podrun=f"{workdir}/.podrun",
    )


def iter_templates(job: JobSpec) -> Iterable[str]:
    """Every template string in a spec (for tools that want to lint them)."""
    yield job.setup
    yield job.source
    yield job.run
    if job.verify is not None:
        yield job.verify
    for o in job.outputs:
        yield o.src
        yield o.ref
    for v in job.env.values():
        yield v
