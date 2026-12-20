"""Job specs, generated scripts, and code staging -- no network, no money.

Covers INV-13 (declarative specs, unknown {var} fails at load), INV-14
(every generated script passes `bash -n` and paths with spaces never reach
the shell bare), INV-15 (secrets never enter the code tarball) and INV-16
(code upload never carries data/, runs/, .git, checkpoints).

The upload tests drive the real tar|ssh pipeline through tests/fakebin/ssh,
exactly as test_transport.py does.

Run:  python3 tests/test_scripts.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["PATH"] = f"{HERE / 'fakebin'}{os.pathsep}{os.environ['PATH']}"

from podrun.core import jobspec, scripts, staging          # noqa: E402
from podrun.core.jobspec import JobSpecError               # noqa: E402
from podrun.core.transport import Remote                   # noqa: E402
from podrun.core.types import Layout, Watchdog             # noqa: E402

REMOTE = Remote("localhost", 22, "root")
RUN_ID = "run-20260904-abcd"

PLAIN = jobspec.default_layout("demo")
SPACEY = Layout(
    workdir="/work space/code dir",
    data="/work space/data dir",
    out="/work space/out dir",
    cache="/work space/cache dir",
    podrun="/work space/code dir/.pod run",
)

VALID = {
    "name": "demo",
    "mode": "attached",
    "code": {"local": "PLACEHOLDER", "excludes": ["docs"]},
    "inputs": [{"ref": "~/data/raw", "dest": "raw", "excludes": ["*.tmp"]}],
    "outputs": [{"src": "emb_{encoder}.parquet", "ref": "runs/{run_id}/"}],
    "setup": "pip install -e .",
    "run": "python go.py --data {data} --out {out}/emb.parquet --encoder {encoder}",
    "verify": "test -s {out}/emb_{encoder}.parquet",
    "env": {"OMP_NUM_THREADS": "4", "PODRUN_REQUIRE_CUDA": "0"},
    "vars": {"encoder": "dinov2_vitb14"},
    "checkpoint_every": None,
    "watchdog": {"max_lifetime_min": 60, "idle_timeout_min": 10},
    "machine": {"gpu": "NVIDIA RTX A4000", "volume_gb": 30},
}


@contextlib.contextmanager
def _job_file(overrides: dict = None, **kw):
    """Write VALID (with tweaks) to a temp dir whose path is also code.local."""
    with tempfile.TemporaryDirectory() as td:
        d = json.loads(json.dumps(VALID))
        for k, v in (overrides or {}).items():
            d[k] = v
        d.update(kw)
        if d["code"].get("local") == "PLACEHOLDER":
            d["code"]["local"] = td
        p = Path(td) / "job.json"
        p.write_text(json.dumps(d))
        yield p


def _load(overrides: dict = None, **kw):
    with _job_file(overrides, **kw) as p:
        return jobspec.load_job(p)


def _expect_error(overrides: dict, *needles: str):
    try:
        _load(overrides)
    except JobSpecError as exc:
        for n in needles:
            assert n in str(exc), f"error should mention {n!r}: {exc}"
        return
    raise AssertionError(f"expected JobSpecError for {overrides}")


def _bash_n(script: str) -> None:
    done = subprocess.run(["bash", "-n"], input=script.encode(), capture_output=True)
    assert done.returncode == 0, f"bash -n failed: {done.stderr.decode()}\n---\n{script}"


def _rendered(layout=PLAIN, **kw):
    job = _load(**kw)
    return jobspec.render_job(job, layout, RUN_ID)


# ---------------------------------------------------------------- INV-13 job specs


def test_load_valid_spec():
    job = _load()
    assert job.name == "demo" and job.mode == "attached"
    assert job.code_excludes == ("docs",)
    assert job.inputs[0].dest == "raw" and job.inputs[0].excludes == ("*.tmp",)
    assert job.outputs[0].src == "emb_{encoder}.parquet"
    assert job.vars == {"encoder": "dinov2_vitb14"}
    assert job.watchdog == Watchdog(max_lifetime_min=60, idle_timeout_min=10)
    assert job.machine is not None and job.machine.gpu == "NVIDIA RTX A4000" and job.machine.volume_gb == 30
    assert job.checkpoint_every is None


def test_unknown_var_in_run_is_a_load_error():
    _expect_error({"run": "python go.py --lr {learning_rate}"}, "run", "{learning_rate}")


def test_source_and_sink_contract():
    _expect_error({"inputs": []}, "source")
    _expect_error({"source": ["  "]}, "source", "empty")
    _expect_error({"outputs": []}, "sink")
    _expect_error({"sinks": [{"src": "other"}]}, "sinks", "outputs")
    _expect_error({"source": "echo {typo}"}, "source", "typo")
    _expect_error({"sink_manifest": "undeclared"}, "sink_manifest")
    with _job_file(inputs=[]) as p:
        assert jobspec.load_job(p, require_source=False).outputs  # fetching a legacy run


def test_coco_job_uses_decimate_and_a_run_specific_sink_manifest():
    job = jobspec.load_job(HERE.parent / "jobs/index_coco_val2017.json", check_code_dir=False)
    rendered = jobspec.render_job(job, SPACEY, RUN_ID)
    assert "prepare_coco.py" in rendered.source and "sha256sum --check" in rendered.source
    assert "p3-match/owl_embed.py run --device cuda --dataset coco_val" in rendered.run
    assert rendered.sink_manifest == RUN_ID + "/SHA256SUMS"
    assert all(o.src.startswith(RUN_ID + "/") for o in rendered.outputs)
    _bash_n(scripts.build_source_script(rendered, SPACEY, RUN_ID))
    _bash_n(scripts.build_run_script(rendered, SPACEY, RUN_ID, detached=False))
    _bash_n(scripts.build_verify_script(rendered, SPACEY, RUN_ID))


def test_unknown_var_in_outputs_is_a_load_error():
    _expect_error({"outputs": [{"src": "x_{nope}.parquet"}]}, "outputs[0].src", "{nope}")


def test_unknown_var_in_env_is_a_load_error():
    _expect_error({"env": {"FOO": "{bar}"}}, "env.FOO", "{bar}")


def test_positional_and_attribute_fields_are_rejected():
    _expect_error({"run": "echo {}"}, "run")
    _expect_error({"run": "echo {data.parent}"}, "run")


def test_bad_mode_and_missing_keys():
    _expect_error({"mode": "background"}, "mode")
    with _job_file() as p:
        d = json.loads(p.read_text())
        del d["run"]
        p.write_text(json.dumps(d))
        try:
            jobspec.load_job(p)
        except JobSpecError as exc:
            assert "run" in str(exc)
        else:
            raise AssertionError("missing 'run' must fail")


def test_code_local_must_exist_unless_told_otherwise():
    with _job_file() as p:
        d = json.loads(p.read_text())
        d["code"]["local"] = "/definitely/not/here"
        p.write_text(json.dumps(d))
        try:
            jobspec.load_job(p)
        except JobSpecError as exc:
            assert "code.local" in str(exc)
        else:
            raise AssertionError("nonexistent code.local must fail")
        job = jobspec.load_job(p, check_code_dir=False)
        assert str(job.code_local) == "/definitely/not/here"


def test_underscore_keys_are_comments():
    job = _load({
        "_comment": ["ignored"],
        "_anything": {"nested": "{totally_unknown}"},
        "code": {"local": "PLACEHOLDER", "_note": "ignored", "excludes": []},
        "outputs": [{"_why": "ignored {nope}", "src": "a.parquet"}],
        "vars": {"_comment": "ignored", "encoder": "x"},
    })
    assert job.outputs[0].src == "a.parquet"
    assert job.vars == {"encoder": "x"}


def test_unknown_top_level_key_is_an_error():
    _expect_error({"runn": "typo"}, "runn")


def test_literal_braces_survive_render():
    job = _load({"run": "python -c 'print({{1: 2}})' --out {out}"})
    r = jobspec.render_job(job, PLAIN, RUN_ID)
    assert r.run == f"python -c 'print({{1: 2}})' --out {PLAIN.out}", r.run


def test_render_substitutes_everything():
    r = _rendered()
    assert r.run == f"python go.py --data {PLAIN.data} --out {PLAIN.out}/emb.parquet --encoder dinov2_vitb14"
    assert r.outputs[0].src == "emb_dinov2_vitb14.parquet"
    assert r.outputs[0].ref == f"runs/{RUN_ID}/"
    assert r.verify == f"test -s {PLAIN.out}/emb_dinov2_vitb14.parquet"
    assert r.env["OMP_NUM_THREADS"] == "4"


def test_list_commands_join_lines():
    job = _load({"setup": ["echo one", "echo two"]})
    assert job.setup == "echo one\necho two"


def test_vars_cannot_shadow_builtins():
    _expect_error({"vars": {"out": "x"}}, "vars", "out")


def test_default_layout_shape():
    lay = jobspec.default_layout("embed_cifar", root="/workspace")
    assert lay.workdir == "/workspace/embed_cifar"
    assert lay.data == "/workspace/data"
    assert lay.out == "/workspace/out/embed_cifar"
    assert lay.cache == "/workspace/.cache"
    assert lay.podrun == "/workspace/embed_cifar/.podrun"


# ---------------------------------------------------------------- INV-14 scripts


# A job written the space-safe way (as jobs/*.json are): paths via $PODRUN_*.
# A job that writes `{out}` bare owns that quoting itself; INV-14 is about
# what the *builders* add around it.
SAFE_JOB = {
    "run": 'python go.py --data "$PODRUN_DATA" --out "$PODRUN_OUT/emb.parquet" --encoder {encoder}',
    "verify": 'test -s "$PODRUN_OUT/emb_{encoder}.parquet"',
}


def _all_scripts(layout):
    r = _rendered(layout, overrides=SAFE_JOB)
    out = {
        "setup": scripts.build_setup_script(r, layout, RUN_ID, store_setup_cmd='hf --version'),
        "setup_nostore": scripts.build_setup_script(r, layout, RUN_ID, None),
        "run_attached": scripts.build_run_script(r, layout, RUN_ID, detached=False),
        "run_detached": scripts.build_run_script(r, layout, RUN_ID, detached=True),
        "verify": scripts.build_verify_script(r, layout, RUN_ID),
        "save": scripts.build_save_script(layout, RUN_ID, 'hf buckets sync "$PODRUN_OUT" hf://buckets/o/b/p'),
        "watchdog": scripts.build_watchdog_script(
            layout, RUN_ID, provider_name="runpod", machine_id="pod_1", watchdog=Watchdog()),
        "probe": scripts.build_status_probe_script(layout),
        "prelude": scripts.env_prelude(layout, RUN_ID, {"A": "b c", "PODRUN_REQUIRE_CUDA": "0"}),
    }
    assert out["verify"] is not None and out["save"] is not None
    return out


def test_every_builder_passes_bash_n():
    for name, s in _all_scripts(PLAIN).items():
        _bash_n(s)


def test_scripts_with_spaces_pass_bash_n_and_never_splice_paths():
    all_paths = [SPACEY.workdir, SPACEY.data, SPACEY.out, SPACEY.cache, SPACEY.podrun]
    for name, s in _all_scripts(SPACEY).items():
        _bash_n(s)
        for line in s.splitlines():
            for p in all_paths:
                if p in line:
                    # Only place a raw path may appear: a shlex-quoted export.
                    assert re.match(r"^export [A-Z_]+='", line), \
                        f"{name}: path spliced bare into: {line!r}"
                    assert f"'{p}" in line or f"'{p}'" in line, f"{name}: unquoted path in {line!r}"


def test_detached_inner_job_sh_is_valid_bash():
    s = scripts.build_run_script(_rendered(SPACEY), SPACEY, RUN_ID, detached=True)
    m = re.search(r"<<'(__PODRUN_JOB_SH__)'\n(.*?)\n\1\n", s, re.S)
    assert m, "detached script must write job.sh via a quoted heredoc"
    inner = m.group(2)
    _bash_n(inner)
    assert "run.exit" in inner and 'cd "$PODRUN_WORKDIR"' in inner


def test_detached_vs_attached_shape():
    r = _rendered()
    det = scripts.build_run_script(r, PLAIN, RUN_ID, detached=True)
    att = scripts.build_run_script(r, PLAIN, RUN_ID, detached=False)
    assert "nohup" in det and "run.pid" in det and "kill -0" in det and "sleep 2" in det
    assert "nohup" not in att and "run.pid" not in att
    assert r.run in att
    assert r.run in det  # inside the heredoc


def test_setup_script_orders_store_before_job_setup():
    r = _rendered()
    s = scripts.build_setup_script(r, PLAIN, RUN_ID, store_setup_cmd="STORE_SETUP_MARKER")
    assert s.index("STORE_SETUP_MARKER") < s.index("pip install -e ."), s
    assert s.index("PODRUN_MIN_PYTHON") < s.index("STORE_SETUP_MARKER")
    assert "export PODRUN_MIN_PYTHON=3.9\n" in s
    s2 = scripts.build_setup_script(r, PLAIN, RUN_ID, None)
    assert "store setup" not in s2


def test_setup_min_python_comes_from_vars():
    r = _rendered(overrides={"vars": {"encoder": "e", "min_python": "3.11"}})
    s = scripts.build_setup_script(r, PLAIN, RUN_ID, None)
    assert "export PODRUN_MIN_PYTHON=3.11\n" in s
    assert "PODRUN_REQUIRE_CUDA" in s  # opt-out hook present


def test_prelude_exports_and_env():
    s = scripts.env_prelude(SPACEY, RUN_ID, {"FOO": "bar baz"})
    assert s.startswith("set -euo pipefail\n")
    assert "/etc/podrun.env" in s
    assert f"export PODRUN_RUN_ID={RUN_ID}" in s
    assert "export PODRUN_WORKDIR='/work space/code dir'" in s
    assert "export FOO='bar baz'" in s
    assert 'PYTHONPATH="$PODRUN_PODRUN/pkg' in s
    assert 'TORCH_HOME="$PODRUN_CACHE/torch"' in s
    try:
        scripts.env_prelude(PLAIN, RUN_ID, {"bad-name": "x"})
    except ValueError:
        pass
    else:
        raise AssertionError("non-identifier env keys must be rejected")


def test_verify_and_save_return_none_when_nothing_to_do():
    r = _rendered(overrides={"verify": ""})
    assert scripts.build_verify_script(r, PLAIN, RUN_ID) is None
    assert scripts.build_save_script(PLAIN, RUN_ID, None) is None


def test_watchdog_script_exports_and_launches():
    s = scripts.build_watchdog_script(PLAIN, RUN_ID, provider_name="lambda", machine_id="i-123",
                                      watchdog=Watchdog(max_lifetime_min=90, idle_timeout_min=15))
    assert "export PODRUN_PROVIDER=lambda" in s
    assert "export PODRUN_MACHINE_ID=i-123" in s
    assert "export PODRUN_MAX_LIFETIME_MIN=90" in s
    assert "export PODRUN_IDLE_TIMEOUT_MIN=15" in s
    assert "python3 -m podrun.client.watchdog" in s and "watchdog.pid" in s and "nohup" in s
    assert "PODRUN_PROVIDER_TOKEN" in s


def test_status_probe_runs_locally_and_parses():
    """The probe is plain bash; run it for real against a temp .podrun dir."""
    with tempfile.TemporaryDirectory() as td:
        lay = Layout(workdir=td, data=td, out=td, cache=td, podrun=f"{td}/.pod run")
        s = scripts.build_status_probe_script(lay)
        _bash_n(s)
        out = subprocess.run(["bash", "-s"], input=s.encode(), capture_output=True)
        assert out.returncode == 0, out.stderr.decode()
        parsed = scripts.parse_status_probe(out.stdout.decode())
        assert parsed["status"] == {} and parsed["run_alive"] is False and parsed["heartbeat_age_s"] is None

        pd = Path(lay.podrun)
        pd.mkdir()
        (pd / "status.json").write_text('{"phase": "training", "step": 12}')
        (pd / "heartbeat").write_text("")
        (pd / "run.pid").write_text(str(os.getpid()))  # alive: us
        (pd / "run.exit").write_text("0")
        out = subprocess.run(["bash", "-s"], input=s.encode(), capture_output=True)
        parsed = scripts.parse_status_probe(out.stdout.decode())
        assert parsed["status"] == {"phase": "training", "step": 12}, parsed
        assert parsed["run_alive"] is True and parsed["run_pid"] == os.getpid()
        assert parsed["run_exit"] == 0
        assert isinstance(parsed["heartbeat_age_s"], int) and parsed["heartbeat_age_s"] < 60


# ---------------------------------------------------------------- INV-15 / INV-16 staging


def _fake_repo(td: Path) -> Path:
    repo = td / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "keep.py").write_text("print('ok')\n")
    (repo / "pkg" / "__init__.py").write_text("")
    # INV-15
    (repo / ".env").write_text("HF_TOKEN=hf_leak\n")
    (repo / "prod.env").write_text("X=1\n")
    (repo / "hf_token.txt").write_text("hf_leak\n")
    (repo / "secrets").mkdir()
    (repo / "secrets" / "x").write_text("leak\n")
    (repo / "id_ed25519").write_text("PRIVATE KEY\n")
    (repo / "id_rsa.pub").write_text("ssh-rsa\n")
    (repo / "server.pem").write_text("cert\n")
    (repo / ".podrun").mkdir()
    (repo / ".podrun" / "state.json").write_text("{}")
    # INV-16
    (repo / "data" / "raw").mkdir(parents=True)
    (repo / "data" / "raw" / "big.bin").write_bytes(b"X" * 4096)
    (repo / "runs" / "r1").mkdir(parents=True)
    (repo / "runs" / "r1" / "out.parquet").write_bytes(b"P" * 64)
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / "checkpoints").mkdir()
    (repo / "checkpoints" / "step_100.pt").write_bytes(b"C" * 64)
    (repo / "ckpt").mkdir()
    (repo / "ckpt" / "latest.pt").write_bytes(b"C" * 64)
    (repo / "docs").mkdir()
    (repo / "docs" / "index.md").write_text("# docs\n")
    return repo


def _upload_code(td: Path, extra=()):
    repo = _fake_repo(td)
    dest = td / "remote" / "work dir"
    lay = Layout(workdir=str(dest), data=str(td / "d"), out=str(td / "o"),
                 cache=str(td / "c"), podrun=str(dest / ".podrun"))
    with contextlib.redirect_stdout(io.StringIO()):
        staging.upload_code(REMOTE, repo, lay, extra_excludes=extra)
    return sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())


def test_secrets_never_enter_the_code_tarball():
    with tempfile.TemporaryDirectory() as td:
        got = _upload_code(Path(td))
        for leaked in (".env", "prod.env", "hf_token.txt", "secrets/x", "id_ed25519",
                       "id_rsa.pub", "server.pem", ".podrun/state.json"):
            assert leaked not in got, f"INV-15 violated: {leaked} was uploaded; got {got}"
        assert "keep.py" in got and "pkg/__init__.py" in got, got


def test_code_upload_never_carries_data_runs_git_checkpoints():
    with tempfile.TemporaryDirectory() as td:
        got = _upload_code(Path(td))
        assert not any(p.startswith(("data/", "runs/", ".git/", "checkpoints/", "ckpt/")) for p in got), got
        assert "docs/index.md" in got  # not excluded by default...


def test_job_code_excludes_are_added_not_substituted():
    with tempfile.TemporaryDirectory() as td:
        got = _upload_code(Path(td), extra=("docs",))
        assert "docs/index.md" not in got, got
        assert ".env" not in got and "keep.py" in got  # ...and the defaults still apply


def test_code_excludes_contain_the_documented_secret_patterns():
    for pat in ("*.env", "*.token", "*token.txt", "hf_token*", "*secret*", "*.pem", "*.key",
                "id_rsa*", "id_ed25519*", ".podrun",
                ".git", "data", "runs", "checkpoints", "ckpt"):
        assert pat in staging.CODE_EXCLUDES, pat


def test_tokenizer_module_is_not_mistaken_for_a_secret():
    """INV-15 must not exclude ordinary ML code: `tokenizer.py`, `tokenizers/`."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        repo = td / "repo"
        (repo / "tokenizers").mkdir(parents=True)
        (repo / "tokenizer.py").write_text("x = 1\n")
        (repo / "tokenizers" / "bpe.py").write_text("y = 2\n")
        (repo / "hf_token.txt").write_text("leak\n")
        (repo / "api.token").write_text("leak\n")
        dest = td / "remote"
        lay = Layout(workdir=str(dest), data=str(td / "d"), out=str(td / "o"),
                     cache=str(td / "c"), podrun=str(dest / ".podrun"))
        with contextlib.redirect_stdout(io.StringIO()):
            staging.upload_code(REMOTE, repo, lay)
        got = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
        assert "tokenizer.py" in got, got
        assert "tokenizers/bpe.py" in got, got
        assert "hf_token.txt" not in got and "api.token" not in got, got


def test_upload_podrun_ships_client_and_core_not_tests():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pod = td / "job" / ".podrun"
        lay = Layout(workdir=str(td / "job"), data=str(td / "d"), out=str(td / "o"),
                     cache=str(td / "c"), podrun=str(pod))
        with contextlib.redirect_stdout(io.StringIO()):
            staging.upload_podrun(REMOTE, lay)
        root = pod / "pkg" / "podrun"
        got = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        assert "client/__init__.py" in got, got
        assert "core/types.py" in got, got
        assert "core/scripts.py" in got, got
        assert not any(p.startswith("tests") or "__pycache__" in p or p.endswith(".pyc") for p in got), got


# ---------------------------------------------------------------- example jobs


def test_embed_cifar_job_loads_and_installs_embed_pod():
    job = jobspec.load_job(HERE.parent / "jobs" / "embed_cifar.json", check_code_dir=False)
    assert job.name == "embed_cifar" and job.mode == "attached"
    assert ".[embed-pod]" in job.setup
    assert ".[embed]" not in job.setup, "installing [embed] on a pod can replace the CUDA torch"
    assert job.inputs[1].excludes == ("embeddings*.parquet",)
    assert job.vars["min_python"] == "3.11"
    r = jobspec.render_job(job, jobspec.default_layout(job.name), RUN_ID)
    assert r.outputs[0].src == "cifar10n/embeddings_dinov2_vitb14.parquet"
    for s in (scripts.build_setup_script(r, PLAIN, RUN_ID, None),
              scripts.build_run_script(r, PLAIN, RUN_ID, detached=False),
              scripts.build_verify_script(r, PLAIN, RUN_ID)):
        _bash_n(s)


def test_finetune_detector_job_loads_detached():
    job = jobspec.load_job(HERE.parent / "jobs" / "finetune_detector.json", check_code_dir=False)
    assert job.mode == "detached" and job.checkpoint_every == 500
    assert job.inputs[0].ref.startswith("hf://datasets/") and "@" in job.inputs[0].ref
    r = jobspec.render_job(job, jobspec.default_layout(job.name), RUN_ID)
    _bash_n(scripts.build_run_script(r, PLAIN, RUN_ID, detached=True))
    _bash_n(scripts.build_watchdog_script(PLAIN, RUN_ID, provider_name="x", machine_id="y",
                                          watchdog=job.watchdog))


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
