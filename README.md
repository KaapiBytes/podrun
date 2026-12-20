# podrun

One command to rent a GPU, push a job to it, pull the results back, and stop
paying.

```bash
export RUNPOD_API_KEY='...'
python3 run.py run embed_cifar
```

What runs is a JSON file in `jobs/`. Where it runs is a `provider` (RunPod or
Lambda). Where the data lives is a `store` (your laptop over ssh, or Hugging
Face). Those three are the only moving parts; everything money-related is the
same regardless of which you pick.

Separate from the `decimate` repo on purpose — nothing here is imported by
Decimate, and Decimate is not imported by this. A job points at a checkout by
path (`code.local`).

## Storage for occasional GPU runs

The default for large image and video jobs is a disposable GPU Pod with a
machine-attached volume. Size `machine.volume_gb` for the peak working set.
Have the Pod download the dataset from its original source, index or train
on the attached disk, and export the manifest, results, and checkpoints.
Verify the exported copies before terminating the Pod. Termination deletes
the attached volume. The [storage decision](CLOUD_GPU_STORAGE_DECISION.md)
records when to reconsider persistent storage.

Declare a remote `source` command or staged `inputs`, and at least one
file in `sinks` (the older spelling is `outputs`). Move dataset downloads
from legacy `setup` commands into `source`. The runner executes setup,
source, workload, and remote verification in order. For destination
verification, declare a standard SHA256SUMS file as a sink and set
`sink_manifest` to its path. Entries are relative to the manifest and
must cover every other sink. With the SSH store, podrun checks the downloaded
files before release and retries a failed transfer once.

### Index COCO val2017 with Decimate

`jobs/index_coco_val2017.json` runs the OWLv2 indexer from the working
checkout at `~/code/decimate/poc`. It downloads the COCO images,
annotations, and pinned model onto the Pod, runs `prepare_coco.py`, then
indexes all 5,000 images with `owl_embed.py run --device cuda --dataset coco_val`.
The job requests one RTX 3090 and a 50 GB attached volume.

```bash
python3 run.py run index_coco_val2017 --provider runpod --store ssh --dry-run
python3 run.py run index_coco_val2017 --provider runpod --store ssh
```

The second command prompts before renting. Keep the CLI connected through
the return transfer. The five arrays require 18.94 GB on the laptop.
The SSH store writes them under `<local_out>/<run_id>/cache/p3-match/owlv2-coco_val/`
alongside `<run_id>/bench/coco_val/`, the index log, and checksums. The
COCO JPEGs and thumbnails can be regenerated from the source archives.
The attached session releases the machine on exit. The independent heartbeat
watchdog currently runs only in detached mode.

## Why this exists

A rented GPU bills for as long as it exists, and the ways to forget one are
many: the script crashed, you closed the laptop, the provider refused the
region and you retried by hand, the API said 500 on terminate. The first
version of this tool did one hard-coded job on one provider and got the
billing story right — terminate in a `finally`, state file written before
create, orphan sweep for the SIGKILL case.

This version keeps that story and generalises the rest: any job, two
providers, two stores, and — the one place the old guarantee had to be
*inverted* — training runs that must outlive the laptop. The design and the
numbered invariants are in [`docs/`](docs/); the invariants are cited from
the code and the tests (`INV-6`, `INV-7`, ...).

## Requirements

- **Python 3.9+** — stock `/usr/bin/python3` on macOS is fine. No pip install,
  no virtualenv, no third-party packages on the laptop. Just `ssh` and `tar`.
- **An API key** for the provider you use: `RUNPOD_API_KEY` or
  `LAMBDA_API_KEY` in your environment.
- **An SSH public key registered on that account.** Not optional, not
  something the tool can do for you; see below.
- **For the `hf` store:** `HF_TOKEN` in your environment — a fine-grained
  token scoped to the dataset repo and bucket the job touches. The laptop
  only ever uses it for plain HTTPS downloads; the `hf` CLI is installed on
  the *instance*, never here.

## Setup

```bash
cp config.example.json config.json
$EDITOR config.json          # provider, store, default machine, per-provider blocks
export RUNPOD_API_KEY='...'  # or LAMBDA_API_KEY
```

Check the account is ready and see what a run would do. Neither creates
anything:

```bash
python3 run.py keys                     # is a usable SSH key registered?
python3 run.py gpus                     # GPU ids, $/hr, regions
python3 run.py run embed_cifar --dry-run
```

`--dry-run` is fully offline: it validates the config and the job, checks
that every local input exists (ssh store) or every ref parses (hf store),
and prints the plan. It does not need an API key.

Then:

```bash
python3 run.py run embed_cifar
```

## Your first run

The live path is new. Do it in this order, cheapest first -- the first three
steps cost nothing.

```bash
python3 run.py run smoke --dry-run   # offline: validates config + job
python3 run.py keys                  # is a usable SSH key on the account?
python3 run.py gpus                  # pick a cheap id for config.json
python3 run.py run smoke             # ~$0.02, under two minutes
```

`jobs/smoke.json` stages no data and runs for about a minute. It exercises
every step a real job does -- acquire, wait, ssh, upload, setup, run, verify,
collect, release -- plus `from podrun.client import Run` on the instance. If
it comes back with a `smoke.json` naming your GPU, the plumbing works and
`embed_cifar` is just a bigger version of the same path.

If anything goes wrong, nothing should be left billing. Confirm:

```bash
python3 run.py orphans
```

## What a run does

```
preflight ──▶ record intent ──▶ acquire ──▶ wait READY ──▶ wait sshd
     │
     ├─ upload podrun   this package, so the instance can `import podrun.client`
     ├─ upload code     ssh+tar; never data/, runs/, .git, or anything secret-shaped
     ├─ stage inputs    ssh store: laptop → instance   hf store: instance ← HF repo
     ├─ setup           python/CUDA check, store tooling, the job's `setup`
     ├─ run             the job's `run`
     │
     │   attached                          detached
     ├─ verify                             ├─ start watchdog, confirm it is alive
     ├─ save / collect outputs             └─ CLI returns; machine keeps running
     └─ release ◀── always                       ...
                                            status / attach / fetch / resume
```

For the Decimate embedding job that is roughly 30–45 minutes wall-clock and
well under a dollar, most of it upload and setup rather than GPU time.

## Jobs

A job is JSON, no Python (INV-13). `jobs/embed_cifar.json` is the real one;
`jobs/finetune_detector.json` is the illustrative detached shape.

```json
{
  "name": "embed_cifar",
  "mode": "attached",
  "code":    {"local": "~/code/decimate", "excludes": ["docs"]},
  "inputs":  [{"ref": "~/code/decimate/data/cifar10n", "dest": "cifar10n",
               "excludes": ["embeddings*.parquet"]}],
  "outputs": [{"src": "cifar10n/embeddings_{encoder}.parquet", "ref": "runs/{run_id}/"}],
  "setup":   ["pip install -e \".[embed-pod]\""],
  "run":     "python scripts/embed_cifar100.py --out \"$PODRUN_OUT/cifar10n/embeddings.parquet\" --encoder {encoder}",
  "verify":  "test -s \"$PODRUN_OUT/cifar10n/embeddings_{encoder}.parquet\"",
  "vars":    {"encoder": "dinov2_vitb14", "min_python": "3.11"},
  "watchdog": {"max_lifetime_min": 180, "idle_timeout_min": 30},
  "machine": {"gpu": "NVIDIA RTX A4000", "volume_gb": 30}
}
```

- Keys starting with `_` are comments. `setup`/`source`/`run`/`verify` may be a string
  or a list of lines.
- **Template variables** — `{workdir}` `{data}` `{out}` `{cache}` `{podrun}`
  `{run_id}` plus the keys of `vars` — are substituted in the commands,
  `outputs[]` and `env` values. An unknown `{name}` is an error at load
  time, not a `KeyError` twenty minutes into a billed run. The same values
  are exported as `$PODRUN_WORKDIR`, `$PODRUN_DATA`, `$PODRUN_OUT`, ...;
  `"$PODRUN_OUT"` is the space-safe spelling, `{out}` the readable one.
- `inputs[].ref` is a store address: a local path for the ssh store,
  `hf://datasets/<owner>/<name>@<revision>[/<path>]` for the hf store.
  `dest` is relative to `{data}` on the instance.
- `machine` overlays the config's default `MachineReq` per field: a job that
  says only `gpu` keeps the config's image and volume.
- **`mode`**: `attached` blocks, streams output, and releases the machine on
  the way out — success, exception, or Ctrl-C (INV-6). `detached` launches
  the job under `nohup`, installs a watchdog, and returns; the machine
  outlives the CLI (INV-7). `--detach` forces the latter for any job.
- `vars.min_python` (default `3.9`) is asserted on the instance before
  `setup`. Decimate needs `3.11`.

## Stores

| | `ssh` | `hf` |
|---|---|---|
| Inputs | uploaded from this laptop over ssh+tar, skipped when the instance already has the same fingerprint | pulled **by the instance** with `hf download` at a pinned revision; the SHA is the cache key |
| Outputs | pulled over ssh **before** release (INV-17) | pushed by the instance with `hf buckets sync`, then release, **then** the laptop downloads over HTTPS — billing stops before the download starts |
| Checkpoints / `status.json` | stay on the box | in the bucket under `<prefix>/<run_id>/` |
| Survives the machine | no | yes — this is what makes `resume` and spot pricing usable |
| Needs | nothing | `HF_TOKEN`; `stores.hf.bucket` in the config |

The ssh store is the old behaviour, unchanged. Use it for short attached
jobs where the laptop is the source of truth. Use hf for anything detached.

## Providers

| | `runpod` | `lambda` |
|---|---|---|
| Placement | names a GPU type, RunPod places it; `regions` are optional data-center ids | region is mandatory; `candidates()` returns one offer per region that has capacity **right now** and the session walks them cheapest-first (INV-9) |
| SSH key | any key registered on the account (`startSsh`) | `providers.lambda.ssh_key_name`, the exact name registered on the account |
| Tags | delivered as env vars (`PODRUN_OWNER`, `PODRUN_RUN`) — RunPod pods have no tag field | real tags on the launch body |
| Instance env / secrets | pod `env` | cloud-init `user_data` writing `/etc/podrun.env` (root, 0600) |
| Image | `machine.image` (required) | account default, or `providers.lambda.image` |
| Watchdog credential | the API key itself | the API key itself |

`python3 run.py gpus --provider lambda` lists ids like `gpu_1x_a100`;
`--provider runpod` lists ids like `NVIDIA RTX A4000`. Use them verbatim as
`machine.gpu`.

Nothing under `podrun/core/`, `podrun/stores/`, `podrun/client/` or in a
job branches on a provider name (INV-11). If you find yourself wanting
`if provider == "lambda"` there, the seam is in the wrong place.

## Instance-side client

The package is shipped to the instance on every run and put on
`PYTHONPATH`, so user code can do:

```python
from podrun.client import Run

run = Run()                       # reads PODRUN_* env and /etc/podrun.env
run.status(phase="training")
for step, batch in enumerate(loader):
    ...
    if step % 500 == 0:
        run.heartbeat()           # the watchdog reads this file's mtime
        run.checkpoint(ckpt_dir, step=step, keep_last=3)
run.done(metrics={...})

# on a fresh machine after `resume`:
ckpt = run.latest_checkpoint()    # pulled from the bucket if not local
```

Everything that touches the store is best-effort and never raises into your
loop (INV-19); checkpoints update the `latest` pointer last, so a reader
never sees a partial one (INV-18). The watchdog is a separate process that
reads only the heartbeat's mtime and the wall clock, and terminates the
machine through the provider API on max-lifetime or idle-timeout whether or
not your job ever imported this (INV-20). A job that never calls
`heartbeat()` is killed after `idle_timeout_min` — that is the point.

## Money safety

- **Preflight gates spend** (INV-1). No usable SSH key, a missing local
  input, a missing `HF_TOKEN` — each is refused before anything is created.
  You will see `REFUSING TO CREATE A MACHINE` and exit 2.
- **Intent is recorded before acquire** (INV-2). The state file
  (`~/.cache/podrun/state.json`) gets a row before the provider is asked for
  anything, and the machine id the moment it comes back. A SIGKILL in
  between still leaves a findable record.
- **Attached sessions always release** (INV-6). On success, on exception, on
  Ctrl-C. Release is retried with backoff and, if it ultimately fails,
  prints the id and the exact kill command loudly (INV-5). `--keep-alive` is
  the only opt-out and it shouts.
- **Detached sessions never release on exit — and always install the
  watchdog** (INV-7). If the watchdog cannot be confirmed running, the session
  falls back to attached semantics and releases. No watchdog, no detach.
- **Every machine is tagged and name-prefixed** (INV-3), so it is findable
  even if the state file is lost:

  ```bash
  python3 run.py orphans              # machines this tool left alive
  python3 run.py orphans --terminate  # kill them
  python3 run.py kill <machine-id>    # kill one
  ```

  Matching is by tag, name prefix, or state file only (INV-4). A machine
  you made by hand is never touched.
- **Terminal-bad phases raise immediately** (INV-8): a pod in `ERROR` or a
  Lambda instance `preempted` fails the wait now and is released, rather
  than polling until the timeout.

The watchdog is the guarantee for detached runs, and `orphans` is the
backstop for the watchdog. A watchdog that dies silently is a machine that
bills until you notice — check `status` occasionally, and keep the
max-lifetime honest.

## Commands

| Command | What it does |
|---|---|
| `run <job> [--dry-run] [--yes] [--detach] [--keep-alive] [--force-stage] [--skip-verify] [--provider P] [--store S]` | the pipeline above. `<job>` is `jobs/<name>.json` or a path |
| `status <run_id>` | machine phase and price; over ssh: `status.json`, step, heartbeat age, `run.pid` alive, exit code, watchdog alive. If the machine is gone and the store is hf, reads `status.json` from the bucket |
| `attach <run_id>` | `tail -f` the detached run's log. Ctrl-C detaches and leaves the machine alone |
| `resume <run_id>` | relaunch a detached run on a fresh machine with the **same** run id, so the bucket prefix matches and `latest_checkpoint()` finds it. Refuses while the old machine is alive |
| `fetch <run_id>` | outputs to the laptop. hf: no machine needed. ssh: the machine must still be alive |
| `gpus [--provider P]` | catalog, sorted by price |
| `keys [--provider P]` | preflight blockers, or `ok` plus the registered keys |
| `orphans [--terminate]` | find (and kill) machines this tool left behind |
| `kill <machine_id>` | terminate one machine; a detached run's record survives so `resume` still works |

Exit codes: 0 ok, 1 error (nothing left billing unless it says so), 2 refused
before spending, 130 interrupted.

## Things that will bite you, and how this handles them

**`ssh.proxy` cannot transfer files.** Per RunPod's API spec, the proxy
endpoint carries an interactive shell only — scp, sftp, rsync and port
forwarding all need `ssh.direct`, which exists only when `22/tcp` is
published. Since this tool exists to move files, the RunPod provider always
adds `22/tcp` and always uses `direct`. You cannot configure that away.

**`startSsh` does nothing without a registered account key.** The flag
provisions your *account's* registered public keys into the pod. With none
registered, the pod is created, billed, and unreachable. `preflight` checks
`GET /v2/account/ssh-keys` first and refuses.

**Cloudflare bans urllib's default User-Agent.** `api.runpod.io` sits behind
Cloudflare, which rejects `Python-urllib/3.x` with HTTP 403 (error 1010,
`browser_signature_banned`) before the request reaches RunPod at all. Every
request sends `podrun/0.2`. If you fork this, keep that header.

**The old client doubled the API prefix.** The RunPod OpenAPI server is the
bare host and every path carries its own `/v2`; the previous version used a
`/v2` base *and* `/v2` paths, producing `/v2/v2/pods`. The current provider
takes both from the spec, and a test pins every path.

**Lambda needs a region and can just say no.** There is no "place it for me":
you launch into a named region, and if it has no capacity the API returns
`insufficient-capacity`. The provider turns the regions-with-capacity list
into one offer per region and the session walks them; `machine.regions`
is a preference order, empty means anywhere. If every region refuses, the
run fails before anything is billed. `ssh_key_name` must be the exact name
registered on the account, and there can be only one.

**Detached runs do not stop on Ctrl-C.** That is the whole point of
`--detach`, and it cuts both ways: closing the terminal, killing the CLI, or
losing the laptop leaves the machine running until the watchdog's
max-lifetime or idle-timeout fires. `status` tells you; `kill` stops it.

**The watchdog holds a provider credential.** To terminate itself, the
instance needs a token that can call the provider API. Today that is your
API key, delivered through the provider's env mechanism on detached runs
only (attached runs never get it). Neither provider offers per-instance
scoped tokens yet. It is a token on a rented box in someone else's
datacenter; use a key you can rotate, and keep `orphans` as the backstop.

**The HF bucket download URL is unverified.** `collect()` for the hf store
assumes a bucket file resolves at
`https://huggingface.co/buckets/{owner}/{bucket}/resolve/{path}`, by analogy
with repo `resolve`. If buckets serve files differently, set
`stores.hf.download_url_template` in the config rather than editing code.
The `hf buckets` subcommand needs a recent `huggingface_hub`; the instance
setup installs `>=1.30`.

**Python 3.10 images fail the install.** Decimate requires 3.11+. The setup
step asserts `vars.min_python` on the instance and stops with a clear
message rather than letting `pip install -e .` fail confusingly 20 minutes
in.

**`embed`, not `embed-pod`, can silently cost you the GPU.** On an image that
already ships a CUDA-matched torch, installing Decimate's `embed` extra lets
pip re-resolve torch from PyPI and possibly replace it with a CPU-only
wheel. `jobs/embed_cifar.json` installs `[embed-pod]` and the setup script
asserts `torch.cuda.is_available()` before doing any work. There is a test
asserting `".[embed]"` never appears in that job.

**Secrets never ride in the code tarball** (INV-15). The code upload
excludes `*.env`, `*.token`, `hf_token*`, `*secret*`, `*.pem`, `*.key` and
ssh identities, and the patterns are file-shaped on purpose so
`tokenizer.py` still ships. Tokens reach the instance only through the
provider's env mechanism.

**Host key checking is disabled for these connections.** A machine you just
created has a host key you have never seen, so there is nothing to verify
against and a `known_hosts` entry would only accumulate garbage. The honest
cost: this gives up detection of an on-path attacker between you and the
machine. It is scoped to machines this tool created and never touches your
real `known_hosts` (`UserKnownHostsFile=/dev/null`).

**The output filename is derived, not guessed.** `embed_cifar100.py` inserts
the encoder name before the extension, so `embeddings.parquet` with
`--encoder dinov2_vitb14` lands at `embeddings_dinov2_vitb14.parquet`. The
job's `outputs[].src` mirrors that with `{encoder}`; getting it wrong means
downloading a file that does not exist.

**Uploading the output back to the instance.** `data/cifar10n/` holds both
the inputs *and* a previous 154 MB embeddings file. The job excludes
`embeddings*.parquet` from that input — without it you would ship 154 MB up
just to have it overwritten. The plan's byte count honours the excludes, so
what it prints is what it sends.

## Re-running

The ssh store leaves a fingerprint of the uploaded dataset on the instance,
so a second run against a `--keep-alive` machine skips the 179 MB upload.
The hf store leaves the ref it staged, so a second run on the same volume
is a cache hit. `--force-stage` overrides both. Encoder weights land in
`{cache}` on the volume and are not re-downloaded either.

## Configuration

`config.json` (gitignored) holds account-level settings; what to run lives
in `jobs/`. `config.example.json` is commented inline via `_` keys.

| Key | Notes |
|---|---|
| `provider`, `store` | defaults; `--provider` / `--store` override per command |
| `machine` | default `MachineReq`; a job's `machine` block overrides per field |
| `machine.gpu` | verbatim from `run.py gpus` |
| `machine.image` | RunPod: required, must ship Python 3.11+ and a CUDA torch |
| `machine.volume_gb` | terminate destroys it; results are collected first |
| `providers.runpod.cloud` | `COMMUNITY` is cheaper and fine for short jobs |
| `providers.lambda.ssh_key_name` | exact registered name |
| `stores.ssh.local_out` | where outputs land; default `~/podrun-out/<run_id>` |
| `stores.hf.bucket`, `prefix` | bucket `owner/name`; runs live under `<prefix>/<run_id>/` |
| `ssh_identity` | private key matching a key registered on the account |
| `instance_root` | default `/workspace`; the layout lives under it |

## Tests

No account, no network, no money:

```bash
for t in tests/test_*.py; do python3 $t | tail -1; done
```

| Suite | Covers |
|---|---|
| `test_offline.py` | the CLI end to end with a fake provider, store and transport: dry-run creates nothing, preflight refusal, secret refusal, attached release on success/failure, detached watchdog + no release, hf collect after release, resume/status/fetch/kill/orphans |
| `test_session.py` | money safety in `core/session.py`: INV-1 .. INV-10 |
| `test_scripts.py` | job loading, template validation, every generated script passes `bash -n` and survives spaces |
| `test_stores.py` | ssh store against the real tar/ssh pipeline; hf commands and HTTPS collect |
| `test_providers.py` | RunPod and Lambda against a fake HTTP layer: request bodies, phase mapping, capacity errors, tags |
| `test_client.py` | instance-side `Run` and the watchdog |
| `test_transport.py` | the real tar/ssh subprocess pipelines via `tests/fakebin/ssh` |

`tests/fakebin/ssh` reproduces ssh's join-and-reparse argument handling, so
the transport and store tests exercise the production subprocess code and
catch quoting bugs that would otherwise only appear against a real machine.

## What is not tested

The live path — machine creation, the wait loop, a real job, the watchdog
actually terminating anything, an HF bucket actually serving a file — has
still never been run end to end. It cannot be exercised without creating a
billable machine, and it has not been. The pieces are covered above and the
API calls come from the live OpenAPI documents, but the first real `run` is
still a first real run. Start with `--dry-run`, then `keys`, then a short
attached job, and keep `orphans` in your back pocket.

## Layout

```
run.py                     entry point (python3 run.py <command>)
config.example.json        copy to config.json
jobs/                      declarative job specs (embed_cifar, finetune_detector)
docs/INVARIANTS.md         the numbered guarantees the tests cite
docs/execution-model.md    the design: providers, stores, attached vs detached
podrun/cli.py              commands; the only module that sees both a provider and a store
podrun/core/types.py       MachineReq, Offer, Machine, Endpoint, JobSpec, Layout, RunRecord
podrun/core/session.py     preflight, acquire, wait, release, Attached/DetachedSession, orphans
podrun/core/state.py       ~/.cache/podrun/state.json, written before acquire
podrun/core/transport.py   ssh + tar
podrun/core/staging.py     code upload and its excludes
podrun/core/jobspec.py     job JSON loading, validation, templating
podrun/core/scripts.py     bash generators: setup, run, verify, save, watchdog, status probe
podrun/providers/          runpod.py, lambda_.py, _http.py
podrun/stores/             ssh.py, hf.py
podrun/client/             instance side: Run (heartbeat, status, checkpoints) and the watchdog
tests/                     offline suites + the ssh shim
```
