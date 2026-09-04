# podrun

One command to rent a RunPod GPU, push your **local** Decimate code and CIFAR
data to it, run the embedding step, pull the result back, and terminate the
pod.

```bash
export RUNPOD_API_KEY='...'
python3 run.py run
```

Separate from the `decimate` repo on purpose — nothing here is imported by
Decimate, and Decimate is not imported by this. It talks to a checkout of it
by path (`paths.local_repo`).

## Why this exists

The [`docs/runpod/`](../decimate/docs/runpod/README.md) guide has the pod
download CIFAR-10 itself, because for a first run that is simpler. This tool
takes the other route: **you already have the data locally, so the pod never
fetches a dataset.** Everything ships from your machine over SSH.

That is also what makes it automatable. There is no browser step, no waiting
on a Toronto mirror, and no "did I remember to terminate it" — the pod is
created and destroyed inside one process.

## Requirements

- **Python 3.9+** — stock `/usr/bin/python3` on macOS is fine. No pip install,
  no virtualenv, no third-party packages. Just `ssh` and `tar`, which you have.
- **A RunPod API key** — console → Settings → API Keys.
- **An SSH public key registered on your RunPod account** — console → Settings
  → SSH Public Keys. This is not optional and not something the tool can do
  for you; see below.

## Setup

```bash
cp config.example.json config.json
$EDITOR config.json
export RUNPOD_API_KEY='...'
```

Check your account is ready, and see what a run would do — both are free and
neither creates anything:

```bash
python3 run.py keys        # confirms a registered SSH key exists
python3 run.py gpus        # GPU type ids, $/hr, availability
python3 run.py run --dry-run
```

`--dry-run` is fully offline: it validates the config and your local paths and
prints the plan without needing a working API key.

Then:

```bash
python3 run.py run
```

## What a run does

```
create pod ──▶ wait RUNNING ──▶ wait ssh.direct ──▶ wait sshd
     │
     ├─ upload code   ~740 KB   (excludes .git, data/, runs/, venvs)
     ├─ upload data   ~179 MB   (CIFAR-10 archive + the 3 label parquets)
     ├─ setup         asserts py>=3.11 + CUDA torch, installs [embed-pod]
     ├─ embed         scripts/embed_cifar100.py, batch 256, workers = nproc
     ├─ verify        rows / dim / finite / unit-norm / md5, on the pod
     └─ download      just the embeddings parquet  ~154 MB
     │
terminate pod ◀── always, including on failure
```

Roughly 30–45 minutes wall-clock and well under a dollar, most of it upload
and setup rather than GPU time.

## Money safety

A pod bills for as long as it exists, so that is the thing this tool is most
careful about.

- **Terminate is in a `finally`.** `PodSession.__exit__` terminates whether the
  body succeeded, raised, or was Ctrl-C'd. There is a test that kills the job
  mid-flight and asserts the pod still dies.
- **Terminate is retried** with backoff, and if it ultimately fails the tool
  prints the pod id and the exact command to kill it, loudly.
- **Every pod is tagged** (`PODRUN_TAG=decimate-embed`) and name-prefixed, and
  its id is written to `~/.cache/podrun/active-pods.json` *before* creation
  returns. If the process is SIGKILLed — the one case a `finally` cannot cover
  — the pod is still findable:

  ```bash
  python3 run.py orphans              # list pods this tool left alive
  python3 run.py orphans --terminate  # kill them
  python3 run.py kill <pod-id>        # kill one
  ```

  Orphan detection matches only the tag, the name prefix, or the local state
  file, so pods you created by hand are never touched.
- **It refuses to create a pod it could not use.** No registered SSH key, or a
  missing local upload path, and it exits before spending anything.
- `--keep-alive` leaves the pod up for debugging, and says so in the loudest
  terms it can, with the kill command.

## Things that will bite you, and how this handles them

**`ssh.proxy` cannot transfer files.** Per RunPod's API spec, the proxy
endpoint carries an interactive shell only — scp, sftp, rsync and port
forwarding all need `ssh.direct`, which exists only when `22/tcp` is
published. Since this tool exists to move files, `build_spec` always adds
`22/tcp` and always uses `direct`. You cannot configure that away.

**`startSsh` does nothing without a registered account key.** The flag
provisions your *account's* registered public keys into the pod. With none
registered, the pod is created, billed, and unreachable. `run` checks
`GET /v2/account/ssh-keys` first and refuses.

**Cloudflare bans urllib's default User-Agent.** `api.runpod.io` sits behind
Cloudflare, which rejects `Python-urllib/3.x` with HTTP 403 (error 1010,
`browser_signature_banned`) before the request reaches RunPod at all. The
client sends its own agent string. If you fork this, keep that header.

**Python 3.10 images fail the install.** Decimate requires 3.11+. The setup
step asserts the version on the pod and stops with a clear message rather than
letting `pip install -e .` fail confusingly 20 minutes in.

**`embed`, not `embed-pod`, can silently cost you the GPU.** On an image that
already ships a CUDA-matched torch, installing Decimate's `embed` extra lets
pip re-resolve torch from PyPI and possibly replace it with a CPU-only wheel.
The generated setup script installs `[embed-pod]` and asserts
`torch.cuda.is_available()` before doing any work. There is a test asserting
the string `".[embed]"` never appears in that script.

**Host key checking is disabled for these connections.** A pod you just
created has a host key you have never seen, so there is nothing to verify
against and a `known_hosts` entry would only accumulate garbage. The honest
cost: this gives up detection of an on-path attacker between you and the pod.
It is scoped to pods this tool created and never touches your real
`known_hosts` (`UserKnownHostsFile=/dev/null`).

**The output filename is derived, not guessed.** `embed_cifar100.py` inserts
the encoder name before the extension, so `embeddings.parquet` with
`--encoder dinov2_vitb14` lands at `embeddings_dinov2_vitb14.parquet`. Getting
this wrong means downloading a file that does not exist, so `expected_out_name`
mirrors that rule and a test pins it.

**Uploading the output back to the pod.** `data/cifar10n/` holds both the
inputs *and* a previous 154 MB embeddings file. The example config excludes
`embeddings*.parquet` from the upload — without it you would ship 154 MB up
just to have it overwritten. The plan's byte count honours the excludes, so
what it prints is what it sends.

## Re-running

The pod remembers a fingerprint of the uploaded dataset, so a second run
against a `--keep-alive` pod skips the 179 MB upload entirely. `--force-upload`
overrides it.

To compare encoders, change `job.encoder` and re-run. The DINOv2/CLIP weights
land in `/workspace/.cache`, so with `--keep-alive` the second encoder does not
re-download them.

## Configuration

Everything lives in `config.json` (gitignored). `config.example.json` is
commented inline via `_note` keys. The fields that matter most:

| Key | Notes |
|---|---|
| `pod.gpu_type_id` | Must match a `GPU TYPE ID` from `run.py gpus` verbatim |
| `pod.cloud` | `COMMUNITY` is cheaper and fine for a job this short |
| `pod.image` | Must ship Python **3.11+** and a CUDA torch |
| `pod.volume_gb` | Terminate destroys this. Fine — results are downloaded first |
| `ssh_identity` | Private key matching a key registered on your account |
| `data_uploads[].excludes` | fnmatch patterns, applied by `tar --exclude` |
| `job.batch_size` | 256 on 24 GB, 128 on 12–16 GB |
| `job.amp` | fp16. Faster, but the vectors differ from an fp32 cache — don't mix |

## Tests

No account, no network, no money:

```bash
python3 tests/test_offline.py     # spec, scripts, lifecycle, orphans
python3 tests/test_transport.py   # the real tar/ssh pipelines, via a shim
```

`tests/fakebin/ssh` reproduces ssh's join-and-reparse argument handling, so
the transport tests exercise the production subprocess code and catch quoting
bugs that would otherwise only appear against a real pod.

## What is not tested

The live path — pod creation, the wait loop, and a real embed — cannot be
exercised without creating a billable pod, so it has not been run end to end.
The pieces it is built from are covered above, and the API calls come from the
live OpenAPI document, but the first real `run` is still a first real run.
Start with `--dry-run`, then keep `orphans` in your back pocket.

## Layout

```
run.py                  entry point (python3 run.py <command>)
config.example.json     copy to config.json
podrun/api.py           RunPod REST v2 client, stdlib only
podrun/remote.py        ssh + tar transport
podrun/lifecycle.py     create / wait / terminate, orphan tracking
podrun/job.py           upload, remote scripts, download
podrun/cli.py           commands and argument parsing
tests/                  offline suites + the ssh shim
```
