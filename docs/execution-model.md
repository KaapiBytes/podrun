# Execution model

## Disposable job contract

Under the [storage decision](../CLOUD_GPU_STORAGE_DECISION.md), one job owns
one disposable GPU for **source → run → sink → terminate**. The CLI enforces
the source and sink declarations and supports checking downloaded sinks
against a SHA-256 manifest. Recovery of partial work and watchdog coverage
for attached jobs remain design targets.

- **Before renting**, require an explicit data source, a run command, and at
  least one sink. A source describes how to obtain the data. Each sink
  names an artifact and where its durable copy will live.
- **Source** the data onto the attached disk and check it before launching
  the workload. For an image index, this could mean downloading the
  dataset on the Pod and checking the files against its manifest.
- **Run** the workload. **Sink** the declared artifacts, such as the index
  and metrics, and verify each copy at its destination. After an error,
  attempt to save available artifacts within the remaining time. A missing
  required sink makes the job unsuccessful.
- **Terminate** immediately once the sinks are verified, or after bounded
  recovery on failure. Report a termination failure with the machine ID.

Reuse the existing per-run heartbeat file and an independent watchdog on
the Pod. Arm it before sourcing. Refresh the heartbeat when a download
advances, a compute batch completes, or a sink transfers data. Size the idle
timeout for the longest expected interval between progress updates. On expiry,
the watchdog requests termination even if the laptop has disconnected.
A separate maximum lifetime, measured from acquisition, bounds a job that
keeps sending heartbeats. Expiry can discard unfinished sinks.

The on-Pod watchdog needs permission to terminate its machine and starts
only after the Pod can execute it. A failure during provisioning, loss of
the watchdog, or a provider outage can still leave a billable machine.
The existing ownership tags and `orphans` command support recovery.

## Earlier execution model

How a job runs end to end, once podrun is generalised past the single
hard-coded Decimate embedding step.

> **Status: implemented, never run live.** The layout below exists under
> `podrun/` (`core/`, `providers/`, `stores/`, `client/`) and every invariant in
> [INVARIANTS.md](INVARIANTS.md) has a test, but no machine has been created
> through it yet. `providers/runpod.py` and `providers/lambda_.py` were written
> from the live OpenAPI documents, not from a working run. The old single-job
> tool this grew out of had the same caveat, and porting it surfaced a URL bug
> (`/v2/v2/...`) that would have failed its first real call -- so treat the
> first `run` as a first run. Start with `--dry-run`, then `keys`, then a
> cheap GPU with `orphans` in your back pocket.

## Three layers

The current code already has the seam; it just isn't named. `remote.py` takes a
host/port/user and knows nothing about pods. `job.py` knows about Decimate, not
RunPod. Only `api.py` and parts of `lifecycle.py` are provider-specific.

```
core/       session lifecycle + billing safety, ssh/tar transport,
            staging, artifact handling            ← invariant
providers/  runpod.py, lambda.py                  ← ~150 lines each
stores/     hf.py (repos + buckets), s3.py        ← ~100 lines each
jobs/       declarative config, no Python         ← yours to write
```

### Provider

```python
class Provider(Protocol):
    def preflight(self) -> list[str]:          # blockers; refuse before spending
    def candidates(self, req) -> list[Offer]:  # price-ranked, capacity-aware
    def acquire(self, offer) -> Machine
    def wait_ready(self, id) -> Endpoint       # host, port, user
    def release(self, id) -> None
    def list_owned(self) -> list[Machine]      # by tag, for orphans
```

`candidates()` is the method that earns the abstraction. RunPod lets you name a
GPU type and places it for you, so it returns one offer per type. Lambda
requires an explicit region and may simply refuse, so it returns one offer per
(type, region) that currently has capacity. The core walks the list until
`acquire` succeeds — Lambda's placement problem becomes data the core already
knows how to iterate, instead of a retry loop hidden inside one provider.

`preflight()` is provider-specific in content ("no SSH key registered on this
account") and universal in contract: *refuse before spending anything*. That is
the existing check in `cmd_run`, generalised.

### Store

```python
class Store(Protocol):
    def stage_cmd(self, ref, dest) -> str:   # shell the INSTANCE runs to pull
    def save_cmd(self, src, ref) -> str:     # shell the INSTANCE runs to push
    def pull(self, ref, local) -> None:      # laptop-side fetch
```

The first two return *shell commands*, not transfers. The instance runs
`hf download` or `hf sync` itself, exactly the way `build_setup_script` already
generates bash rather than driving pip from here. That keeps the laptop thin
and keeps `huggingface_hub` off it — the instance is a GPU box with pip, it can
have whatever dependencies it likes.

## Where data lives

| What | Where | Why |
|---|---|---|
| Code (~740 KB) | laptop → instance, ssh+tar | Small, changes every run. Round-tripping it through a bucket adds latency and a write for nothing. |
| Datasets | HF **dataset repo** | Write-once. The revision SHA is a content-addressed cache key. |
| Checkpoints, outputs, logs | HF **bucket** | Mutable, overwrite-in-place, Xet chunk dedup. |
| Encoder / backbone weights | instance volume cache | Fetched from the internet once per volume, not per run. |

The repo-vs-bucket split is not cosmetic. Buckets are a separate repo type:
non-versioned, mutable, S3-compatible, explicitly built for checkpoints. A
git-backed dataset repo accumulates LFS history on every write, degrades after
a few thousand commits, and does not free space on delete without a
history-rewriting squash. Point checkpoints at a dataset repo and you will hit
that wall.

## What happens to the fingerprint cache

`job.py`'s `fingerprint()` answers *"has this specific pod already received
these bytes from me?"* — a sha256 over (relpath, size, mtime), compared against
a marker file on the pod. A new pod is always cold, which means the full
dataset upload from your home uplink.

Three things change at once:

1. **The key becomes content-addressed and global.** An HF revision SHA
   identifies that data on every machine, forever. Size+mtime is a local
   heuristic whose own docstring concedes it is "not a cryptographic
   guarantee."
2. **The cache moves to the machine's persistent volume**, so it survives
   termination and a *different* instance in the same region can hit it.
3. **The check leaves your code.** The instance runs
   `hf download --revision <sha>` and the HF client's own cache decides whether
   to transfer. `fingerprint()` gets deleted.

The dataset then moves once per (volume, dataset version) rather than once per
run — and when it does move it is CDN → datacenter rather than home uplink →
datacenter. The cache mattering less is itself the win.

## Job A — inference (`embed_cifar`)

```
CLI (laptop)        Provider API        Instance           HF (repo + bucket)
     │                    │                 │                      │
     ├─ preflight() ─────►│                 │                      │
     │◄─ ok / blockers ───┤                 │                      │
     ├─ resolve dataset ref ───────────────────────────────────────►│
     │◄─ revision abc123 ──────────────────────────────────────────┤
     │                    │                 │                      │
     │  ── print plan, confirm ──                                  │
     ├─ record(intent) ──►│  state file written BEFORE acquire     │
     ├─ acquire(offer) ──►│                 │                      │
     │◄─ machine id ──────┤                 │                      │
     ├─ wait_ready() ────►│                 │                      │
     │◄─ endpoint ────────┤                 │                      │
     ├─ probe sshd ────────────────────────►│                      │
     │                    │                 │                      │
     ├─ ssh+tar: code (740 KB) ────────────►│                      │
     ├─ ssh: stage_cmd ────────────────────►│                      │
     │                    │                 ├─ hf download @abc123►│
     │                    │                 │◄─ 179 MB or cache hit┤
     ├─ ssh: setup ────────────────────────►│                      │
     ├─ ssh: run (embed) ──────────────────►│   ~10 min GPU        │
     ├─ ssh: verify ───────────────────────►│                      │
     ├─ ssh: save_cmd ─────────────────────►│                      │
     │                    │                 ├─ hf sync → bucket ──►│
     │◄─ exit 0 ──────────────────────────┤                      │
     ├─ release(id) ─────►│  ★ billing stops here                 │
     │                    │                                        │
     ├─ pull(bucket/run-42/embeddings_*.parquet) ─────────────────►│
     │◄─ 154 MB ───────────────────────────────────────────────────┤
```

**★ Terminate now happens before the download.** Today the pod stays alive and
billing for the whole 154 MB pull home. Once results are durable in the bucket,
`save_cmd` returning is the end of the GPU's usefulness — so release
immediately and fetch at leisure. Or never: if the next pipeline stage also
runs on a GPU, it can read `hf://` directly and the artifact never touches your
laptop.

Everything else about Job A is the current design. Synchronous, `release()` in
a `finally`, state file written before `acquire`. The existing money-safety
model is exactly right for this shape of job.

## Job B — fine-tuning an object detector

```
CLI (laptop)        Provider API        Instance           HF (repo + bucket)
     │                    │                 │                      │
     ├─ resolve dataset ref ──────────────────────────────────────►│
     │◄─ revision def456 ──────────────────────────────────────────┤
     ├─ look for existing run state ──────────────────────────────►│
     │◄─ ckpt @ step 4500  (or none) ──────────────────────────────┤
     ├─ acquire + ready ─►│                 │                      │
     ├─ ssh+tar: code ─────────────────────►│                      │
     ├─ ssh: install watchdog ─────────────►│                      │   max-lifetime 12h, idle-timeout 30m
     ├─ ssh: stage_cmd ────────────────────►│                      │
     │                    │                 ├─ hf download @def456►│
     │                    │                 │◄─ cache hit on volume┤
     ├─ ssh: resume_cmd ───────────────────►│                      │
     │                    │                 │◄─ hf sync ckpt/latest┤
     ├─ ssh: launch DETACHED ──────────────►│                      │   nohup train.py &
     │◄─ run id ────────────────────────────┤                      │
     │                    │                 │                      │
   ══╡ CLI EXITS — does NOT release the machine ╞══════════════════│
     │                    │                 │                      │
     │                    │                 │  every N steps:      │
     │                    │                 ├─ hf sync ckpt/ ─────►│
     │                    │                 ├─ write status.json ─►│
     │                    │                 │  ...                 │
     │                    │                 │                      │
   ──╴ later: podrun status <run> ╶────────────────────────────────│
     ├─ read status.json ─────────────────────────────────────────►│
     │◄─ step 12000, loss 0.31, heartbeat 40s ago ─────────────────┤
     │                    │                 │                      │
   ┄┄┤ ✗ instance preempted at step 13200 ├┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│
     │                    │                 │                      │
   ──╴ podrun resume <run> ╶───────────────────────────────────────│
     ├─ acquire + ready ─►│                 │                      │   new machine, maybe new provider
     ├─ ssh: stage + resume ───────────────►│                      │
     │                    │                 │◄─ ckpt @ step 13000 ─┤
     ├─ ssh: relaunch DETACHED ────────────►│                      │
     │                    │                 │                      │
     │                    │                 ├─ final model sync ──►│
     │                    │                 ├─ status: done ──────►│
     │                    │                 └─ self-terminate ──►  Provider API
     │                    │                 │                      │
     ├─ podrun fetch <run> ───────────────────────────────────────►│
     │◄─ weights + metrics ────────────────────────────────────────┤
```

### The bucket makes the run outlive the machine

That is the whole structural change. Checkpoints, status and final artifacts
are durable outside the instance, so preemption is an inconvenience rather than
a lost day — which is what makes spot pricing usable, and spot is where the
real savings on training are.

### `status.json` replaces SSH for monitoring

Your laptop never needs a live connection to know what is happening. A
heartbeat timestamp also gives liveness detection for free: stale heartbeat +
machine still billing = something is wedged, go look.

### Terminate-in-`finally` inverts, and this is the important part

For Job A, `PodSession.__exit__` terminating on every path is the single best
safety property in the codebase. For Job B it is a footgun that kills an
eight-hour run when you close your laptop. The same rule cannot be right in
both places.

The guarantee has to move onto the instance: a watchdog with a max-lifetime and
an idle-timeout, installed at boot via `user_data`/env. That is *stronger* than
what exists today, because it survives a SIGKILL of the CLI — the one case the
current `finally` cannot cover and the state file only papers over.

The cost is real and should be stated plainly: **the instance needs a provider
credential scoped to terminating itself.** That is a token on a rented box in
someone else's datacenter. Two mitigations, both worth doing:

- Mint it scoped to that one instance id where the provider supports it.
- Keep `podrun orphans` as the backstop, with a max-age sweep. Do not rely on
  the watchdog alone. A watchdog that fails silently is a pod that bills until
  you notice.

### Xet dedup pays off here specifically

Fine-tuning a detector usually freezes most of the backbone, so checkpoint N+1
differs from N in a small fraction of chunks. You sync every N steps but upload
a fraction of the model each time.

Note the distinction: chunk-level dedup on *transfer* applies to everyone.
Dedup-based *billing*, where shared chunks reduce the billed footprint, is an
Enterprise feature. Assume you are billed on logical size.

## Shared vs. divergent

Identical across both job types:

- `preflight`, `candidates`, `acquire`, `wait_ready`
- code upload over ssh+tar
- `stage_cmd`, `save_cmd`
- orphan tracking and the state file

Divergent:

| | Inference | Training |
|---|---|---|
| Execution | attached, blocking | detached + watchdog |
| Artifacts | once, at the end | checkpoint loop every N steps |
| Termination | `release()` in a `finally` | self-terminate, laptop-independent |
| Recovery | re-run | `resume` from bucket checkpoint |

In practice that is one `--detach` flag, a watchdog script, and three commands
(`status`, `resume`, `fetch`). The job config stays declarative; training adds
`checkpoint_every` and an artifact prefix.

## Credentials

The instance needs an HF token to pull private data and push artifacts. Do not
let it ride along in the code tarball — pass it through the provider's env
mechanism (RunPod `env`, Lambda `user_data`) and mint a **fine-grained token
scoped to just the repos this job touches**.

Same reasoning as the SSH host-key note in the README: it is a rented machine,
be explicit about what you are handing it and why.

## Open questions

- **Does the laptop keep its zero-dependency property?** HF repo downloads are
  plain HTTPS with a bearer token, so `urllib` covers the read path. Buckets
  want the S3 API or the `hf` CLI. Worth deciding deliberately rather than
  drifting into a `pip install`.
- **Self-termination credential scope.** Whether per-instance scoped tokens are
  actually available differs by provider and needs checking before the watchdog
  is built.
- **Egress ratio.** HF includes egress at up to 8:1 against stored volume. At a
  ~350 MB footprint that is ~2.8 GB, or roughly fifteen full dataset pulls a
  month. Keeping the dataset on a persistent volume between runs avoids the
  question entirely; worth confirming the ratio is a soft guideline before
  relying on it.
- **Which provider is default.** Lambda's per-minute billing suits short
  inference runs; RunPod's placement is simpler. No reason to pick yet.

## Build order

The abstraction should be *extracted*, not designed up front. Write the second
provider concretely next to the first, then pull out what turns out to be
identical — two working implementations tell you where the seam is; guessing
does not.

1. Split `core/` out of today's `remote.py` + `job.py`. Both test suites should
   stay green with no edits to `tests/fakebin/ssh`.
2. Make the job declarative. This deletes `expected_out_name`'s special-casing,
   which currently exists only to mirror one script's filename mangling.
3. Add the store, still RunPod-only. Measure the wall-clock win before
   anything else.
4. Add the second provider. Extract `Provider` from what the two share.
5. Add `--detach` + watchdog + `status`/`resume`/`fetch`.

Good smell test throughout: if `core/` or a job config ever needs
`if provider == "lambda"`, the seam has moved and you should follow it.
