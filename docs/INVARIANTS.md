# Invariants

Numbered so tests and code comments can cite them (`# INV-4`). Every one of
these must have at least one test. If you change behaviour that touches one,
change the test in the same commit.

## Money safety (the reason this tool exists)

- **INV-1  Preflight gates spend.** `Provider.preflight()` runs before any
  call that can create a billable resource. A non-empty blocker list means
  `acquire()` is never called.
- **INV-2  Intent is recorded before acquire.** The local state file gets an
  entry *before* `Provider.acquire()` is invoked, and the machine id is written
  the moment `acquire()` returns. A SIGKILL between the two still leaves a
  findable record.
- **INV-3  Every machine is tagged.** `acquire()` is always called with the
  podrun tag set (`podrun:owner=podrun`, `podrun:run=<run_id>`) and a name
  starting with `podrun-`. Providers must put the tag somewhere their list
  endpoint returns.
- **INV-4  Orphan detection matches only ours.** `list_owned()` returns
  machines matching the tag OR the name prefix OR the local state file.
  Nothing else. A machine the user made by hand is never returned.
- **INV-5  Release is idempotent and retried.** `release()` on an
  already-gone machine succeeds silently. Transient failures are retried with
  backoff. If it ultimately fails, the machine id and a manual kill command are
  printed loudly.
- **INV-6  Attached sessions always release.** `AttachedSession.__exit__`
  calls `release()` on success, on exception, and on KeyboardInterrupt, and
  never swallows the exception. `keep_alive=True` is the only opt-out and it
  prints the kill command.
- **INV-7  Detached sessions never release on exit, and always install the
  watchdog.** A detached run leaving the CLI does not terminate the machine;
  the watchdog (max-lifetime + idle-timeout) is installed and confirmed
  running before the CLI returns. If the watchdog cannot be started, the
  session falls back to attached semantics and releases.
- **INV-8  Terminal-bad phases raise, they do not time out.** `wait_ready`
  raises the moment a provider reports a machine in a failed/gone phase
  (RunPod ERROR/TERMINATED, Lambda unhealthy/terminated/preempted), rather
  than polling until the deadline.

## Provider handling

- **INV-9  Candidates are walked in price order.** `candidates()` returns
  offers sorted ascending by `price_per_hour` (unknown price last). The
  session tries them in order and stops at the first `acquire()` that
  succeeds. `NoCapacity` moves to the next offer; any other error aborts.
- **INV-10 One acquire per attempt, recorded each time.** Each `acquire()`
  attempt in the candidate walk gets its own INV-2 intent record. A loop can
  never succeed twice without both being tracked.
- **INV-11 Core has no provider conditionals.** Nothing under `podrun/core/`,
  `podrun/stores/`, `podrun/client/` or in a job spec branches on a provider
  name. If you need to, the seam is in the wrong place.
- **INV-12 Readiness is two-phase everywhere.** `Provider.phase()` reaching
  READY and `Provider.endpoint()` being non-None is necessary but not
  sufficient; the session always probes sshd afterwards.

## Job handling

- **INV-13 Job specs are declarative.** A job is JSON: commands and paths,
  no Python. Commands are templates; the only substitution is the documented
  variable set. Unknown `{var}` is an error at load time, not at run time.
  New runs require a source command or staged inputs and at least one sink.
- **INV-14 Generated scripts are valid bash and survive spaces.** Every
  generated script passes `bash -n`, and every path reaches the shell through
  `shlex.quote` or an environment variable, never string-spliced.
- **INV-15 Secrets never enter the code tarball.** Tokens reach the instance
  only through the provider's env mechanism. The staging excludes and a test
  guarantee no file matching `*.env`, `*.token`, `*token.txt`, `hf_token*`,
  `*secret*`, `*.pem`, `*.key` or an ssh identity is uploaded. The patterns are
  file-shaped on purpose: `tokenizer.py` is code, not a credential.
- **INV-16 Code ships over ssh+tar; data ships via the store.** The code
  upload never contains `data/`, `runs/`, `.git`, checkpoints, or anything
  under the job's input/output roots.
- **INV-17 The ssh store reproduces today's behaviour exactly.** With no
  external store configured, inputs are uploaded from the laptop with the
  fingerprint skip, and outputs are pulled over ssh before release. The
  existing transport tests keep passing unchanged.

## Instance-side client

- **INV-18 Checkpoints are atomic from the reader's view.** `Run.checkpoint()`
  writes the payload fully, then updates the `latest` pointer last. A reader
  following `latest` never sees a partial checkpoint.
- **INV-19 Heartbeat and status never raise into user code.** Store or
  network failures inside `heartbeat()`/`status()` are logged and swallowed.
  The training loop must not die because the Hub had a bad minute.
- **INV-20 The watchdog is independent of the client.** It runs as its own
  process, reads only the heartbeat file's mtime and the wall clock, and
  terminates the machine via the provider API on max-lifetime or idle-timeout
  regardless of whether the user's job ever imported `podrun.client`.
