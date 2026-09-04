"""SSH transport: run commands on the machine, and move directories both ways.

Transfers are `tar` piped over `ssh` rather than rsync. rsync would give
resumability, but the flag sets differ enough between GNU rsync and the
openrsync that ships with current macOS (no `--info=progress2`, no
`--partial`, no `--mkpath`) that depending on it means depending on which
rsync the user happens to have. `tar` and `ssh` are present and behave
identically on both ends, which for a few hundred MB is the better trade.

Skip-if-unchanged is handled a level up (the ssh store's fingerprint), so a
re-run does not re-send a dataset the pod already has.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

# Ephemeral pods get a fresh host key every time, and we just created this one
# through an authenticated API call, so there is no prior key to compare
# against and a known_hosts entry would only collect garbage. We therefore
# disable host-key checking for these connections. The honest tradeoff: this
# gives up detection of an on-path attacker between here and the pod. It is
# scoped to pods this tool created and never touches your real known_hosts.
_SSH_HARDENING = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ServerAliveInterval=20",
    "-o", "ServerAliveCountMax=6",
]


class RemoteError(RuntimeError):
    pass


def identity_blockers(identity: Optional[str]) -> List[str]:
    """Why this private key could not be used non-interactively, if so.

    Every ssh call here sets `BatchMode=yes`, which forbids prompting. A
    passphrase-protected key therefore only works when it is loaded into an
    ssh-agent -- and a key that is *not* usable makes a machine we create
    billable and unreachable, which is INV-1's whole concern. Checking this
    locally costs nothing and happens before we spend anything.

    Returns a list of human-readable blockers; empty means usable.
    """
    if not identity:
        return []   # no -i: ssh will try its defaults and the agent
    path = Path(identity).expanduser()
    if not path.exists():
        return [f"ssh_identity {path} does not exist."]

    # -P '' succeeds only on an unencrypted key; on an encrypted one it fails
    # rather than prompting, which is exactly the distinction we need.
    try:
        plain = subprocess.run(["ssh-keygen", "-y", "-P", "", "-f", str(path)],
                               capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return []   # cannot tell; do not block the run over a broken ssh-keygen
    if plain:
        return []

    # Encrypted. Usable only if the agent already holds it.
    try:
        listed = subprocess.run(["ssh-add", "-l"], capture_output=True, timeout=15)
        loaded = listed.stdout.decode("utf-8", "replace") if listed.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        loaded = ""
    pub = path.with_suffix(path.suffix + ".pub") if path.suffix else Path(str(path) + ".pub")
    fingerprint = ""
    try:
        got = subprocess.run(["ssh-keygen", "-lf", str(pub)], capture_output=True, timeout=15)
        if got.returncode == 0:
            parts = got.stdout.decode("utf-8", "replace").split()
            fingerprint = parts[1] if len(parts) > 1 else ""
    except (OSError, subprocess.TimeoutExpired):
        pass
    if fingerprint and fingerprint in loaded:
        return []

    return [
        f"ssh_identity {path} is passphrase-protected and is not loaded in your "
        "ssh-agent. Every connection here uses BatchMode, which cannot prompt, so "
        "the machine would be created, billed, and unreachable.\n"
        "  Fix with:  ssh-add --apple-use-keychain " + str(path) + "\n"
        "  (drop --apple-use-keychain off macOS; check with `ssh-add -l`)"
    ]


class Remote:
    """One pod, reachable over direct SSH."""

    def __init__(self, host: str, port: int, username: str,
                 identity: Optional[str] = None, connect_timeout: int = 15):
        self.host = host
        self.port = int(port)
        self.username = username
        self.identity = str(Path(identity).expanduser()) if identity else None
        self.connect_timeout = connect_timeout

    # ---------------------------------------------------------------- plumbing

    def _ssh_argv(self, extra: Sequence[str] = ()) -> List[str]:
        argv = ["ssh", "-p", str(self.port)]
        argv += _SSH_HARDENING
        argv += ["-o", f"ConnectTimeout={self.connect_timeout}"]
        if self.identity:
            # IdentitiesOnly stops ssh-agent from offering a dozen other keys
            # and tripping the server's MaxAuthTries before ours is reached.
            argv += ["-i", self.identity, "-o", "IdentitiesOnly=yes"]
        argv += list(extra)
        argv.append(f"{self.username}@{self.host}")
        return argv

    def describe(self) -> str:
        return " ".join(shlex.quote(a) for a in self._ssh_argv())

    # ---------------------------------------------------------------- commands

    def probe(self) -> bool:
        """True once sshd is actually accepting our key.

        A pod reports RUNNING before sshd has finished starting, so the
        lifecycle wait polls this rather than trusting status alone.
        """
        argv = self._ssh_argv(["-o", "BatchMode=yes"]) + ["true"]
        try:
            return subprocess.run(argv, capture_output=True, timeout=self.connect_timeout + 10).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def run(self, script: str, stream: bool = True, check: bool = True) -> int:
        """Run a bash script on the pod.

        The script is fed to `bash -s` on stdin rather than passed as an
        argument, so quoting survives intact no matter what is in it. Output
        streams to this terminal as it arrives.
        """
        argv = self._ssh_argv(["-o", "BatchMode=yes"]) + ["bash", "-s"]
        if stream:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE)
            proc.communicate(script.encode())
            rc = proc.returncode
        else:
            done = subprocess.run(argv, input=script.encode(), capture_output=True)
            rc = done.returncode
            sys.stdout.write(done.stdout.decode("utf-8", "replace"))
            sys.stderr.write(done.stderr.decode("utf-8", "replace"))
        if check and rc != 0:
            raise RemoteError(f"remote command failed (exit {rc})")
        return rc

    def capture(self, script: str) -> str:
        """Run a script and return its stdout, raising on failure."""
        argv = self._ssh_argv(["-o", "BatchMode=yes"]) + ["bash", "-s"]
        done = subprocess.run(argv, input=script.encode(), capture_output=True)
        if done.returncode != 0:
            raise RemoteError(
                f"remote command failed (exit {done.returncode}): "
                + done.stderr.decode("utf-8", "replace").strip()
            )
        return done.stdout.decode("utf-8", "replace")

    # ---------------------------------------------------------------- transfer

    def upload_dir(self, local: Path, remote_dir: str, excludes: Iterable[str] = ()) -> None:
        """Send the *contents* of `local` into `remote_dir`, creating it."""
        local = Path(local).expanduser().resolve()
        if not local.is_dir():
            raise RemoteError(f"not a directory: {local}")

        tar_argv = ["tar", "czf", "-", "-C", str(local)]
        for pattern in excludes:
            tar_argv += ["--exclude", pattern]
        tar_argv.append(".")

        ssh_argv = self._ssh_argv(["-o", "BatchMode=yes"]) + [
            "bash", "-c", shlex.quote(f"mkdir -p {shlex.quote(remote_dir)} && tar xzf - -C {shlex.quote(remote_dir)}")
        ]

        sender = subprocess.Popen(tar_argv, stdout=subprocess.PIPE)
        receiver = subprocess.Popen(ssh_argv, stdin=sender.stdout)
        # Let the sender see SIGPIPE if the receiver dies, instead of hanging.
        if sender.stdout:
            sender.stdout.close()
        receiver.communicate()
        sender.wait()
        if sender.returncode not in (0, None):
            raise RemoteError(f"tar failed while reading {local} (exit {sender.returncode})")
        if receiver.returncode != 0:
            raise RemoteError(f"upload to {remote_dir} failed (exit {receiver.returncode})")

    def download_files(self, remote_dir: str, names: Sequence[str], local_dir: Path) -> None:
        """Fetch specific files from `remote_dir` into `local_dir`.

        Named files rather than a whole tree: the point of the run is a
        handful of parquet files, and pulling the pod's entire data directory
        back would drag the 178 MB CIFAR archive home with it.
        """
        local_dir = Path(local_dir).expanduser()
        local_dir.mkdir(parents=True, exist_ok=True)
        if not names:
            return

        quoted = " ".join(shlex.quote(n) for n in names)
        remote_cmd = f"tar czf - -C {shlex.quote(remote_dir)} {quoted}"
        ssh_argv = self._ssh_argv(["-o", "BatchMode=yes"]) + ["bash", "-c", shlex.quote(remote_cmd)]

        sender = subprocess.Popen(ssh_argv, stdout=subprocess.PIPE)
        receiver = subprocess.Popen(["tar", "xzf", "-", "-C", str(local_dir)], stdin=sender.stdout)
        if sender.stdout:
            sender.stdout.close()
        receiver.communicate()
        sender.wait()
        if sender.returncode not in (0, None):
            raise RemoteError(f"remote tar failed in {remote_dir} (exit {sender.returncode})")
        if receiver.returncode != 0:
            raise RemoteError(f"download into {local_dir} failed (exit {receiver.returncode})")
