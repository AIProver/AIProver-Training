"""Drive a HPC cluster from this VM, over one multiplexed ssh connection.

WHY THIS EXISTS
    The three phases of an epoch do not run on the same machine. The RL phase needs GH200s on
    ClusterA; the evolution phase needs the internet for its mutator, which compute nodes reach
    but which is simplest from the VM; the semantic pass needs a Mathlib-loaded Lean REPL that
    lives on the VM. Something has to hold the whole loop while its parts run in three places,
    and the only host that is always up is this one.

WHY IT CAN WORK AT ALL
    HPC requires MFA, which no unattended loop can answer. But ssh CONNECTION MULTIPLEXING
    only authenticates once: `ssh -fNM -S ~/.ssh/clustera.sock clustera` is typed by a human, and
    every later `ssh -S ~/.ssh/clustera.sock` rides that socket with no prompt. The socket is the
    credential. `Cluster.alive()` is therefore the first thing every command checks, because
    the failure mode when it is dead is not an error -- it is a password prompt into a pipe
    that no one will ever answer, and a command that hangs forever.

EVERY RULE BELOW WAS PAID FOR ONCE, in harness_runner/keeper.sh. They are restated here
because this module is where they now have to hold:

  * `ssh -n` on EVERY invocation. ssh reads stdin, so an ssh inside a `while read` loop eats
    the loop's remaining input. That is how a failover list silently lost every candidate
    after the first.
  * Three probes before declaring an endpoint down, not one. This VM runs ~78 agents and can
    stall a single curl under load; treating that as "down" tears a live tunnel out from
    under every in-flight request.
  * Cancel the OLD forward target, which means REMEMBERING it on disk. `ssh -O cancel` matches
    a forward by its exact target, so cancelling with the node you are moving TO can never
    remove a forward bound to the node you are moving FROM -- and the port stays bound, so
    every later forward fails until a human clears it by hand.
  * A dead endpoint is far worse than a stopped run. The harness writes a well-formed
    `compiles=False` when its endpoint is gone, and resume then skips that problem FOREVER as
    a false negative. Anything here that cannot prove an endpoint is live must refuse to
    dispatch rather than guess.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# SLURM states that mean "this job will never do anything again".
FINISHED = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "PREEMPTED",
            "BOOT_FAIL", "OUT_OF_MEMORY", "DEADLINE", "SPECIAL_EXIT", "REVOKED")
# ...and the ones that mean "still ours, keep waiting".
LIVE = ("PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "RESIZING", "SUSPENDED",
        "REQUEUED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT")

# LIVE minus the states a job passes through on its way OUT. `wait()` should keep watching a
# job that is COMPLETING or STAGE_OUT -- it is still ours until it disappears. `_adopt` must
# NOT: a job in those states has already stopped doing work, so adopting it means waiting for
# a corpse and then reporting that the reservation advanced no step.
#
# Observed: a job was cancelled and the loop relaunched a few seconds later, while SLURM still
# said COMPLETING. The new driver adopted it instead of submitting, and would have had to be
# restarted a third time.
ADOPTABLE = tuple(s for s in LIVE if s not in ("COMPLETING", "STAGE_OUT", "SIGNALING"))


class RemoteError(RuntimeError):
    pass


class SubmissionRefused(RemoteError):
    """`sbatch` rejected the job before any job existed.

    A DIFFERENT KIND OF FAILURE FROM A JOB THAT RAN AND FAILED, and the distinction is worth
    a class because the epoch state machine draws exactly the wrong conclusion otherwise.
    HPC's submit filter refuses on things that have nothing to do with the experiment -- a
    filesystem over 95% of quota, an expired allocation, a queue in maintenance. Treated as a
    phase failure, that marks the epoch RL_FAILED and the loop moves to the next one, so a
    full epoch is spent on `rm`-able disk. Observed: epoch 0 was lost to
        "filesystem /work/PROJECT/USER/clusterb is over 95% allocated. Job aborted"
    Nothing had run; nothing had been learned; the epoch was simply gone.
    """


class SocketDown(RemoteError):
    """The ControlMaster is gone, so nothing can be done until a human re-authenticates."""


@dataclass(frozen=True)
class Cluster:
    """One HPC system, reachable through one ControlMaster socket."""

    name: str
    host: str
    sock: Path
    scratch: str
    account: str
    partition: str
    dev_partition: str
    arch: str

    # -- the connection ------------------------------------------------------
    def alive(self) -> bool:
        """Is the multiplexed connection usable? Never prompts, never blocks for long."""
        r = subprocess.run(
            ["ssh", "-n", "-O", "check", "-S", str(self.sock), self.host],
            capture_output=True, timeout=20)
        return r.returncode == 0

    def _base(self) -> list[str]:
        # BatchMode=yes is the second half of the no-prompt guarantee: if the socket is gone,
        # ssh must FAIL rather than fall back to a fresh connection and ask for MFA.
        return ["ssh", "-n", "-S", str(self.sock), "-o", "ControlMaster=no",
                "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.host]

    def sh(self, cmd: str, timeout: int = 120, check: bool = False) -> tuple[int, str]:
        """Run `cmd` remotely. Returns (rc, combined output), stripped."""
        try:
            r = subprocess.run(self._base() + [cmd], capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RemoteError(f"{self.name}: timed out after {timeout}s running: {cmd[:120]}")
        out = (r.stdout + r.stderr).strip()
        # 255 is ssh's own failure, not the command's: almost always the dead socket.
        if r.returncode == 255 and not self.alive():
            raise SocketDown(
                f"{self.name}: the ControlMaster socket {self.sock} is dead. Nothing can run "
                f"until you re-authenticate BY HAND:\n"
                f"    ssh -fNM -S {self.sock} {self.host}\n"
                f"(HPC needs MFA; no script can answer that prompt.)")
        if check and r.returncode != 0:
            raise RemoteError(f"{self.name}: rc={r.returncode} for {cmd[:120]}\n{out[:2000]}")
        return r.returncode, out

    def push(self, local: Path | str, remote: str, excludes: tuple[str, ...] = ()) -> None:
        """rsync a directory (trailing slash semantics) or a file to the cluster.

        TAKES `str` AS WELL AS `Path` ON PURPOSE. rsync's whole directory semantics hinge on
        the trailing slash -- `src/` copies the CONTENTS, `src` copies the DIRECTORY INTO the
        destination -- and `Path` normalises that slash away, so a `Path`-only signature could
        never express the first form. It silently produced `.../rl/rl/` on the first real RL
        launch, and the job died on a missing `env.sh` that had been copied one level too deep.
        Pass a trailing-slash STRING when you mean "the contents of".
        """
        ex = []
        for e in ("__pycache__", "*.pyc", ".git") + excludes:
            ex += ["--exclude", e]
        cmd = ["rsync", "-az", "--delete-after" if str(local).endswith("/") else "-q",
               "-e", f"ssh -o ControlPath={self.sock} -o ControlMaster=no -o BatchMode=yes",
               *ex, str(local), f"{self.host}:{remote}"]
        cmd = [c for c in cmd if c != "-q"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RemoteError(f"{self.name}: rsync failed\n{r.stderr[:2000]}")

    def pull(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["rsync", "-az", "-e",
             f"ssh -o ControlPath={self.sock} -o ControlMaster=no -o BatchMode=yes",
             f"{self.host}:{remote}", str(local)],
            capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RemoteError(f"{self.name}: rsync back failed\n{r.stderr[:2000]}")

    def write_file(self, remote: str, text: str) -> None:
        """Create a remote file from local text, without a temp file on either side."""
        # base64 so no content can be mangled by the shell, a heredoc terminator, or CRLF.
        import base64
        b = base64.b64encode(text.encode()).decode()
        self.sh(f"mkdir -p {shlex.quote(str(Path(remote).parent))} && "
                f"printf %s {shlex.quote(b)} | base64 -d > {shlex.quote(remote)}", check=True)

    # -- SLURM ---------------------------------------------------------------
    def sbatch(self, script: str, args: str = "", extra: str = "", cwd: str | None = None,
               env: dict[str, str] | None = None) -> str:
        """Submit a job and return its id. Raises if SLURM did not accept it.

        A silently-unsubmitted job is the worst outcome here: the loop would wait forever on a
        handoff that nobody is going to write, and report the wait as progress.
        """
        pre = f"cd {shlex.quote(cwd)} && " if cwd else ""
        envs = "".join(f"{k}={shlex.quote(v)} " for k, v in (env or {}).items())
        rc, out = self.sh(f"{pre}{envs}sbatch {extra} {shlex.quote(script)} {args}",
                          timeout=180)
        m = re.search(r"Submitted batch job (\d+)", out)
        if rc != 0 or not m:
            raise SubmissionRefused(
                f"{self.name}: sbatch REFUSED the job (rc={rc}).\n{out[:3000]}")
        return m.group(1)

    def state(self, jobid: str) -> str:
        """The job's SLURM state. Falls through squeue -> sacct, and says UNKNOWN if neither
        knows -- which is NOT the same as finished, and callers must not treat it as such."""
        rc, out = self.sh(f"squeue -h -j {jobid} -o %T", timeout=60)
        s = out.strip().splitlines()
        if s and s[0].strip() in LIVE + FINISHED:
            return s[0].strip()
        rc, out = self.sh(f"sacct -n -X -j {jobid} -o State%-25", timeout=60)
        for line in out.splitlines():
            tok = line.strip().split()
            if tok and tok[0] in FINISHED + LIVE:
                return tok[0]
        return "UNKNOWN"

    def scancel(self, jobid: str) -> None:
        self.sh(f"scancel {jobid}", timeout=60)

    def wait(self, jobid: str, poll: int = 30, timeout: int | None = None,
             on_poll=None) -> str:
        """Block until the job leaves the live states. Returns the final state."""
        t0 = time.time()
        while True:
            st = self.state(jobid)
            if on_poll:
                on_poll(st, time.time() - t0)
            if st in FINISHED:
                return st
            if st == "UNKNOWN":
                # Give SLURM's accounting a moment to catch up before believing this.
                time.sleep(poll)
                if self.state(jobid) == "UNKNOWN":
                    return "UNKNOWN"
            if timeout is not None and time.time() - t0 > timeout:
                raise RemoteError(f"{self.name}: job {jobid} still {st} after {timeout}s")
            time.sleep(poll)

    def joblog(self, pattern: str, lines: int = 60) -> str:
        rc, out = self.sh(f"tail -n {lines} {pattern} 2>/dev/null", timeout=90)
        return out

    def sus(self) -> dict[str, int]:
        """Remaining SUs per account, so a run can refuse to start what it cannot finish."""
        rc, out = self.sh("/usr/local/etc/hpcinfo 2>/dev/null", timeout=60)
        bal: dict[str, int] = {}
        for m in re.finditer(r"\|\s*([A-Z0-9]+)\s+(\d+)\s+\d{4}-\d{2}-\d{2}", out):
            bal[m.group(1)] = int(m.group(2))
        return bal


# ===========================================================================
# HANDOFF FILES
# ===========================================================================
@dataclass(frozen=True)
class Handoff:
    """`node=... port=... job=... ` written by a server job before it finishes loading.

    Written EARLY on purpose -- clients poll /v1/models rather than assuming readiness. The
    jobid is carried so a stale file cannot point a client at a dead node, or at a live server
    running a different epoch's weights, which would produce a completely plausible number for
    the wrong policy.
    """

    node: str
    port: int
    job: str
    fields: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def parse(text: str) -> "Handoff | None":
        kv = dict(re.findall(r"(\w+)=(\S+)", text or ""))
        if not kv.get("node") or not kv.get("port"):
            return None
        try:
            port = int(kv["port"])
        except ValueError:
            return None
        return Handoff(node=kv["node"], port=port, job=kv.get("job", "none"), fields=kv)

    def matches_job(self, jobid: str | None) -> bool:
        return jobid is None or self.job == str(jobid)


def read_handoff(c: Cluster, path: str) -> "Handoff | None":
    rc, out = c.sh(f"cat {shlex.quote(path)} 2>/dev/null", timeout=60)
    return Handoff.parse(out) if rc == 0 else None


# ===========================================================================
# PORT FORWARDS
# ===========================================================================
def endpoint_ok(port: int, tries: int = 3, timeout: int = 20) -> bool:
    """Does an OpenAI server answer on this local port? THREE tries, not one.

    One slow probe is not evidence of death: under a full agent load this host periodically
    stalls a single request for tens of seconds. Acting on that tears down a tunnel that every
    in-flight rollout is using, and vLLM logs nothing at all.
    """
    for i in range(tries):
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/v1/models",
                                        timeout=timeout) as r:
                if b'"object"' in r.read(4096):
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        if i < tries - 1:
            time.sleep(3)
    return False


class Forwards:
    """Local ports pointed at compute nodes, with the previous target remembered on disk.

    The memory OUTLIVES this process on purpose: a stale forward survives a crash, so the
    knowledge of where it points has to survive too, or the port can never be re-pointed.
    """

    def __init__(self, cluster: Cluster, statedir: Path):
        self.c = cluster
        self.dir = Path(statedir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _f(self, port: int) -> Path:
        return self.dir / f"{self.c.name}.{port}"

    def point(self, port: int, node: str, rport: int) -> bool:
        """Make localhost:port reach node:rport. Returns whether it then answered."""
        if not node or not rport:
            # An empty target yields 'Invalid forwarding request', after which ssh drops to a
            # fresh connection and demands MFA -- unanswerable from here.
            return False
        prev = self._f(port).read_text().strip() if self._f(port).is_file() else ""
        base = ["ssh", "-n", "-S", str(self.c.sock), "-o", "BatchMode=yes"]
        if prev and prev != f"{node}:{rport}":
            subprocess.run(base + ["-O", "cancel", "-L", f"{port}:{prev}", self.c.host],
                           capture_output=True, timeout=60)
        # A no-op safety net for a port this file has no memory of (first run, or by hand).
        subprocess.run(base + ["-O", "cancel", "-L", f"{port}:{node}:{rport}", self.c.host],
                       capture_output=True, timeout=60)
        r = subprocess.run(base + ["-O", "forward", "-L", f"{port}:{node}:{rport}",
                                   self.c.host], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return False
        self._f(port).write_text(f"{node}:{rport}\n")
        return endpoint_ok(port)

    def to_handoff(self, port: int, handoff_path: str, expect_job: str | None = None) -> bool:
        """Point `port` at whatever node the handoff currently names."""
        h = read_handoff(self.c, handoff_path)
        if h is None or not h.matches_job(expect_job):
            return False
        if endpoint_ok(port, tries=1) and \
                self._f(port).is_file() and \
                self._f(port).read_text().strip() == f"{h.node}:{h.port}":
            return True
        return self.point(port, h.node, h.port)

    def drop(self, port: int) -> None:
        if self._f(port).is_file():
            prev = self._f(port).read_text().strip()
            subprocess.run(["ssh", "-n", "-S", str(self.c.sock), "-o", "BatchMode=yes",
                            "-O", "cancel", "-L", f"{port}:{prev}", self.c.host],
                           capture_output=True, timeout=60)
            self._f(port).unlink()


# ===========================================================================
# THE CLUSTERS, FROM THE SITE FILE
# ===========================================================================
# Site-specific values (login host, scratch, allocation, partitions) are not tracked. They
# live in `sites.yaml` next to `config.yaml`, or in the file `RLHEVO_SITES` names, keyed by
# the name `rl.cluster.system` and `serving.system` use; `sites.example.yaml` documents it.
SITES_FILE = Path(os.environ.get("RLHEVO_SITES")
                  or Path(__file__).resolve().parents[1] / "sites.yaml")


def sites() -> dict[str, dict]:
    """Every cluster the site file defines, by name."""
    import yaml                                                # noqa: PLC0415
    if not SITES_FILE.is_file():
        raise RemoteError(f"no site file at {SITES_FILE}; copy sites.example.yaml to "
                          f"sites.yaml and describe the cluster, or set RLHEVO_SITES")
    return yaml.safe_load(SITES_FILE.read_text()) or {}


def get(name: str) -> Cluster:
    known = sites()
    if name not in known:
        raise RemoteError(f"unknown cluster {name!r}; {SITES_FILE} defines {sorted(known)}")
    d = known[name]
    return Cluster(name=name, host=d["host"],
                   sock=Path(d.get("sock") or Path.home() / f".ssh/{name}.sock").expanduser(),
                   scratch=d["scratch"], account=d.get("account", ""),
                   partition=d["partition"], dev_partition=d.get("dev_partition", d["partition"]),
                   arch=d.get("arch", "x86_64"))
