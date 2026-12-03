#!/usr/bin/env python3
"""Where the evolution phase and the gate find the current policy.

The RL phase does not need this: verl launches its own rollout servers on the training
allocation. The other two phases do -- they run the harness against a plain OpenAI endpoint,
exactly as every other evaluation in this repo does.

    api_base = endpoint(cfg, adapter)     ->  "http://host:port/v1"

TWO BACKENDS, AND THE DEFAULT IS THE ONE THAT MATCHES HOW THIS REPO ALREADY WORKS

  `handoff`   an operator-managed server writes `node=... port=... job=...` to a file, and
              clients poll `/v1/models` rather than assuming readiness. This is exactly what
              `harness_runner/server.sbatch` and `keeper.sh` already do, and reusing it means
              the interleaving inherits a serving setup that has survived multi-day runs
              across SLURM job turnover and tunnel death.

  `slurm`     submit a server for this epoch's adapter, wait for its handoff, and cancel it
              when the phase is done. Fewer moving parts for an unattended run; it also means
              the loop holds a GPU allocation for the whole evolution phase.

THE ADAPTER IS PART OF THE ENDPOINT'S IDENTITY, NOT JUST ITS CONFIGURATION
    A server relaunched from different weights under the same `--served-model-name` is
    invisible to `/v1/models`, and an RL-updated policy is precisely that. So `probe()`
    returns the served ids AND this loop records `policy_id` alongside; harness evolution's
    `rollout.policy_id` is what carries it into the memory root's endpoint baseline, where a
    mid-epoch model change is still the halt it should be.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import Config

HANDOFF_RE = re.compile(r"(\w+)=(\S+)")


class ServingError(RuntimeError):
    pass


class ServingNotScheduled(ServingError):
    """The serving job never LEFT THE QUEUE. Not evidence about the policy or the harness.

    Distinct from `ServingError` so the epoch loop can leave the epoch retryable. A queue that
    is merely busy is not a failed evolution phase, and recording it as the terminal
    `EVOLVE_FAILED` threw away an epoch whose RL phase had already produced a trained adapter.
    """



@dataclass(frozen=True)
class Endpoint:
    api_base: str
    served_models: tuple[str, ...]
    policy_id: str
    job: str | None = None
    # The cluster the job runs on, and the local port forwarded to it. Both None for the
    # `handoff` backend, where an operator owns the server and this loop must not cancel it.
    cluster: str | None = None
    local_port: int | None = None

    def __str__(self) -> str:
        return f"{self.api_base} serving {list(self.served_models)} as {self.policy_id}"


# ===========================================================================
# PROBING
# ===========================================================================
def probe(api_base: str, *, timeout: int = 30) -> list[str]:
    """Ask the server what it is serving. Raises if it does not answer.

    Never skipped. Dispatching a fleet of containers at a dead endpoint produces a workspace
    full of well-formed `result.json` files that all say `compiles: false` -- and `runner.py`
    resumes on the existence of that file, so those false negatives are skipped FOREVER. A
    dead endpoint is strictly worse than a stopped run, which is the lesson `keeper.sh`
    already encodes.
    """
    url = api_base.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:      # noqa: S310
            body = json.loads(r.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as e:
        raise ServingError(f"{api_base} did not answer /models ({type(e).__name__}: {e})") from e
    return sorted({str(m.get("id")) for m in (body.get("data") or []) if m.get("id")})


def wait_until_ready(api_base: str, *, timeout: int = 3600, interval: int = 20) -> list[str]:
    """Poll until the endpoint answers. A 119B model takes minutes to load.

    THEN ASK IT ONE CHAT QUESTION. `/v1/models` answering proves the process is up, not that it can
    serve a conversation: job 1002674 listed its models happily and answered every
    /v1/chat/completions with `400 ... default chat template is no longer allowed`, and harness
    evolution scored a whole round -- every instance `no_answer` -- against a model it never
    reached. A 4xx on the canary is a configuration error and is raised at once, not retried.
    """
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            models = probe(api_base, timeout=30)
        except ServingError as e:
            last = str(e)
            time.sleep(interval)
            continue
        chat_canary(api_base, models[0] if models else "")
        return models
    raise ServingError(f"{api_base} was not ready within {timeout}s; last error: {last}")


def chat_canary(api_base: str, model: str, *, timeout: int = 300) -> None:
    """One tiny chat completion. Raises ServingError if the server cannot hold a conversation."""
    body = json.dumps({"model": model, "max_tokens": 4, "temperature": 0,
                       "messages": [{"role": "user", "content": "Reply with OK."}]}).encode()
    req = urllib.request.Request(f"{api_base.rstrip('/')}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:400]
        raise ServingError(f"{api_base} lists models but REFUSES chat requests "
                           f"(HTTP {e.code}): {detail}") from e
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ServingError(f"{api_base} chat canary failed: {type(e).__name__}: {e}") from e
    if not (out.get("choices") or []):
        raise ServingError(f"{api_base} answered the chat canary with no choices: {str(out)[:300]}")


# ===========================================================================
# THE HANDOFF FILE
# ===========================================================================
def read_handoff(path: Path) -> dict:
    """`node=c123 port=8041 job=456 model=... started=...` -> a dict. The repo's own format."""
    if not Path(path).is_file():
        raise ServingError(f"no server handoff at {path}. Start a server for this epoch's "
                           f"policy, or set `serving.backend: slurm`.")
    return dict(HANDOFF_RE.findall(Path(path).read_text()))


def endpoint_from_handoff(path: Path, *, host_override: str | None = None) -> str:
    d = read_handoff(path)
    host = host_override or d.get("node")
    port = d.get("port")
    if not host or not port:
        raise ServingError(f"the handoff at {path} names no node/port: {d}")
    return f"http://{host}:{port}/v1"


# ===========================================================================
# THE ENTRY POINT
# ===========================================================================
def endpoint(cfg: Config, *, adapter: Path | None, policy_id: str,
             epoch_dir: Path) -> Endpoint:
    """The api_base the evolution phase and the gate should use, once it answers.

    `adapter` is `None` for epoch 0, which serves the base model. That is not a special case
    anywhere else: the base model IS the epoch-0 policy, and `policy_id` names it so the
    memory root records which weights its numbers were measured against.
    """
    serving = (cfg.raw.get("serving") or {})
    backend = str(serving.get("backend", "handoff"))

    if backend == "handoff":
        path = Path(str(serving.get("handoff") or "")).expanduser()
        api_base = str(serving.get("api_base") or "").strip() or endpoint_from_handoff(
            path, host_override=serving.get("host"))
        models = wait_until_ready(api_base,
                                  timeout=int(serving.get("ready_timeout", 3600)))
        _check_adapter(adapter, path if path.is_file() else None, models)
        return Endpoint(api_base=api_base, served_models=tuple(models), policy_id=policy_id)

    if backend == "slurm":
        return _launch(cfg, serving, adapter=adapter, policy_id=policy_id,
                       epoch_dir=epoch_dir)

    raise ServingError(f"unknown serving.backend {backend!r}; use `handoff` or `slurm`")


def _launch(cfg: Config, serving: dict, *, adapter: Path | None, policy_id: str,
            epoch_dir: Path) -> Endpoint:
    """Submit a server for THIS epoch's policy on the cluster, forward a port, wait for it.

    THE DRIVER IS A VM, NOT A LOGIN NODE, AND THAT IS WHY THIS LOOKS LIKE `rl.launch`.
        This used to be `subprocess.run(["sbatch", ...])`. There is no `sbatch` on this host
        (`which sbatch` finds nothing), so the `slurm` backend raised FileNotFoundError the
        moment it was selected -- and nothing selected it, so it was never noticed. Everything
        needed already existed in `remote.py`: `Cluster.sbatch`, `read_handoff`, `Forwards`.

    THREE THINGS THAT MUST BE THE CLUSTER'S, NOT THIS VM'S:
        the SCRIPT path      it is executed there
        the HANDOFF path     it is written there, by the job
        the MODEL path       `policy.serve_path` -- the PER-EXPERT layout, because vLLM's
                             native loader cannot read the fused one the trainer uses
    """
    from . import remote as _remote                    # noqa: PLC0415

    system = str(serving.get("system") or cfg.rl.cluster.get("system"))
    c = _remote.get(system)
    if not c.alive():
        raise ServingError(f"the {c.name} ssh socket is down; `ssh -fNM -S {c.sock} {c.host}`")

    script = str(serving.get("sbatch") or "")
    if not script:
        raise ServingError("serving.backend is `slurm` but serving.sbatch is unset")
    # Resolved against the MIRROR, because the job runs there. A repo-relative path is what
    # config.yaml carries, and `<mirror>/<that>` is where `sync.push` put it -- so the mirror
    # root is asked of `sync`, which owns that name, rather than reconstructed here.
    from . import sync as _sync                        # noqa: PLC0415
    remote_script = (script if script.startswith("/")
                     else f"{_sync.mirror_root(c)}/{script}")
    rc, _ = c.sh(f"test -f {remote_script}", timeout=60)
    if rc != 0:
        raise ServingError(f"serving.sbatch does not exist on {c.name}: {remote_script}. "
                           f"Run a repo sync first.")

    handoff = f"{c.scratch}/rlhevo_serving/{policy_id.replace(':', '_')}.txt"
    c.sh(f"mkdir -p {c.scratch}/rlhevo_serving", timeout=60)

    model = str(cfg.policy.serve_path or cfg.policy.path)
    # THE ADAPTER IS THE FOURTH THING THAT MUST BE THE CLUSTER'S, and the docstring above
    # listed only three. It is written by the RL phase on the cluster, but `rl.collect` reads the
    # PULLED copy, so what arrives here is a VM path -- job 1001995 was submitted with
    # `/home/USER/rlhevo_trivial/.../lora_adapter` on a node where `/home/USER` does not exist.
    # Translated through the same mapping `rl.launch` uses, so the two cannot drift.
    remote_adapter = ""
    if adapter:
        from .rl import cluster_run_path                 # noqa: PLC0415
        remote_adapter = cluster_run_path(c, cfg.paths.run_root, adapter)
        # PROVE IT EXISTS BEFORE PAYING FOR A QUEUE. One ssh call now, against a reservation
        # that waited hours and would then die in its first second on the script's own guard.
        rc, _ = c.sh(f"test -f {remote_adapter}/adapter_model.safetensors", timeout=60)
        if rc != 0:
            raise ServingError(
                f"the adapter is not on {c.name} at {remote_adapter} (translated from "
                f"{adapter}). Serving it would answer with the BASE model under this epoch's "
                f"name. Check that the RL phase's export ran and that the run root is mirrored.")
    # `None` (epoch 0) becomes the empty string the script expects.
    args = f"{model} {remote_adapter} {handoff} {cfg.policy.model_id}"
    # `serving.gpus` is for the one-node generic script: it requests that many GPUs and uses
    # them as tensor parallelism. A script with its own layout (the original ClusterA one)
    # leaves it unset.
    gpus = serving.get("gpus")
    extra = (f"--partition={serving.get('partition') or c.partition} "
             f"--account={serving.get('account') or c.account} "
             f"--time={serving.get('time_limit', '24:00:00')} "
             + (f"--gpus-per-node={gpus} " if gpus else "") +
             # THE LAUNCHER TELLS THE SCRIPT WHERE THE PACKAGE IS, exactly as `rl.launch` does.
             # Left to derive it from `$0`, the script finds SLURM's spool copy, where its env
             # file does not exist -- which killed serving job 1001996 in 6 seconds.
             f"--export=ALL,RLHEVO_PKG_DIR={c.scratch}/rlhevo,"
             f"TOOL_CALL_PARSER={cfg.policy.tool_parser},"
             f"REASONING_PARSER={cfg.policy.reasoning_parser},"
             f"MAX_MODEL_LEN={serving.get('max_model_len', '')}"
             + (f",TP={gpus}" if gpus else ""))
    # ADOPT BEFORE SUBMITTING, exactly as `rl.launch` does. A driver restart -- a dropped session,
    # a code fix, a timeout -- leaves the reservation it was waiting on still queued and still
    # holding its place. Submitting another sends it to the back of a queue measured in hours,
    # and on a partition that allows one running job per user the orphan then blocks the new one
    # outright. The id is recorded beside the epoch and re-adopted while SLURM calls it live.
    job_file = Path(epoch_dir) / "serving_job.txt"
    job = None
    if job_file.is_file():
        prev = job_file.read_text().split()
        if len(prev) == 2 and prev[0] == c.name and c.state(prev[1]) in _remote.ADOPTABLE:
            job = prev[1]
            print(f"[serving] adopting {c.name} job {job}, already {c.state(job)}", flush=True)
    if job is None:
        # CLEAR A STALE HANDOFF ONLY WHEN SUBMITTING. Deleting it before the adoption check (as
        # this did) erased the ADOPTED server's handoff too, so a restarted driver would wait on a
        # file its live server had already written and would never write again.
        c.sh(f"rm -f {handoff}", timeout=60)
        job = c.sbatch(remote_script, args=args, extra=extra)
        job_file.parent.mkdir(parents=True, exist_ok=True)
        job_file.write_text(f"{c.name} {job}\n")
        print(f"[serving] {c.name} job {job}: {model}"
              f"{' + ' + remote_adapter if adapter else ' (base)'}", flush=True)

    port = int(serving.get("local_port") or _api_port(serving) or 18052)
    fw = _remote.Forwards(c, Path.home() / ".rlhevo_forwards")
    # TWO CLOCKS, NOT ONE. `ready_timeout` used to start at SUBMISSION, so time spent PENDING
    # counted as the server failing to answer: job 1001996 sat in the gh-dev queue for the whole
    # 5400 s, never started, and the loop recorded a terminal EVOLVE_FAILED on an epoch that had
    # already trained an adapter. On a congested partition that is not an edge case, it is every
    # run. So queue time is bounded by its own, much longer `queue_timeout`, and `ready_timeout`
    # starts only once SLURM reports the job RUNNING -- which is the time it actually measures.
    ready_timeout = int(serving.get("ready_timeout", 5400))
    queue_deadline = time.time() + int(serving.get("queue_timeout", 172800))
    deadline = None
    while True:
        st = c.state(job)
        if st == "RUNNING" and deadline is None:
            deadline = time.time() + ready_timeout
            print(f"[serving] job {job} is RUNNING; allowing {ready_timeout}s to answer",
                  flush=True)
        if deadline is None and time.time() > queue_deadline:
            c.scancel(job)
            raise ServingNotScheduled(
                f"the serving job {job} was still {st} after "
                f"{serving.get('queue_timeout', 172800)}s in the queue; cancelled")
        if deadline is not None and time.time() > deadline:
            c.scancel(job)
            raise ServingError(f"the serving job {job} was RUNNING for {ready_timeout}s and "
                               f"never answered; cancelled")
        # POINT THE FORWARD FIRST, then probe. `to_handoff` refuses a handoff whose jobid is
        # not ours, which is what keeps a PREVIOUS epoch's still-running server from answering
        # -- the failure that produces a completely plausible number for the wrong weights.
        if fw.to_handoff(port, handoff, expect_job=job):
            api_base = f"http://localhost:{port}/v1"
            remaining = (deadline - time.time()) if deadline is not None else ready_timeout
            models = wait_until_ready(api_base, timeout=max(60, int(remaining)))
            _check_served_adapter(c, handoff, adapter, remote_adapter, models)
            return Endpoint(api_base=api_base, served_models=tuple(models),
                            policy_id=policy_id, job=job, cluster=c.name, local_port=port)
        if st not in _remote.LIVE:
            rc, out = c.sh(f"tail -40 {c.scratch}/joblogs/rlhevo_serve_{job}.out 2>/dev/null",
                           timeout=60)
            raise ServingError(f"the serving job {job} is {st} without a usable handoff.\n"
                               f"{out[:2000]}")
        time.sleep(20)


def _check_adapter(adapter: Path | None, handoff: Path | None, models: list[str]) -> None:
    """Assert the endpoint is serving THIS epoch's policy, not the one before it.

    This is the check worth having, because the failure it guards against is silent and
    directional: evaluating the previous policy while every record says the new one produces a
    completely plausible number, and it is wrong the same way every epoch, so the run's
    conclusion ("interleaving does not help") would look like a finding.

    The verdict comes from the HANDOFF's `adapter=` field, not from `/v1/models`. vLLM's model
    names depend on how the server was launched -- an adapter may be a named LoRA module, or
    merged into the base weights under the base name -- and inferring the weights from the
    name is guesswork. The handoff is written by the process that loaded them.
    """
    if adapter is None:
        return                      # epoch 0: the base model IS the policy

    # AN ADAPTER WITH NOTHING TO VERIFY IT AGAINST IS THE FAILURE THIS FUNCTION EXISTS FOR.
    #     Setting `serving.api_base` bypasses the handoff, which is the right escape hatch for
    #     a tunnelled port -- but it also removes the only record of WHICH WEIGHTS the server
    #     loaded. With an adapter in play that turns this check into a no-op, and the run would
    #     evaluate the previous policy while every record named the new one: plausible numbers,
    #     wrong the same way every epoch, and the conclusion would read as a finding.
    #
    #     So a static `api_base` is permitted only while the policy is the base model. Once
    #     there is an adapter, either the server must publish a handoff naming it, or
    #     `serving.backend: slurm` must launch a server for this epoch's adapter.
    if handoff is None or not Path(handoff).is_file():
        raise ServingError(
            f"policy has an adapter ({adapter}) but the endpoint publishes no handoff, so the "
            f"weights it is serving cannot be verified. Either point `serving.handoff` at a "
            f"server that records `adapter=`, or set `serving.backend: slurm` to launch one "
            f"for this epoch. Refusing to score a policy that might be the previous one.")
    served = read_handoff(handoff).get("adapter", "")
    if served in ("", "none"):
        raise ServingError(
            f"epoch expects the adapter {adapter}, but the server at {handoff} reports "
            f"`adapter=none` -- it is serving the BASE model. Every number this phase "
            f"produces would describe the wrong weights. Restart the server for this epoch's "
            f"adapter.")
    if Path(served).resolve() != Path(adapter).resolve():
        raise ServingError(
            f"epoch expects the adapter {adapter}, but the server at {handoff} is serving "
            f"{served}. This is a DIFFERENT policy; the phase is refusing to start.")
    print(f"[serving] endpoint confirms adapter {served}; advertises {models}", flush=True)


def _check_served_adapter(c, handoff: str, adapter: Path | None, remote_adapter: str,
                          models: list[str]) -> None:
    """`_check_adapter` for a server launched on the cluster: the handoff is a REMOTE file.

    `to_handoff(..., expect_job=job)` has already established that the handoff belongs to THIS
    job. What is left is WHICH WEIGHTS it loaded: the serve script writes the adapter argument it
    was given (`adapter=`), before any repacking for vLLM, so it must equal the cluster path this
    epoch submitted. Restored after 8abf6861a deleted `_check_adapter` and left both call sites
    pointing at nothing -- the first adapter-serving epoch died with a NameError.
    """
    if adapter is None:
        return
    rc, out = c.sh(f"cat {handoff}", timeout=60)
    m = re.search(r"(?:^|\s)adapter=(\S+)", out or "")
    served = m.group(1) if (rc == 0 and m) else ""
    if served in ("", "none"):
        raise ServingError(f"epoch expects the adapter {remote_adapter}, but {handoff} reports "
                           f"`adapter={served or '?'}` -- the server may be the BASE model. "
                           f"Refusing to score it.")
    if served.rstrip("/") != remote_adapter.rstrip("/"):
        raise ServingError(f"epoch expects the adapter {remote_adapter}, but {handoff} is "
                           f"serving {served}. This is a DIFFERENT policy; refusing to start.")
    print(f"[serving] endpoint confirms adapter {served}; advertises {models}", flush=True)


def _api_port(serving: dict) -> int | None:
    """The port out of `serving.api_base`, so one setting does not have to be repeated."""
    m = re.search(r":(\d+)", str(serving.get("api_base") or ""))
    return int(m.group(1)) if m else None


def release(ep: Endpoint) -> None:
    """Give the allocation back, if this loop is the one holding it.

    `ep.job` is set ONLY by `_launch`, so the `handoff` backend -- where an operator owns the
    server and other runs may be using it -- falls through here untouched. And the scancel goes
    over ssh: there is no `scancel` on this VM either.
    """
    if not ep.job or not ep.cluster:
        return
    from . import remote as _remote                    # noqa: PLC0415
    c = _remote.get(ep.cluster)
    if ep.local_port:
        try:
            _remote.Forwards(c, Path.home() / ".rlhevo_forwards").drop(ep.local_port)
        except Exception:                              # noqa: BLE001 -- a stale forward is
            pass                                       # not a reason to keep the allocation
    c.sh(f"scancel {ep.job}", timeout=60)
