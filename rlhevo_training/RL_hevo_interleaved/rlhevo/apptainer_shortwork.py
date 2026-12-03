#!/usr/bin/env python3
"""An `apptainer` stand-in that gives the agent a SHORT `/work`, then delegates.

WHY THIS EXISTS
    `runner.py` binds exactly one writable mount, `--bind {ws}:/work:rw --pwd /work`, so inside
    a container the agent reads `/work/problem.txt` and writes `/work/proj/Work.lean`. One read,
    one write, two short paths. That is the whole interface.

    With `rollout.local_execution` there is no container. `harness_evolution/tools/apptainer-local`
    runs the command directly and sets `AGENT_WORK` to the HOST side of the `/work` bind -- the
    real workspace path. `best_harness.py` then correctly states that path in its prompt, because
    stating a path that does not exist is worse. The path is ~125 characters:

        /scratch/PROJECT/USER/w/rlhevo_e00_e00_rl_<8>_<8>_<8>_<10>/rollout1/dataset_mathlib_<Domain>_<6>/

    Leanstral cannot reproduce it. Measured over 24 rollouts of job 957679, 422 of 815 tool calls
    failed, and the failures are all the same thing:

        34 x  bash 'ls /scratchpad/'                    -- a short path it INVENTED
        11 x  read_file /scratchpad/problem.txt
         5 x  bash 'find / -name "problem.txt"'         -- killed at the 300 s timeout
        26 x  read_file <correct root>/<mistyped tag>/...

    23 of 24 rollouts never wrote an answer, not because the model could not do the mathematics
    -- it reasons about the theorem perfectly well once it finds the file -- but because it spent
    its 90 turns looking for its own working directory. Shortening the tag from 149 to 125
    characters was not enough; the problem is the shape of the path, not its exact length.

WHAT IT DOES
    Rewrites `--bind <long ws>:/work[:rw]` to `--bind <short>:/work[:rw]`, where <short> is a
    node-local symlink to the same directory:

        /tmp/rlw/<8 hex of the ws path>   ->   <long ws>

    `apptainer-local` then sets `AGENT_WORK` to the short path, the harness states the short path,
    and the agent can type it. Files written through the symlink land in the real workspace on
    shared scratch, so the reward manager still grades exactly what the agent produced -- the
    symlink changes what the agent is TOLD, not where anything lives.

WHAT IT DOES NOT DO
    It is not isolation. `apptainer-local`'s own docstring is explicit that there is none, and
    this wrapper adds none. It is the minimum that restores the `/work` interface on a machine
    with no usable container; a real per-rollout container is the better answer and this wrapper
    becomes unnecessary the moment one exists.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

SHORT_ROOT = Path(os.environ.get("RLHEVO_SHORT_WORK_ROOT", "/tmp/rlw"))

# The mount point every rollout sees as its workspace. It is the SAME short name in every
# rollout because each one runs in its own mount namespace, so the name is private and cannot
# collide -- which is exactly why a container can afford to call it `/work`.
# `/agent_workspace`, NOT `/tmp/w`.
#
# `/tmp/w` was chosen to be SHORT. Short is not the property that matters -- it has to be
# UNMISTAKABLE. A one-letter directory inside a real, shared, populated /tmp (vibe puts its own
# `/tmp/vibe-scratchpad-<id>` right beside it) reads as an abbreviation of something, and the
# agent guesses what. Measured across 1,023 sessions of job 960143, none of these exist:
#     /tmp/wspace 3,866   /tmp/wdir 993   /tmp/workspace 936   /tmp/rlw 768   /tmp/proj 216
# `read_file failed: File not found` was the single largest error class at 6,142 occurrences.
#
# The premise is also falsified by the arm that works: harness evolution states a
# 139-character absolute path and reaches median 23 turns with 0.9% tool failures. Length was
# never the problem, so the fix is a name with no plausible abbreviation, not a shorter one.
#
# Kept UNDER /tmp rather than at `/` because `bind_short` has a fallback: when `unshare` is
# unavailable it degrades to a symlink (see `_IN_NS` below), and a symlink at the real
# filesystem root needs privileges the rollout does not have. /tmp is always writable, and
# the name is unambiguous wherever it sits.
MOUNTPOINT = Path(os.environ.get("RLHEVO_WORK_MOUNTPOINT", "/tmp/agent_workspace"))
_IN_NS = "RLHEVO_IN_MOUNT_NS"


def _work_bind(argv: list[str]) -> int | None:
    """Index of the `--bind <host>:/work[...]` value, or None."""
    for i, a in enumerate(argv):
        if a == "--bind" and i + 1 < len(argv):
            parts = argv[i + 1].split(":")
            if len(parts) >= 2 and parts[1] == "/work" and Path(parts[0]).is_dir():
                return i + 1
    return None


def bind_short(argv: list[str]) -> list[str]:
    """Bind-mount the workspace at a short REAL path, inside our private namespace.

    A bind mount rather than a symlink because a symlink leaks. Measured, job 958073: with
    `AGENT_WORK` pointed at `/tmp/rlw/<hex>` the agent found and read its problem correctly --
    and then ran `pwd`, which resolves to the physical inode, printed the 125-character path,
    and spent the rest of the episode retyping it. `read_file` failures against mistyped long
    paths were still the single largest error class. There is nothing to resolve through a
    mount, so `pwd` answers with the short path and stays answered.
    """
    out = list(argv)
    i = _work_bind(out)
    if i is None:
        return out
    parts = out[i].split(":")
    host = Path(parts[0])
    try:
        MOUNTPOINT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["mount", "--bind", str(host), str(MOUNTPOINT)], check=True,
                       capture_output=True, timeout=60)
    except Exception as e:                                      # noqa: BLE001
        # Never fail a rollout over a convenience. The long path still works; it is only hard
        # for the model to type, which is a quality problem, not a correctness one.
        print(f"[shortwork] bind mount failed ({type(e).__name__}); using {host}",
              file=sys.stderr, flush=True)
        return out
    out[i] = ":".join([str(MOUNTPOINT)] + parts[1:])
    print(f"[shortwork] /work <- {MOUNTPOINT} (bind of {host})", file=sys.stderr, flush=True)
    return out


def shorten(target: Path) -> Path:
    """A short node-local SYMLINK to `target`. The fallback when no namespace is available.

    Kept because a symlink still helps: the harness states a short path in its prompt, so the
    agent starts in the right place even though `pwd` will later reveal the long one.
    """
    link = SHORT_ROOT / hashlib.sha1(str(target).encode()).hexdigest()[:8]
    try:
        SHORT_ROOT.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if os.readlink(link) == str(target):
                return link
            link.unlink()
        link.symlink_to(target)
    except FileExistsError:
        pass
    except OSError:
        return target
    return link


def rewrite(argv: list[str]) -> list[str]:
    """Symlink fallback: replace the host side of the `/work` bind with a short symlink."""
    out = list(argv)
    i = _work_bind(out)
    if i is None:
        return out
    parts = out[i].split(":")
    host = Path(parts[0])
    short = shorten(host)
    if short != host:
        out[i] = ":".join([str(short)] + parts[1:])
        print(f"[shortwork] /work <- {short} (symlink, {len(str(short))} chars, was "
              f"{len(str(host))})", file=sys.stderr, flush=True)
    return out


def _userns_available() -> bool:
    """Can this host give an unprivileged process a user namespace? Probed with a no-op, since
    `unshare` itself starts and only then fails where the kernel restricts user namespaces
    (Ubuntu's `kernel.apparmor_restrict_unprivileged_userns=1`)."""
    if not shutil.which("unshare"):
        return False
    r = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "true"],
                       capture_output=True)
    if r.returncode != 0:
        print(f"[shortwork] unprivileged user namespaces unavailable "
              f"({r.stderr.decode(errors='replace').strip()[:80]}); falling back to a symlink",
              file=sys.stderr, flush=True)
    return r.returncode == 0


def main() -> int:
    delegate = os.environ.get("RLHEVO_APPTAINER_DELEGATE")
    if not delegate or not Path(delegate).is_file():
        print("[shortwork] RLHEVO_APPTAINER_DELEGATE is unset or missing; cannot delegate",
              file=sys.stderr)
        return 2

    # Enter a private mount namespace and re-exec, so the bind below is visible to this rollout
    # and to nothing else. `--map-root-user` is what makes `mount` permitted without privilege;
    # writes still land as the real uid, because that is what the user namespace maps root to.
    if os.environ.get(_IN_NS) != "1" and _userns_available():
        env = dict(os.environ, **{_IN_NS: "1"})
        try:
            os.execvpe("unshare", ["unshare", "--user", "--map-root-user", "--mount",
                                   sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env)
        except OSError as e:
            print(f"[shortwork] unshare unavailable ({e}); falling back to a symlink",
                  file=sys.stderr, flush=True)

    argv = bind_short(sys.argv[1:]) if os.environ.get(_IN_NS) == "1" else rewrite(sys.argv[1:])
    os.execv(sys.executable, [sys.executable, delegate, *argv])
    return 0                                                    # unreachable


if __name__ == "__main__":
    raise SystemExit(main())
