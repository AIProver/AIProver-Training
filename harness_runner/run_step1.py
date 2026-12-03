#!/usr/bin/env python3
"""Step 1 of `evaluation` for an ARBITRARY harness: attach to a vLLM server, roll out
over a dataset, and (optionally) emit the pipeline's `*_output.jsonl`.

WHAT THIS IS FOR
    `evaluation/step1_run_inference.sh` serves a raw model: one prompt, K samples, no
    agent loop. A harness is a different animal -- an agent with tools, one container per
    problem, one answer per run -- but it has to enter the SAME pipeline at the SAME door, or
    its number is comparable to nothing. This is that door, for any harness file.

    It deliberately does NOT reimplement `runner.py`. Everything hard about rolling out 771
    problems -- atomic workspace claims, resume keyed on `result.json`, MANIFEST drift refusal,
    stale-claim reclamation, the worker pool -- lives there and is used verbatim. This script
    is the environment and the bookkeeping around it: resolve the mounts, wire the apptainer
    shim when there is no apptainer, probe the endpoint before spending anything, stage the
    harness so the agent cannot read its neighbours, then hand off.

WHY THE HARNESS IS STAGED
    `runner.container_argv` mounts `--harness`'s PARENT DIRECTORY as `/scripts:ro`, and the
    solving agent has `bash`. Pointed at a harness sitting in a results tree, all 771
    containers would get read access to whatever else is in that directory. So the harness is
    copied into a directory holding exactly one file. It also closes a second door: a stray
    `.py` beside the harness would otherwise be importable inside the container as a sibling
    module.

WHY THE ENDPOINT IS PROBED FIRST
    771 containers each starting a Lean LSP and failing to connect produces nothing but a
    burnt allocation, and -- worse -- the harness still writes a well-formed `result.json` with
    `compiles=False`, which resume then skips forever. A dead endpoint must stop the run, not
    silently become 771 false negatives.

ONE ANSWER PER RUN
    `--rollouts 1` (pass@1) is the default because a harness emits one answer. The raw-model
    baselines draw K=4 from a single prompt; a harness's pass@4 is four INDEPENDENT harness
    runs, which costs 4x and is not the same procedure. Compare against the model's pass@1.

USAGE
    # rollouts only
    python3 run_step1.py --harness <harness.py> --api-base http://localhost:18051/v1 \\
        --tag mytag --out-dir <DIR> --env-yaml ../harness_evolution/config.yaml

    # rollouts, then convert straight into the pipeline's step1 format
    python3 run_step1.py --harness <harness.py> --api-base ... --tag ... --out-dir <DIR> \\
        --env-yaml ... --to-eval --model-name Leanstral-1-5-119B-A6B --method-tag harnessInit \\
        --eval-dataset-dir ../../data/locobench/val

EXIT CODES
    0  every problem finished
    3  finished with outstanding problems -- re-run the SAME --tag to resume
    2  refused to start (bad mounts, dead endpoint, missing harness)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[0]
RUNNER = HERE / "runner.py"
TO_EVAL = HERE / "to_eval.py"
DEFAULT_DATASET = REPO / "ablations/common/dataset/devset771.jsonl"

# The mount/environment contract of `lean_harness.py` and the graders. Both read these at
# MODULE IMPORT time, and their defaults are the CONTAINER paths (/mathlib, /elan), which do
# not exist on a host -- so an unset value does not fall back to something harmless, it makes
# the authoritative re-grade raise after the whole arm has been spent.
CLUSTER_KEYS = (
    "AGENT_SIF",            # the apptainer image; unused when a shim answers for apptainer
    "AGENT_MATHLIB_HOST",   # a BUILT Mathlib project, mounted read-only at /mathlib
    "AGENT_ELAN_HOST",      # the elan install carrying the pinned toolchain, at /elan
    "AGENT_VIBE_HOST",      # the mistral-vibe venv, at /vibe
    "AGENT_MCP_HOST",       # the lean-lsp-mcp venv, at /mcp
    "AGENT_WS_ROOT",        # where runner.py builds its per-problem workspaces
    "AGENT_MATHLIB",        # the HOST's Mathlib, for the authoritative re-grade
    "AGENT_ELAN",           # the HOST's elan, likewise
    "BEQ_MATHLIB_ROOT",     # the semantic grader's REPL project, if different
)

# Mounts that must exist as directories before a single container is started. AGENT_SIF is
# excluded: it is a file, and irrelevant under the shim.
MUST_BE_DIR = ("AGENT_MATHLIB_HOST", "AGENT_ELAN_HOST", "AGENT_VIBE_HOST", "AGENT_MCP_HOST",
               "AGENT_MATHLIB", "AGENT_ELAN")


def load_env_yaml(path: Path) -> dict[str, str]:
    """Read a harness_evolution-style `cluster: env:` mapping.

    The values already live there for whatever machine this is; duplicating them into a second
    file is how two sources of truth start disagreeing about where Mathlib is.
    """
    try:
        import yaml
    except ImportError:
        sys.exit("--env-yaml needs PyYAML (pip install pyyaml), or pass -e KEY=VAL instead")
    try:
        doc = yaml.safe_load(path.read_text()) or {}
    except OSError as e:
        sys.exit(f"--env-yaml: {e}")
    env = ((doc.get("cluster") or {}).get("env") or {})
    if not isinstance(env, dict):
        sys.exit(f"--env-yaml: {path} has no `cluster.env` mapping")
    # Empty means "keep the harness's own default", exactly as it does for the evolution loop.
    return {k: str(v) for k, v in env.items() if str(v or "").strip()}


def probe(api_base: str, timeout: int = 30) -> list[str]:
    """GET /v1/models. Returns the served model ids, or exits."""
    url = api_base.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = json.loads(r.read().decode())
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as e:
        sys.exit(f"endpoint did not answer {url}: {e}\n"
                 f"  Nothing was dispatched. A dead endpoint would otherwise become a whole "
                 f"dataset of well-formed false negatives that resume skips forever.")
    ids = [m.get("id", "?") for m in (body.get("data") or [])]
    if not ids:
        sys.exit(f"{url} answered but served no model: {body}")
    return ids


def stage_harness(harness: Path, into: Path) -> Path:
    """Copy the harness into a directory containing EXACTLY that one file."""
    if into.exists():
        for p in into.iterdir():
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
    into.mkdir(parents=True, exist_ok=True)
    target = into / "harness.py"
    target.write_text(harness.read_text(errors="replace"), encoding="utf-8")
    extra = sorted(p.name for p in into.iterdir() if p.name != "harness.py")
    if extra:
        sys.exit(f"staging directory {into} is not clean: {extra}")
    return target


def wire_shim(shim: Path, bindir: Path) -> None:
    """Put a directory holding `apptainer -> shim` first on PATH.

    `runner.container_argv` hard-requires `apptainer` on PATH. On a host without it the shim
    translates the `apptainer exec` command line into a direct local execution, so `runner.py`
    runs unmodified. There is NO ISOLATION on that path -- see the shim's own docstring.
    """
    if not shim.is_file():
        sys.exit(f"--apptainer-shim: no such file: {shim}")
    bindir.mkdir(parents=True, exist_ok=True)
    link = bindir / "apptainer"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(shim.resolve())
    os.environ["PATH"] = f"{bindir}{os.pathsep}" + os.environ.get("PATH", "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", type=Path, required=True, help="the harness file to run")
    ap.add_argument("--api-base", default=os.environ.get("API_BASE", ""),
                    help="the vLLM endpoint, e.g. http://localhost:18051/v1")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                    help=f"default: {DEFAULT_DATASET.relative_to(REPO)} (the 771 val rows)")
    ap.add_argument("--tag", required=True,
                    help="workspace namespace; resume is keyed purely on this, so REUSE it to "
                         "continue a run and CHANGE it to start a fresh one")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="where the combined rollout jsonl and the staged harness go")
    ap.add_argument("--rollouts", type=int, default=1, help="K (default 1: one answer per run)")
    ap.add_argument("--workers", type=int, default=24,
                    help="each run holds a Lean LSP (~1.5-4 GB), so memory caps this")
    ap.add_argument("--timeout", type=int, default=2700, help="per-problem seconds")
    ap.add_argument("--limit", type=int, help="first N problems only, for a smoke run")
    ap.add_argument("--no-mcp", action="store_true", help="ablate the LSP tools")
    ap.add_argument("--order", choices=["pass", "instance"], default="pass",
                    help="runner.py --order: 'instance' finishes a problem's K rollouts "
                         "together and retries no-result rollouts within the pass")
    ap.add_argument("--retries", type=int, help="runner.py --retries (with --order instance)")
    ap.add_argument("--reverse", action="store_true",
                    help="runner.py --reverse (with --order instance): start from the end")
    ap.add_argument("--max-turns", type=int,
                    help="NOT passed by default: the turn budget belongs to the harness")
    ap.add_argument("--env-yaml", type=Path,
                    help="a harness_evolution config.yaml to take `cluster.env` from")
    ap.add_argument("-e", "--env", action="append", default=[], metavar="KEY=VAL",
                    help="explicit mount override; wins over --env-yaml")
    ap.add_argument("--apptainer-shim", type=Path,
                    help="run locally via this shim when apptainer is absent, e.g. "
                         "../harness_evolution/tools/apptainer-local")
    ap.add_argument("--combine-only", action="store_true",
                    help="skip rollouts, just rebuild the combined jsonl from finished work")
    # --- optional step1-format conversion -------------------------------------------------
    ap.add_argument("--to-eval", action="store_true",
                    help="after rollouts, run to_eval.py to emit *_output.jsonl")
    ap.add_argument("--model-name", help="SAFE_MODEL_NAME, for --to-eval")
    ap.add_argument("--method-tag", help="METHOD_TAG, for --to-eval")
    ap.add_argument("--eval-dataset-dir", type=Path,
                    help="the directory step2a will glob, for --to-eval")
    ap.add_argument("--eval-out-dir", type=Path,
                    help="EVAL_DIR for --to-eval (default: --out-dir)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="let to_eval.py write an incomplete condition")
    a = ap.parse_args()

    if not a.harness.is_file():
        sys.exit(f"no harness file: {a.harness}")
    if not a.dataset.is_file():
        sys.exit(f"no dataset: {a.dataset}")
    if not RUNNER.is_file():
        sys.exit(f"runner.py is missing: {RUNNER}")
    if a.to_eval and not (a.model_name and a.method_tag and a.eval_dataset_dir):
        sys.exit("--to-eval needs --model-name, --method-tag and --eval-dataset-dir")
    if not a.combine_only and not a.api_base:
        sys.exit("--api-base is required (or set API_BASE)")

    # ---- environment -------------------------------------------------------------------
    resolved: dict[str, str] = {}
    if a.env_yaml:
        resolved.update(load_env_yaml(a.env_yaml))
    for item in a.env:
        if "=" not in item:
            sys.exit(f"-e expects KEY=VAL, got {item!r}")
        k, v = item.split("=", 1)
        resolved[k.strip()] = v.strip()
    unknown = sorted(set(resolved) - set(CLUSTER_KEYS))
    if unknown:
        print(f"[step1] note: passing through non-standard keys {unknown}")
    for k, v in resolved.items():
        os.environ[k] = v

    bad = [f"{k}={os.environ[k]}" for k in MUST_BE_DIR
           if os.environ.get(k) and not Path(os.environ[k]).is_dir()]
    if bad:
        sys.exit("these mounts are set but are not directories:\n  " + "\n  ".join(bad))

    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.apptainer_shim:
        wire_shim(a.apptainer_shim, a.out_dir / ".bin")
    if not shutil.which("apptainer"):
        sys.exit("apptainer is not on PATH and no --apptainer-shim was given.\n"
                 "  On a cluster: module load hpc-apptainer/1.4.1 (note that `module` is "
                 "unavailable in a non-login shell unless the profile is sourced).\n"
                 "  On a bare host: --apptainer-shim <repo>/rlhevo_training/harness_evolution/"
                 "tools/apptainer-local  (NO ISOLATION -- read its docstring first).")
    shim_active = a.apptainer_shim is not None

    # ---- report, then go ---------------------------------------------------------------
    n_rows = sum(1 for ln in a.dataset.open() if ln.strip())
    staged = stage_harness(a.harness, a.out_dir / f"{a.tag}_scripts")
    combined = a.out_dir / f"{a.tag}_all_rollouts.jsonl"

    print(f"[step1] harness   : {a.harness}")
    print(f"[step1] staged to : {staged}")
    print(f"[step1] dataset   : {a.dataset}  ({n_rows} rows"
          f"{f', limited to {a.limit}' if a.limit else ''})")
    print(f"[step1] tag       : {a.tag}   (resume is keyed on this)")
    print(f"[step1] rollouts  : K={a.rollouts}   workers={a.workers}   "
          f"timeout={a.timeout}s/problem")
    print(f"[step1] combined  : {combined}")
    print(f"[step1] apptainer : {shutil.which('apptainer')}"
          f"{'   [LOCAL SHIM -- NO ISOLATION]' if shim_active else ''}")
    for k in CLUSTER_KEYS:
        if os.environ.get(k):
            print(f"[step1]   {k:<20} {os.environ[k]}")
    if not a.combine_only:
        ids = probe(a.api_base)
        print(f"[step1] endpoint  : {a.api_base}  serving {ids}")

    cmd = [sys.executable, str(RUNNER), "combine" if a.combine_only else "dataset",
           "--dataset", str(a.dataset),
           "--tag", a.tag,
           "--harness", str(staged),
           "--rollouts", str(a.rollouts),
           "--results", str(combined)]
    if not a.combine_only:
        cmd += ["--api-base", a.api_base,
                "--workers", str(a.workers),
                "--timeout", str(a.timeout),
                "--order", a.order]
        if a.retries is not None:
            cmd += ["--retries", str(a.retries)]
        if a.reverse:
            cmd += ["--reverse"]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    if a.no_mcp:
        cmd += ["--no-mcp"]
    if a.max_turns:
        cmd += ["--max-turns", str(a.max_turns)]

    print(f"[step1] exec: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, env=os.environ.copy())
    mins = (time.time() - t0) / 60
    print(f"[step1] runner rc={rc} in {mins:.1f} min", flush=True)
    if rc not in (0, 3):
        return rc

    if a.to_eval:
        eval_out = a.eval_out_dir or a.out_dir
        conv = [sys.executable, str(TO_EVAL),
                "--rollouts", str(combined),
                "--dataset-dir", str(a.eval_dataset_dir),
                "--out-dir", str(eval_out),
                "--model-name", a.model_name,
                "--method-tag", a.method_tag,
                "--rollout-count", str(a.rollouts)]
        if a.allow_partial:
            conv += ["--allow-partial"]
        print(f"[step1] exec: {' '.join(conv)}", flush=True)
        crc = subprocess.call(conv)
        if crc:
            # rc 3 already says "resume me"; a conversion refusal must not look like success.
            return crc or rc
    if rc == 3:
        print(f"[step1] OUTSTANDING problems remain -- re-run with the SAME --tag {a.tag} "
              f"to resume.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
