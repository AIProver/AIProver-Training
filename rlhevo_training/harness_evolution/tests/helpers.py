#!/usr/bin/env python3
"""Shared test fixtures. stdlib `unittest` only -- pytest is not installed on the cluster and
a test suite that cannot run where the experiment runs is not a test suite."""
from __future__ import annotations

import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

HEV = Path(__file__).resolve().parents[1]
if str(HEV) not in sys.path:
    sys.path.insert(0, str(HEV))

from hevo.config import Config, Paths          # noqa: E402
from hevo import memory as M                    # noqa: E402

# A minimal harness that satisfies every static check in validate.py, so a test can vary ONE
# property at a time instead of fighting the whole checklist.
GOOD_HARNESS = '''\
#!/usr/bin/env python3
"""A stub harness good enough for validation tests."""
import argparse
import sys

MODEL = {
    "model_id": "mistralai/Leanstral-1.5-119B-A6B",
    "temperature": 1.0,
    "reasoning_effort": "high",
    "max_turns": 60,
}
TASK = "Read problem.txt and write Work.lean."


def run_problem(api_base: str) -> dict:
    return {"compiles": False}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["agent", "config"])
    ap.add_argument("--api-base", default="")
    ap.add_argument("--max-turns", type=int)
    ap.add_argument("--no-mcp", action="store_true")
    a = ap.parse_args()
    if a.mode == "config":
        # Same shape the real harness prints: two-space indent, key then value, so
        # validate._model_block() can parse it.
        print("upstream : stub")
        print(f"prompt   : {len(TASK)} chars")
        for k, v in MODEL.items():
            print(f"  {k:18s} {v}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def tmp_config(**overrides) -> tuple[Config, Path]:
    """A Config pointed at a throwaway memory root. Returns (config, memory_root)."""
    tmp = Path(tempfile.mkdtemp(prefix="hevo_test_"))
    cfg = Config.load()
    cfg = replace(cfg, paths=replace(cfg.paths, memory_root=tmp), **overrides)
    return cfg, tmp


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def seed_memory(cfg: Config, *, fitness: float = 0.05) -> M.Node:
    """A memory containing only an ACCEPTed seed."""
    seed = M.create_node(cfg, parent=None, round_no=0, slug="seed",
                         harness_text=GOOD_HARNESS)
    M.write_status(seed, status=M.ACCEPT, fitness=fitness, parent_fitness=None,
                   best_at_decision=None, fitness_fingerprint=cfg.fitness_fingerprint,
                   evaluated="300/300")
    return seed


def add_child(cfg: Config, parent_name: str, *, round_no: int, slug: str,
              status: str, fitness: float | None, body: str = "X = 1\n") -> M.Node:
    mem = M.scan(cfg)
    parent = mem.get(parent_name)
    child = M.create_node(cfg, parent=parent, round_no=round_no, slug=slug,
                          harness_text=GOOD_HARNESS + body)
    M.write_status(child, status=status, fitness=fitness, parent_fitness=parent.fitness,
                   best_at_decision=mem.best_fitness(),
                   fitness_fingerprint=cfg.fitness_fingerprint, evaluated="300/300")
    return child
