"""Logging: stdout always, metrics.jsonl always.

One run per job (train / eval / test). Every number is appended to the run directory's
metrics.jsonl, so the whole record survives on disk.
"""

import json
import os
from datetime import datetime

_CONSOLE_KEYS = {"loss", "ce", "align", "gap", "erank_nl", "grad_norm", "tokens_per_s", "mfu",
                 "mem_alloc_gb", "compile_rate", "ok_rate", "faithful_rate", "R@1", "MRR"}


class Logger:
    def __init__(self, run_dir, job_type):
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self._fh = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
        self.job_type = job_type

    def log(self, metrics, step=None):
        rec = {"job": self.job_type, "time": datetime.now().isoformat(timespec="seconds"), **metrics}
        if step is not None:
            rec["step"] = step
        self._fh.write(json.dumps(rec, default=str) + "\n")
        self._fh.flush()
        bits = " ".join(f"{k.split('/')[-1]}={v:.4g}" for k, v in metrics.items()
                        if isinstance(v, (int, float)) and k.split("/")[-1] in _CONSOLE_KEYS)
        print(f"[{self.job_type}{'' if step is None else f' {step:>5}'}] {bits}", flush=True)

    def finish(self):
        self._fh.close()


def read_env_file(path):
    """KEY=value lines into os.environ, without overriding what is already set. The sbatch
    scripts source .env; CPU-side scripts run from a login shell get the same via this."""
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    except OSError:
        pass
