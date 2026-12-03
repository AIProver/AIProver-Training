# Frozen host environments

`pip freeze` of the venvs the AGENT HARNESS runs as host processes, captured from ClusterB
on 2026-08-29. They exist so the same environment can be REBUILT on another architecture
rather than copied: ClusterA is aarch64 and ClusterB is x86_64, and a venv holds compiled
wheels, so `rsync` produces something that imports and then segfaults.

| | |
|---|---|
| `vibe_env` | the agent runtime the harness drives |
| `mcp_env`  | lean-lsp-mcp and its transport |

`lean_env` is deliberately NOT frozen here. On a compute node the semantic grader runs as a
subprocess of the trainer, INSIDE the container, so its dependency is `lean_interact` in
`$VERLENV` (see `cluster/install_reward_deps.slurm`) rather than a host venv.

Pins are exact. A rebuild that silently resolves different versions is a different harness,
and the whole point of `harness_evolution` is that the harness is the variable under study.
Where a pin cannot be satisfied on aarch64, the build job reports it rather than relaxing it.
