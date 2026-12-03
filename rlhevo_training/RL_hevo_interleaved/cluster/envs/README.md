# Frozen host environments

`pip freeze` of the environments the agent harness runs as host processes, captured on an
x86_64 host. They exist so the same environment can be rebuilt on another architecture rather
than copied, since a venv holds compiled wheels. `./setup.sh train` builds both into `envs/`.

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
