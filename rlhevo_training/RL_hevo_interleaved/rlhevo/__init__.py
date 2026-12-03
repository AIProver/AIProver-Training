"""Interleaved RL and harness evolution.

`DESIGN.md` is the specification; `interleave.py` is the entry point. Nothing is exported
here on purpose: every module needs `config.Config.load` to have run first (it is what binds
`harness_evolution` onto `sys.path`), so a convenience re-export would only make the import
order easier to get wrong.
"""
