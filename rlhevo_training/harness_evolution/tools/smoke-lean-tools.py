#!/usr/bin/env python3
"""Drive the REAL lean-lsp-mcp server over stdio and call EVERY tool it publishes.

This is the test that matters: the agent reaches these tools through exactly this path, so a
tool that answers here is a tool the agent can use, and one that errors here is dead weight in
the prompt. Anything else (importing helpers, poking URLs) tests something the agent never does.
"""
import asyncio, json, os, sys
from pathlib import Path

PROJ = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/USER/hevo_lean/TmpProjDir")
PY_BIN = sys.argv[2] if len(sys.argv) > 2 else "/home/USER/mcp_test/bin/python3"
REL = "SmokeTest.lean"
SRC = """import Mathlib

theorem smoke_add_comm (a b : Nat) : a + b = b + a := by
  sorry
"""
# line/col are 1-indexed in the MCP tools
SORRY_LINE, SORRY_COL, THM_LINE = 4, 3, 3

ARGS = {
  "lean_diagnostic_messages": {"file_path": REL},
  "lean_goal":                {"file_path": REL, "line": SORRY_LINE, "column": SORRY_COL},
  "lean_term_goal":           {"file_path": REL, "line": THM_LINE, "column": 38},
  "lean_hover_info":          {"file_path": REL, "line": THM_LINE, "column": 11},
  "lean_completions":         {"file_path": REL, "line": THM_LINE, "column": 20},
  "lean_declaration_file":    {"file_path": REL, "symbol": "Nat"},
  "lean_references":          {"file_path": REL, "line": THM_LINE, "column": 11},
  "lean_file_outline":        {"file_path": REL},
  "lean_code_actions":        {"file_path": REL, "line": SORRY_LINE, "column": SORRY_COL},
  "lean_run_code":            {"code": "import Mathlib\ntheorem t (a b : Nat) : a + b = b + a := by omega"},
  "lean_multi_attempt":       {"file_path": REL, "line": SORRY_LINE,
                               "snippets": ["omega", "exact Nat.add_comm a b", "ring"]},
  "lean_verify":              {"file_path": REL, "theorem_name": "smoke_add_comm"},
  "lean_minimal_hypotheses":  {"file_path": REL, "theorem_name": "smoke_add_comm"},
  "lean_profile_proof":       {"file_path": REL, "line": THM_LINE, "column": 11},
  "lean_local_search":        {"query": "add_comm", "limit": 5},
  "lean_build":               {},
  "lean_leansearch":          {"query": "commutativity of addition on naturals", "num_results": 3},
  "lean_loogle":              {"query": "Nat.add_comm", "num_results": 3},
  "lean_leanfinder":          {"query": "addition is commutative", "num_results": 3},
  "lean_state_search":        {"file_path": REL, "line": SORRY_LINE, "column": SORRY_COL, "num_results": 3},
  "lean_hammer_premise":      {"file_path": REL, "line": SORRY_LINE, "column": SORRY_COL, "num_results": 8},
  "lean_get_widgets":         {"file_path": REL, "line": SORRY_LINE, "column": SORRY_COL},
  "lean_get_widget_source":   None,   # needs a widget hash from lean_get_widgets
}

async def main():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    (PROJ / REL).write_text(SRC)
    env = dict(os.environ)
    env["PATH"] = "/home/USER/.elan/bin:/home/USER/.local/bin:" + env.get("PATH", "")
    env["LEAN_PROJECT_PATH"] = str(PROJ)
    params = StdioServerParameters(command=PY_BIN, args=["-m", "lean_lsp_mcp"],
                                   env=env, cwd=str(PROJ))
    results = {}
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            published = [t.name for t in (await s.list_tools()).tools]
            print(f"server publishes {len(published)} tools\n")
            for name in published:
                a = ARGS.get(name, None)
                if a is None and name in ARGS:
                    results[name] = ("SKIP", "needs output of another tool"); continue
                if a is None:
                    results[name] = ("SKIP", "no arguments known for this tool"); continue
                try:
                    out = await asyncio.wait_for(s.call_tool(name, a), timeout=300)
                    txt = " ".join(
                        (c.text if getattr(c, "text", None) else str(c)) for c in out.content)
                    bad = out.is_error or txt.lstrip().lower().startswith(("error", "traceback"))
                    results[name] = ("FAIL" if bad else "PASS", txt[:100].replace("\n", " "))
                except Exception as e:
                    results[name] = ("FAIL", f"{type(e).__name__}: {e}"[:100])
                print(f"  {results[name][0]:5s} {name}")
    return results, published

res, published = asyncio.run(main())
print(f"\n{'tool':28s} status  detail")
print("-" * 92)
for k in sorted(res, key=lambda x: (res[x][0] != "FAIL", x)):
    st, d = res[k]
    print(f"  {k:26s} {st:6s} {d}")
nf = sum(1 for v in res.values() if v[0] == "FAIL")
np_ = sum(1 for v in res.values() if v[0] == "PASS")
print(f"\n  {len(res)} of {len(published)} published tools probed: {np_} PASS, {nf} FAIL, "
      f"{len(res)-np_-nf} skipped")
