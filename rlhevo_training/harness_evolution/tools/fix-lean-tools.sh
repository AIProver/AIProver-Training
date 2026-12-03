#!/usr/bin/env bash
# Make all 23 lean-lsp-mcp tools actually work. IDEMPOTENT -- safe to re-run.
#
# WHY THIS EXISTS
#   The solving agent reaches Lean through lean-lsp-mcp. On a host where those tools are
#   advertised but broken, the harness is strictly worse than its prompt claims, and the
#   evolution loop will spend rounds inventing workarounds for an environment defect instead
#   of improving the harness. Measured on this VM before the fix:
#
#       lean_local_search           0 ok / 501 err
#       lean_diagnostic_messages    1 ok / 326 err
#       lean_hover_info/goal/...    0 ok /  34 err
#       lean_run_code             205 ok /   8 err   <- the only tool that worked
#
#   Two independent causes, both fixed here.
#
#   1. leanclient >= 0.12.0 refuses to start against Lean < 4.24 (MIN_LEAN_VERSION). This
#      project pins v4.23.0 because that is the toolchain the grader compiles with, and the
#      two must match or the re-grade is meaningless. The gate is advisory, not a protocol
#      requirement: leanclient itself documents `check_version=False` as the escape hatch, and
#      all 23 tools were smoke-tested green on 4.23. So we relax the constant.
#      NOTE: this edits site-packages. Re-run after any `pip install/upgrade` in the MCP venv.
#
#   2. lean_local_search is a ripgrep wrapper and needs `rg` on PATH. Without it that tool
#      errors on every call -- 501 times in one 300-problem arm.
#
# USAGE
#   tools/fix-lean-tools.sh [MCP_VENV] [BIN_DIR]
#   tools/fix-lean-tools.sh                       # defaults below
# VERIFY
#   tools/smoke-lean-tools.py <BUILT_LEAN_PROJECT> <MCP_VENV>/bin/python3
set -euo pipefail

MCP_VENV=${1:-${AGENT_MCP_HOST:-$HOME/mcp_env}}
BIN_DIR=${2:-$HOME/.local/hevo-bin}
RG_VERSION=${RG_VERSION:-14.1.1}
MIN_WANTED=${MIN_WANTED:-23}          # the minor of the Lean the project pins

echo "== 1. relax leanclient's Lean-version gate =="
CLIENT=$(find "$MCP_VENV" -path '*/leanclient/aio/client.py' -print -quit 2>/dev/null || true)
if [ -z "$CLIENT" ]; then
  echo "   no leanclient/aio/client.py under $MCP_VENV -- is that the MCP venv?" >&2
  exit 1
fi
CUR=$(grep -oE '^MIN_LEAN_VERSION = \(4, [0-9]+\)' "$CLIENT" || true)
if [ -z "$CUR" ]; then
  echo "   no MIN_LEAN_VERSION gate found (older leanclient) -- nothing to do"
elif grep -q "^MIN_LEAN_VERSION = (4, ${MIN_WANTED})" "$CLIENT"; then
  echo "   already relaxed to 4.${MIN_WANTED}"
else
  [ -f "$CLIENT.orig" ] || cp "$CLIENT" "$CLIENT.orig"
  sed -i "s/^MIN_LEAN_VERSION = (4, [0-9]\+)/MIN_LEAN_VERSION = (4, ${MIN_WANTED})/" "$CLIENT"
  echo "   $CUR  ->  MIN_LEAN_VERSION = (4, ${MIN_WANTED})   (backup: $(basename "$CLIENT").orig)"
fi

echo "== 2. ripgrep for lean_local_search =="
mkdir -p "$BIN_DIR"
if [ -x "$BIN_DIR/rg" ]; then
  echo "   already present: $BIN_DIR/rg ($("$BIN_DIR/rg" --version | head -1))"
else
  ARCH=$(uname -m); case "$ARCH" in
    x86_64)  T=x86_64-unknown-linux-musl ;;
    aarch64) T=aarch64-unknown-linux-gnu ;;
    *) echo "   unknown arch $ARCH -- install ripgrep yourself onto PATH" >&2; exit 1 ;;
  esac
  TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
  URL="https://github.com/BurntSushi/ripgrep/releases/download/${RG_VERSION}/ripgrep-${RG_VERSION}-${T}.tar.gz"
  echo "   downloading $URL"
  curl -sSL --max-time 180 "$URL" -o "$TMP/rg.tgz"
  tar xzf "$TMP/rg.tgz" -C "$TMP"
  install -m 0755 "$TMP"/ripgrep-*/rg "$BIN_DIR/rg"
  echo "   installed $BIN_DIR/rg ($("$BIN_DIR/rg" --version | head -1))"
fi
echo
echo "PUT $BIN_DIR FIRST ON PATH for the loop and for the agent's bash:"
echo "    export PATH=$BIN_DIR:\$PATH"
echo "Then verify (expect 22 PASS / 0 FAIL / 1 skip):"
echo "    tools/smoke-lean-tools.py <BUILT_LEAN_PROJECT> $MCP_VENV/bin/python3"
