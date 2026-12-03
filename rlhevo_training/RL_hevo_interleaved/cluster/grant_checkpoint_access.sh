#!/bin/bash
# Grant ONE named user read access to named trees under /work/PROJECT/USER, and nothing else.
#
#   bash cluster/grant_checkpoint_access.sh <hpc-username> [path ...]
#
# With no path, defaults to the canonical checkpoint.
#
# WHY ACLs AND NOT chmod. `/work/PROJECT/USER` is drwx------, so the path is unreadable to
# anyone else -- which makes the path quoted in train_sam/FOR_RL_HANDOFF.md useless to the
# person it is written for. Opening it with `chmod o+rx` would expose the ENTIRE work
# directory to every user on the cluster. An ACL grants exactly one user, exactly one
# directory.
#
# The `x`-only grant on the ancestors is deliberate: it permits TRAVERSAL without permitting
# LISTING, so the grantee can reach the target by its full path and cannot enumerate
# anything else on the way down.
#
# WHY THE WHOLE ANCESTOR CHAIN. An earlier version granted `x` on `dirname $TARGET` only.
# For a target one level down that is the same thing; for
# `/work/PROJECT/USER/clustera/autoformalization-lean/TmpProjDir` it grants `x` on
# `autoformalization-lean` and leaves `clustera` at `drwx--x---` with no entry for the
# grantee -- so every ACL below it verifies fine and the grantee still gets EACCES on the
# first path component they cannot traverse. Walk the chain up to $STOP_ROOT.
#
# Reverse it with:  setfacl -x u:<user> <ancestor>   and   setfacl -R -x u:<user> <target>
set -uo pipefail

STOP_ROOT=/work/PROJECT/USER

USER_TO_GRANT=${1:?usage: grant_checkpoint_access.sh <hpc-username> [path ...]}
shift
TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=(/work/PROJECT/USER/leanstral_hf_unpacked)

id "$USER_TO_GRANT" >/dev/null 2>&1 || {
  echo "FATAL: no such user on this machine: $USER_TO_GRANT"
  echo "       An ACL for a non-existent name is silently useless, so this stops here."
  exit 2; }

echo "[acl] granting $USER_TO_GRANT"

for TARGET in "${TARGETS[@]}"; do
  [ -e "$TARGET" ] || { echo "FATAL: no such path: $TARGET"; exit 2; }
  case "$TARGET" in
    "$STOP_ROOT"/*) ;;
    *) echo "FATAL: $TARGET is not under $STOP_ROOT"; exit 2;;
  esac

  # Every ancestor from $STOP_ROOT down to (not including) the target needs traverse.
  ANCESTORS=()
  d=$(dirname "$TARGET")
  while [ "$d" != "$STOP_ROOT" ] && [ "$d" != "/" ]; do
    ANCESTORS=("$d" "${ANCESTORS[@]}")
    d=$(dirname "$d")
  done
  ANCESTORS=("$STOP_ROOT" "${ANCESTORS[@]}")

  for a in "${ANCESTORS[@]}"; do
    echo "[acl]   traverse (no listing) : $a"
    setfacl -m "u:${USER_TO_GRANT}:x" "$a" || exit 1
  done

  echo "[acl]   read (recursive)      : $TARGET"
  setfacl -R -m "u:${USER_TO_GRANT}:rX" "$TARGET" || exit 1
  # New files inherit the grant, so a later rebuild does not silently revoke it.
  # Only directories can carry a default ACL -- `setfacl -R -d` would spray
  # "Only directories can have default ACLs" for all 71k files and mask a real error.
  find "$TARGET" -type d -print0 | xargs -0 -r setfacl -d -m "u:${USER_TO_GRANT}:rX" || true

  echo "[acl] === verifying $TARGET ==="
  for a in "${ANCESTORS[@]}"; do
    getfacl -p "$a" 2>/dev/null | grep -qE "^user:${USER_TO_GRANT}:" \
      && echo "  ancestor OK (traverse only): $a" \
      || { echo "  FAIL: no ACL on ancestor $a"; exit 1; }
  done
  getfacl -p "$TARGET" 2>/dev/null | grep -qE "^user:${USER_TO_GRANT}:" \
    && echo "  target root OK" || { echo "  FAIL: target ACL missing"; exit 1; }
  # A recursive grant that stopped early is the failure mode worth naming, so sample deep.
  MISSING=$(find "$TARGET" \( -type f -o -type d \) -print0 \
    | xargs -0 getfacl -p 2>/dev/null \
    | awk -v u="user:${USER_TO_GRANT}:" '
        /^# file:/ {if (f && !ok) n++; f=$3; ok=0}
        index($0,u)==1 {ok=1}
        END {if (f && !ok) n++; print n+0}')
  [ "$MISSING" = "0" ] \
    && echo "  all $(find "$TARGET" | wc -l) entries carry the grant" \
    || { echo "  FAIL: $MISSING entries under $TARGET have no grant"; exit 1; }
done

echo "[acl] $USER_TO_GRANT can now read the listed trees and nothing else under $STOP_ROOT"
