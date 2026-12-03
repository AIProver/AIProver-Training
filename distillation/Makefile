# Lean environment and Python dependencies for the distillation pipeline.
#   make lean      clone Mathlib v4.23.0 into repos/mathlib4 and fetch its build cache
#   make env       install the Python requirements into the active environment
#   make check     confirm that Mathlib and the Pantograph REPL use the same Lean version

LEAN_TOOLCHAIN := leanprover/lean4:v4.23.0
MATHLIB_TAG    := v4.23.0
MATHLIB_DIR    ?= repos/mathlib4

.PHONY: lean env check
.DEFAULT_GOAL := check

lean:
	command -v elan >/dev/null || \
	  (curl -sSf https://elan.lean-lang.org/elan-init.sh | sh -s -- -y)
	elan default $(LEAN_TOOLCHAIN)
	[ -d $(MATHLIB_DIR) ] || git clone --depth 1 --branch $(MATHLIB_TAG) \
	  https://github.com/leanprover-community/mathlib4 $(MATHLIB_DIR)
	cd $(MATHLIB_DIR) && lake exe cache get
	python scripts/clean_stale_oleans.py $(MATHLIB_DIR)

env:
	python -m pip install -r requirements.txt

check:
	@want=4.23.0; \
	mathlib=$$(sed 's|.*:v||' $(MATHLIB_DIR)/lean-toolchain 2>/dev/null); \
	panto=$$(python -c "import pantograph, pathlib; \
	p = pathlib.Path(pantograph.__file__).parent / 'lean-toolchain'; \
	print(p.read_text().strip().split(':')[-1].lstrip('v') if p.exists() else '')" \
	  2>/dev/null); \
	echo "toolchain=$$want mathlib=$${mathlib:-missing} pantograph=$${panto:-missing}"; \
	[ "$$mathlib" = "$$want" ] && [ "$$panto" = "$$want" ]
