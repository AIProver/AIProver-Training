import Lake
open Lake DSL

package «lean_project» where
  leanOptions := #[⟨`autoImplicit, false⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.23.0"

@[default_target]
lean_lib «LeanProject» where
  srcDir := "lib"
