# Contributions

The first contribution is a single verifier-based reward that serves two learners at once. The
reward orders type-correctness, completeness, semantic equivalence by BEq+, and length fidelity
into one ladder, so that reinforcement learning receives a graded scalar even within groups
whose rollouts all fail, whereas HarnessEvolve receives the textual certificate of the same
evaluation as feedback for its mutations.

The second contribution is HarnessEvolve, an evolutionary search over harness control flow
whose memory keeps rejected harnesses as negative evidence, in analogy with clause learning in
SAT solvers, and whose parent selection measures the gap to the best fitness in standard errors
of the evaluation noise.

The third contribution is the co-evolution of model and harness, in which each round of
Agentic RLSF is followed by a round of HarnessEvolve that re-tailors the harness to the updated
model, with a held-out gate that rolls back rounds without improvement.

The fourth contribution is the Semantic Alignment Model, which adds a symmetric contrastive
term between the natural-language and formal views of a theorem to the language-modeling loss,
and thereby aligns the two representations, which supervised fine-tuning alone does not.

The fifth contribution is LoCoBench, 58,913 research-level instances with a validation split
drawn from Mizar articles disjoint from the training split and from a bounded-arithmetic
textbook outside every formal library, together with 16,570 Mathlib and 6,799 Mizar synthetic
traces verified by Lean.
