theorem add_comm_example : ∀ (n m : Nat), n + m = m + n := by
  intro n m
  rw [Nat.add_comm]