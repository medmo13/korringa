/-!
# KorringaProofs.Algebra

Minimal, self-contained non-commutative unital ring and commutative ring
abstractions tailored for FormalGen-style algebraic verification of
multiple-scattering theory (MST), renormalization, and convergence acceleration.

Zero external dependencies; zero `sorry`s; zero custom axioms.
-/

namespace KorringaProofs

/-- A non-commutative unital ring representing linear/matrix operators
(e.g., Green functions `G`, T-matrices `T`, scattering operators `GT`). -/
class MSTUnitalRing (α : Type u) extends Add α, Mul α, Neg α, Sub α, Zero α, One α where
  add_assoc     : ∀ a b c : α, (a + b) + c = a + (b + c)
  zero_add      : ∀ a : α, 0 + a = a
  add_zero      : ∀ a : α, a + 0 = a
  add_comm      : ∀ a b : α, a + b = b + a
  neg_add_cancel : ∀ a : α, (-a) + a = 0
  sub_eq_add_neg : ∀ a b : α, a - b = a + (-b)
  mul_assoc     : ∀ a b c : α, (a * b) * c = a * (b * c)
  one_mul       : ∀ a : α, 1 * a = a
  mul_one       : ∀ a : α, a * 1 = a
  left_distrib  : ∀ a b c : α, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : α, (a + b) * c = a * c + b * c

/-- A commutative unital ring (e.g., scalar renormalization parameters `ω, λ`). -/
class MSTCommRing (α : Type u) extends MSTUnitalRing α where
  mul_comm : ∀ a b : α, a * b = b * a

section RingLemmas
variable {α : Type u} [MSTUnitalRing α]

theorem add_neg_cancel' (a : α) : a + (-a) = 0 := by
  rw [MSTUnitalRing.add_comm]
  exact MSTUnitalRing.neg_add_cancel a

theorem sub_self' (a : α) : a - a = 0 := by
  rw [MSTUnitalRing.sub_eq_add_neg]
  exact add_neg_cancel' a

theorem add_left_cancel' {a b c : α} (h : a + b = a + c) : b = c := by
  have h' : (-a) + (a + b) = (-a) + (a + c) := congrArg ((-a) + ·) h
  rw [← MSTUnitalRing.add_assoc, ← MSTUnitalRing.add_assoc,
      MSTUnitalRing.neg_add_cancel, MSTUnitalRing.zero_add, MSTUnitalRing.zero_add] at h'
  exact h'

theorem add_right_cancel' {a b c : α} (h : a + c = b + c) : a = b := by
  rw [MSTUnitalRing.add_comm a c, MSTUnitalRing.add_comm b c] at h
  exact add_left_cancel' h

theorem zero_mul' (a : α) : (0 : α) * a = 0 := by
  have h : (0 : α) * a + (0 : α) * a = (0 : α) * a + 0 := by
    rw [← MSTUnitalRing.right_distrib, MSTUnitalRing.zero_add, MSTUnitalRing.add_zero]
  exact add_left_cancel' h

theorem mul_zero' (a : α) : a * (0 : α) = 0 := by
  have h : a * (0 : α) + a * (0 : α) = a * (0 : α) + 0 := by
    rw [← MSTUnitalRing.left_distrib, MSTUnitalRing.zero_add, MSTUnitalRing.add_zero]
  exact add_left_cancel' h

theorem neg_eq_of_add_eq_zero {a b : α} (h : a + b = 0) : -a = b := by
  have h' : (-a) + (a + b) = (-a) + 0 := congrArg ((-a) + ·) h
  rw [← MSTUnitalRing.add_assoc, MSTUnitalRing.neg_add_cancel,
      MSTUnitalRing.zero_add, MSTUnitalRing.add_zero] at h'
  exact h'.symm

theorem neg_mul' (a b : α) : (-a) * b = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← MSTUnitalRing.right_distrib, add_neg_cancel', zero_mul']

theorem mul_neg' (a b : α) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← MSTUnitalRing.left_distrib, add_neg_cancel', mul_zero']

theorem neg_neg' (a : α) : -(-a) = a := by
  apply neg_eq_of_add_eq_zero
  exact MSTUnitalRing.neg_add_cancel a

theorem neg_zero' : -(0 : α) = 0 := by
  apply neg_eq_of_add_eq_zero
  exact MSTUnitalRing.zero_add 0

theorem neg_add' (a b : α) : -(a + b) = (-a) + (-b) := by
  apply neg_eq_of_add_eq_zero
  rw [MSTUnitalRing.add_assoc, ← MSTUnitalRing.add_assoc b (-a) (-b),
      MSTUnitalRing.add_comm b (-a), MSTUnitalRing.add_assoc (-a) b (-b),
      add_neg_cancel', MSTUnitalRing.add_zero, add_neg_cancel']

theorem neg_sub' (a b : α) : -(a - b) = b - a := by
  rw [MSTUnitalRing.sub_eq_add_neg, neg_add', neg_neg', MSTUnitalRing.add_comm,
      ← MSTUnitalRing.sub_eq_add_neg]

theorem mul_sub' (a b c : α) : a * (b - c) = a * b - a * c := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.left_distrib, mul_neg',
      ← MSTUnitalRing.sub_eq_add_neg]

theorem sub_mul' (a b c : α) : (a - b) * c = a * c - b * c := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.right_distrib, neg_mul',
      ← MSTUnitalRing.sub_eq_add_neg]

theorem sub_add_sub_cancel' (a b c : α) : (a - b) + (b - c) = a - c := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.sub_eq_add_neg,
      MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.add_assoc,
      ← MSTUnitalRing.add_assoc (-b) b (-c), MSTUnitalRing.neg_add_cancel,
      MSTUnitalRing.zero_add]

theorem add_sub_cancel' (a b : α) : (a + b) - b = a := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.add_assoc,
      add_neg_cancel', MSTUnitalRing.add_zero]

theorem sub_add_cancel' (a b : α) : (a - b) + b = a := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.add_assoc,
      MSTUnitalRing.neg_add_cancel, MSTUnitalRing.add_zero]

theorem sub_zero' (a : α) : a - 0 = a := by
  rw [MSTUnitalRing.sub_eq_add_neg, neg_zero', MSTUnitalRing.add_zero]

theorem zero_sub' (a : α) : 0 - a = -a := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.zero_add]

theorem eq_of_sub_eq_zero {a b : α} (h : a - b = 0) : a = b := by
  have h' : (a - b) + b = 0 + b := congrArg (· + b) h
  rw [sub_add_cancel', MSTUnitalRing.zero_add] at h'
  exact h'

theorem sub_eq_zero_of_eq {a b : α} (h : a = b) : a - b = 0 := by
  rw [h, sub_self']

/-- Natural-number power in any unital ring. -/
def rpow (a : α) : Nat → α
  | 0 => 1
  | n + 1 => rpow a n * a

@[simp] theorem rpow_zero (a : α) : rpow a 0 = 1 := rfl
@[simp] theorem rpow_succ (a : α) (n : Nat) : rpow a (n + 1) = rpow a n * a := rfl

theorem rpow_one (a : α) : rpow a 1 = a := MSTUnitalRing.one_mul a

theorem mul_rpow_comm (a : α) : ∀ n : Nat, a * rpow a n = rpow a n * a
  | 0 => by simp [MSTUnitalRing.mul_one, MSTUnitalRing.one_mul]
  | n + 1 => by
    calc
      a * (rpow a n * a) = (a * rpow a n) * a := (MSTUnitalRing.mul_assoc _ _ _).symm
      _ = (rpow a n * a) * a := by rw [mul_rpow_comm a n]

theorem rpow_add (a : α) (m : Nat) : ∀ n : Nat, rpow a (m + n) = rpow a m * rpow a n
  | 0 => by simp [MSTUnitalRing.mul_one]
  | n + 1 => by
    change rpow a (m + n) * a = rpow a m * (rpow a n * a)
    rw [rpow_add a m n, MSTUnitalRing.mul_assoc]

theorem one_rpow : ∀ n : Nat, rpow (1 : α) n = 1
  | 0 => rfl
  | n + 1 => by simp [one_rpow n, MSTUnitalRing.one_mul]

/-- Two-sided inverse witness for an element `a`. -/
structure IsInv (a inv : α) : Prop where
  left_inv  : inv * a = 1
  right_inv : a * inv = 1

/-- Uniqueness of two-sided inverse in any unital ring. -/
theorem IsInv.unique {a b c : α} (hb : IsInv a b) (hc : IsInv a c) : b = c := by
  calc
    b = b * 1 := (MSTUnitalRing.mul_one b).symm
    _ = b * (a * c) := by rw [hc.right_inv]
    _ = (b * a) * c := (MSTUnitalRing.mul_assoc b a c).symm
    _ = 1 * c := by rw [hb.left_inv]
    _ = c := MSTUnitalRing.one_mul c

/-- Product of two invertible elements is invertible with reversed inverse. -/
theorem IsInv.mul {a b ai bi : α} (ha : IsInv a ai) (hb : IsInv b bi) :
    IsInv (a * b) (bi * ai) where
  left_inv := by
    calc
      (bi * ai) * (a * b) = bi * (ai * (a * b)) := MSTUnitalRing.mul_assoc _ _ _
      _ = bi * ((ai * a) * b) := by rw [MSTUnitalRing.mul_assoc ai a b]
      _ = bi * (1 * b) := by rw [ha.left_inv]
      _ = bi * b := by rw [MSTUnitalRing.one_mul]
      _ = 1 := hb.left_inv
  right_inv := by
    calc
      (a * b) * (bi * ai) = a * (b * (bi * ai)) := MSTUnitalRing.mul_assoc _ _ _
      _ = a * ((b * bi) * ai) := by rw [MSTUnitalRing.mul_assoc b bi ai]
      _ = a * (1 * ai) := by rw [hb.right_inv]
      _ = a * ai := by rw [MSTUnitalRing.one_mul]
      _ = 1 := ha.right_inv

theorem IsInv.one : IsInv (1 : α) 1 where
  left_inv := MSTUnitalRing.one_mul 1
  right_inv := MSTUnitalRing.one_mul 1

/-- Natural-number scalar embedding `n ↦ 1 + ... + 1` into any unital ring. -/
def natCast : Nat → α
  | 0 => 0
  | n + 1 => natCast n + 1

theorem natCast_add (m : Nat) : ∀ n : Nat, natCast (α := α) (m + n) = natCast m + natCast n
  | 0 => by simp [natCast, MSTUnitalRing.add_zero]
  | n + 1 => by
    change natCast (m + n) + 1 = natCast m + (natCast n + 1)
    rw [natCast_add m n, MSTUnitalRing.add_assoc]

theorem natCast_mul_comm (n : Nat) (a : α) : natCast (α := α) n * a = a * natCast n := by
  induction n with
  | zero => simp [natCast, zero_mul', mul_zero']
  | succ k ih =>
    change (natCast k + 1) * a = a * (natCast k + 1)
    rw [MSTUnitalRing.right_distrib, MSTUnitalRing.left_distrib, ih,
        MSTUnitalRing.one_mul, MSTUnitalRing.mul_one]

/-- Finite sum `∑_{k=0}^{n} f k`. -/
def finSum (f : Nat → α) : Nat → α
  | 0 => f 0
  | n + 1 => finSum f n + f (n + 1)

@[simp] theorem finSum_zero (f : Nat → α) : finSum f 0 = f 0 := rfl
@[simp] theorem finSum_succ (f : Nat → α) (n : Nat) :
    finSum f (n + 1) = finSum f n + f (n + 1) := rfl

theorem finSum_add (f g : Nat → α) :
    ∀ n : Nat, finSum (fun k => f k + g k) n = finSum f n + finSum g n
  | 0 => rfl
  | n + 1 => by
    simp only [finSum_succ, finSum_add f g n]
    rw [MSTUnitalRing.add_assoc, ← MSTUnitalRing.add_assoc (finSum g n) (f (n + 1)) (g (n + 1)),
        MSTUnitalRing.add_comm (finSum g n) (f (n + 1)),
        MSTUnitalRing.add_assoc (f (n + 1)) (finSum g n) (g (n + 1)),
        ← MSTUnitalRing.add_assoc]

theorem finSum_const_zero : ∀ n : Nat, finSum (fun _ => (0 : α)) n = 0
  | 0 => rfl
  | n + 1 => by simp [finSum_const_zero n, MSTUnitalRing.add_zero]

theorem finSum_mul_left (c : α) (f : Nat → α) :
    ∀ n : Nat, c * finSum f n = finSum (fun k => c * f k) n
  | 0 => rfl
  | n + 1 => by
    simp only [finSum_succ, MSTUnitalRing.left_distrib, finSum_mul_left c f n]

theorem finSum_mul_right (f : Nat → α) (c : α) :
    ∀ n : Nat, finSum f n * c = finSum (fun k => f k * c) n
  | 0 => rfl
  | n + 1 => by
    simp only [finSum_succ, MSTUnitalRing.right_distrib, finSum_mul_right f c n]

theorem finSum_congr {f g : Nat → α} {n : Nat} (h : ∀ k, k ≤ n → f k = g k) :
    finSum f n = finSum g n := by
  induction n with
  | zero => exact h 0 (Nat.le_refl 0)
  | succ m ih =>
    simp only [finSum_succ]
    rw [ih (fun k hk => h k (Nat.le_trans hk (Nat.le_succ m))), h (m + 1) (Nat.le_refl _)]

end RingLemmas

section CommRingLemmas
variable {α : Type u} [MSTCommRing α]

theorem mul_comm' (a b : α) : a * b = b * a := MSTCommRing.mul_comm a b

theorem rpow_mul_comm (a b : α) : ∀ n : Nat, rpow (a * b) n = rpow a n * rpow b n
  | 0 => by simp [MSTUnitalRing.one_mul]
  | n + 1 => by
    simp only [rpow_succ, rpow_mul_comm a b n]
    calc
      (rpow a n * rpow b n) * (a * b)
          = rpow a n * (rpow b n * (a * b)) := MSTUnitalRing.mul_assoc _ _ _
      _ = rpow a n * ((rpow b n * a) * b) := by rw [MSTUnitalRing.mul_assoc]
      _ = rpow a n * ((a * rpow b n) * b) := by rw [mul_comm' (rpow b n) a]
      _ = rpow a n * (a * (rpow b n * b)) := by rw [MSTUnitalRing.mul_assoc]
      _ = (rpow a n * a) * (rpow b n * b) := (MSTUnitalRing.mul_assoc _ _ _).symm

/-- Shift a sum index: `∑_{k=0}^{n+1} f k = f 0 + ∑_{k=0}^{n} f (k+1)`. -/
theorem finSum_shift (f : Nat → α) :
    ∀ n : Nat, finSum f (n + 1) = f 0 + finSum (fun k => f (k + 1)) n
  | 0 => rfl
  | n + 1 => by
    rw [finSum_succ, finSum_shift f n, MSTUnitalRing.add_assoc, ← finSum_succ]

/-- Self-contained binomial coefficient `C(n, k)` matching `renormalization.f90` lines 82–91. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

@[simp] theorem binom_zero_right (n : Nat) : binom n 0 = 1 := by
  cases n <;> rfl

@[simp] theorem binom_zero_succ (k : Nat) : binom 0 (k + 1) = 0 := rfl

theorem binom_succ_succ (n k : Nat) :
    binom (n + 1) (k + 1) = binom n k + binom n (k + 1) := rfl

theorem binom_eq_zero_of_lt : ∀ {n k : Nat}, n < k → binom n k = 0
  | 0, _ + 1, _ => rfl
  | n + 1, k + 1, h => by
    have hlt : n < k := Nat.lt_of_succ_lt_succ h
    rw [binom_succ_succ, binom_eq_zero_of_lt hlt,
        binom_eq_zero_of_lt (Nat.lt_trans hlt (Nat.lt_succ_self k))]

@[simp] theorem binom_self : ∀ n : Nat, binom n n = 1
  | 0 => rfl
  | n + 1 => by
    rw [binom_succ_succ, binom_self n, binom_eq_zero_of_lt (Nat.lt_succ_self n)]

/-- Pascal's identity for `binom` in any unital ring via `natCast`. -/
theorem natCast_binom_succ_succ (n k : Nat) :
    natCast (α := α) (binom (n + 1) (k + 1))
      = natCast (binom n k) + natCast (binom n (k + 1)) := by
  rw [binom_succ_succ, natCast_add]

/-- Binomial theorem in any commutative unital ring:
`(a + b)^n = ∑_{k=0}^{n} C(n,k) * a^(n-k) * b^k`. -/
theorem binomial_eq (a b : α) :
    ∀ n : Nat,
      rpow (a + b) n =
        finSum (fun k => natCast (binom n k) * rpow a (n - k) * rpow b k) n
  | 0 => by simp [natCast, MSTUnitalRing.zero_add, MSTUnitalRing.one_mul]
  | n + 1 => by
    rw [rpow_succ, binomial_eq a b n, MSTUnitalRing.left_distrib,
        finSum_mul_right, finSum_mul_right]
    have h1 :
        finSum (fun k => natCast (binom n k) * rpow a (n - k) * rpow b k * a) n
          = finSum (fun k => natCast (binom n k) * rpow a (n + 1 - k) * rpow b k) n := by
      apply finSum_congr
      intro k hk
      have hsub : n + 1 - k = (n - k) + 1 := by omega
      rw [hsub, rpow_succ]
      calc
        natCast (binom n k) * rpow a (n - k) * rpow b k * a
            = natCast (binom n k) * rpow a (n - k) * (rpow b k * a) :=
              MSTUnitalRing.mul_assoc _ _ _
        _ = natCast (binom n k) * rpow a (n - k) * (a * rpow b k) := by
              rw [mul_comm' (rpow b k) a]
        _ = natCast (binom n k) * (rpow a (n - k) * a) * rpow b k := by
              rw [← MSTUnitalRing.mul_assoc (natCast (binom n k) * rpow a (n - k)) a]
              rw [MSTUnitalRing.mul_assoc (natCast (binom n k)) (rpow a (n - k)) a]
    have h2 :
        finSum (fun k => natCast (binom n k) * rpow a (n - k) * rpow b k * b) n
          = finSum (fun k => natCast (binom n k) * rpow a (n - k) * rpow b (k + 1)) n := by
      apply finSum_congr
      intro k _
      rw [rpow_succ, MSTUnitalRing.mul_assoc]
    rw [h1, h2]
    cases n with
    | zero =>
      simp [finSum, binom, natCast, MSTUnitalRing.zero_add,
            MSTUnitalRing.one_mul, MSTUnitalRing.mul_one]
    | succ m =>
      have hleft_split :
          finSum (fun k => natCast (binom (m + 1) k) * rpow a (m + 2 - k) * rpow b k) (m + 1)
            = rpow a (m + 2)
              + finSum (fun k => natCast (binom (m + 1) (k + 1)) * rpow a (m + 1 - k) * rpow b (k + 1)) m := by
        rw [finSum_shift]
        simp [binom_zero_right, natCast, MSTUnitalRing.zero_add,
              MSTUnitalRing.one_mul, MSTUnitalRing.mul_one]
      have hright_split :
          finSum (fun k => natCast (binom (m + 1) k) * rpow a (m + 1 - k) * rpow b (k + 1)) (m + 1)
            = finSum (fun k => natCast (binom (m + 1) k) * rpow a (m + 1 - k) * rpow b (k + 1)) m
              + rpow b (m + 2) := by
        rw [finSum_succ]
        simp [binom_self, natCast, MSTUnitalRing.zero_add,
              MSTUnitalRing.one_mul, MSTUnitalRing.mul_one]
      have hmid :
          finSum (fun k => natCast (binom (m + 1) (k + 1)) * rpow a (m + 1 - k) * rpow b (k + 1)) m
            + finSum (fun k => natCast (binom (m + 1) k) * rpow a (m + 1 - k) * rpow b (k + 1)) m
          = finSum (fun k => natCast (binom (m + 2) (k + 1)) * rpow a (m + 1 - k) * rpow b (k + 1)) m := by
        rw [← finSum_add]
        apply finSum_congr
        intro k _
        rw [← MSTUnitalRing.right_distrib, ← MSTUnitalRing.right_distrib,
            MSTUnitalRing.add_comm (natCast (binom (m + 1) (k + 1))) (natCast (binom (m + 1) k)),
            ← natCast_binom_succ_succ (m + 1) k]
      rw [hleft_split, hright_split]
      rw [MSTUnitalRing.add_assoc,
          ← MSTUnitalRing.add_assoc
            (finSum (fun k => natCast (binom (m + 1) (k + 1)) * rpow a (m + 1 - k) * rpow b (k + 1)) m)
            (finSum (fun k => natCast (binom (m + 1) k) * rpow a (m + 1 - k) * rpow b (k + 1)) m)
            (rpow b (m + 2)),
          hmid]
      rw [finSum_shift (fun k => natCast (binom (m + 2) k) * rpow a (m + 2 - k) * rpow b k) (m + 1),
          finSum_succ (fun k => natCast (binom (m + 2) (k + 1)) * rpow a (m + 2 - (k + 1)) * rpow b (k + 1)) m]
      simp [binom_zero_right, binom_self, natCast, MSTUnitalRing.zero_add,
            MSTUnitalRing.one_mul, MSTUnitalRing.mul_one]

end CommRingLemmas

end KorringaProofs
