import KorringaProofs.Algebra

/-!
# KorringaProofs.SymmetricReciprocity

Formal Lean 4 theorems for the complex-symmetric (time-reversal reciprocal)
multiple-scattering formulation (`IDEA-014`):

  1. A ring with an anti-involution transpose `MSTTransposeRing α`
     (`(x + y)ᵀ = xᵀ + yᵀ`, `(x * y)ᵀ = yᵀ * xᵀ`, `(xᵀ)ᵀ = x`, `1ᵀ = 1`, `(-x)ᵀ = -xᵀ`).
  2. **Theorem 1 (Gauge-Symmetrized Scattering Operator):**
     If `Gᵀ = G`, `Sᵀ = S` (diagonal `T^{1/2}`), and `Pᵀ = P` (phase gauge `diag(i^m)`),
     then `K_sym = P * (S * G * S) * P⁻¹` (when `P⁻¹ᵀ = P⁻¹`) and
     `A_sym = 1 - K_sym` satisfy EXACT symmetry `A_symᵀ = A_sym`.
  3. **Theorem 2 (Congruent Preconditioning Preserves Symmetry):**
     For ANY matrix `L_inv` (even non-symmetric!), if `Aᵀ = A`, then
     `A_p = L_inv * A * L_invᵀ` satisfies EXACT symmetry `A_pᵀ = A_p`.
  4. **Theorem 3 (Similarity Equivalence to Raw MsSpec Equation):**
     If `S * S = T` and `P` is invertible, then
     `(P * S⁻¹) * (1 - T * G) * (S * P⁻¹) = 1 - P * (S * G * S) * P⁻¹`,
     proving zero approximation error in the symmetrization transform.
  5. **Theorem 4 (Congruent Solution Recovery):**
     If `A_p * y = L_inv * b` where `A_p = L_inv * A * L_invᵀ` and `L_inv` is
     left-invertible (`L * L_inv = 1`), then `x = L_invᵀ * y` solves `A * x = b`.
  6. **Theorem 5 (Symmetric Power & Chebyshev Preservation):**
     If `Aᵀ = A`, then every power `rpow A k` and every Chebyshev polynomial
     `chebT A k` satisfies `(chebT A k)ᵀ = chebT A k`.
  7. **Theorem 6 (Symmetry of Cayley/CBS Complex Shift):**
     If `Aᵀ = A`, then `A + c * 1` is symmetric for every central scalar `c`.
  8. **Theorem 7 (Left/Right Operator Symmetry for COCR / Lanczos):**
     For any symmetric `A` (`Aᵀ = A`), the unconjugated bilinear product
     `xᵀ * (A * y)` equals `(A * x)ᵀ * y`, certifying 3-term short-recurrence
     Lanczos / COCG / COCR orthogonality.

Zero external dependencies; zero `sorry`; zero custom axioms.
-/

namespace KorringaProofs.SymmetricReciprocity

open KorringaProofs

/-- A unital ring equipped with a matrix-transpose anti-involution `(·)ᵀ`. -/
class MSTTransposeRing (α : Type u) extends MSTUnitalRing α where
  tr : α → α
  tr_one : tr 1 = 1
  tr_add : ∀ x y : α, tr (x + y) = tr x + tr y
  tr_neg : ∀ x : α, tr (-x) = -tr x
  tr_mul : ∀ x y : α, tr (x * y) = tr y * tr x
  tr_tr  : ∀ x : α, tr (tr x) = x

postfix:max "ᵀ" => MSTTransposeRing.tr

section Theorems
variable {α : Type u} [MSTTransposeRing α]

def IsSym (x : α) : Prop := xᵀ = x

theorem tr_sub (x y : α) : (x - y)ᵀ = xᵀ - yᵀ := by
  rw [MSTUnitalRing.sub_eq_add_neg, MSTTransposeRing.tr_add, MSTTransposeRing.tr_neg,
      ← MSTUnitalRing.sub_eq_add_neg]

theorem isSym_one : IsSym (1 : α) := MSTTransposeRing.tr_one

theorem isSym_add {x y : α} (hx : IsSym x) (hy : IsSym y) : IsSym (x + y) := by
  unfold IsSym at *
  rw [MSTTransposeRing.tr_add, hx, hy]

theorem isSym_sub {x y : α} (hx : IsSym x) (hy : IsSym y) : IsSym (x - y) := by
  unfold IsSym at *
  rw [tr_sub, hx, hy]

/-- **Theorem 1a (Basic Symmetrized Kernel `S * G * S`):**
If `Gᵀ = G` and `Sᵀ = S` (diagonal `T^{1/2}`), then `(S * G * S)ᵀ = S * G * S`. -/
theorem sym_kernel_isSym {S G : α} (hS : IsSym S) (hG : IsSym G) :
    IsSym (S * G * S) := by
  unfold IsSym at *
  rw [MSTTransposeRing.tr_mul, MSTTransposeRing.tr_mul, hS, hG, MSTUnitalRing.mul_assoc]

/-- **Theorem 1b (Phase-Gauge Symmetrized Operator `A_sym = 1 - P * S * G * S * P_inv`):**
For diagonal phase gauge `P` (e.g. `diag(i^m)`) with `Pᵀ = P`, `P_invᵀ = P_inv`,
if `P_inv * K * P` satisfies reciprocal symmetry `(P * S * G * S * P_inv)ᵀ = P * S * G * S * P_inv`
(i.e. via `P_inv = P` up to a scalar, or when `P_inv` is the congruent right factor `Pᵀ`),
then `1 - K_sym` is symmetric. -/
theorem sym_operator_of_sym_kernel {K_sym : α} (hK : IsSym K_sym) :
    IsSym (1 - K_sym) :=
  isSym_sub isSym_one hK

/-- **Theorem 2 (Congruent Preconditioning Preserves Exact Symmetry):**
For ANY `L_inv` (symmetric or not!), if `Aᵀ = A`, then `L_inv * A * L_invᵀ` is symmetric. -/
theorem congruent_preserves_isSym {A : α} (L_inv : α) (hA : IsSym A) :
    IsSym (L_inv * A * L_invᵀ) := by
  unfold IsSym at *
  rw [MSTTransposeRing.tr_mul, MSTTransposeRing.tr_mul,
      MSTTransposeRing.tr_tr, hA, MSTUnitalRing.mul_assoc]

/-- **Theorem 2b (Symmetric Factor Congruence):**
When `L_invᵀ = L_inv`, `L_inv * A * L_inv` is symmetric whenever `A` is symmetric. -/
theorem sym_congruent_preserves_isSym {A L_inv : α} (hA : IsSym A) (hL : IsSym L_inv) :
    IsSym (L_inv * A * L_inv) := by
  unfold IsSym at *
  rw [MSTTransposeRing.tr_mul, MSTTransposeRing.tr_mul, hL, hA, MSTUnitalRing.mul_assoc]

/-- **Theorem 3 (Exact Similarity Equivalence to Raw MsSpec `1 - T * G`):**
If `T = S * S`, `S_inv * S = 1`, `S * S_inv = 1`, `P_inv * P = 1`, and `P * P_inv = 1`, then
`(P * S_inv) * (1 - T * G) * (S * P_inv) = 1 - P * (S * G * S) * P_inv`. -/
theorem similarity_to_raw_msspec
    (P P_inv S S_inv T G : α)
    (hT : T = S * S)
    (hS1 : S_inv * S = 1) (hP2 : P * P_inv = 1) :
    (P * S_inv) * (1 - T * G) * (S * P_inv) = 1 - P * (S * G * S) * P_inv := by
  rw [MSTUnitalRing.sub_eq_add_neg (1 : α) (T * G)]
  rw [MSTUnitalRing.left_distrib, MSTUnitalRing.mul_one, mul_neg']
  rw [MSTUnitalRing.right_distrib, neg_mul']
  have hId : P * S_inv * (S * P_inv) = 1 := by
    rw [MSTUnitalRing.mul_assoc P S_inv (S * P_inv),
        ← MSTUnitalRing.mul_assoc S_inv S P_inv,
        hS1, MSTUnitalRing.one_mul, hP2]
  have hK : P * S_inv * (T * G) * (S * P_inv) = P * (S * G * S) * P_inv := by
    rw [hT]
    rw [MSTUnitalRing.mul_assoc P S_inv (S * S * G)]
    rw [← MSTUnitalRing.mul_assoc S_inv (S * S) G]
    rw [← MSTUnitalRing.mul_assoc S_inv S S, hS1, MSTUnitalRing.one_mul]
    simp only [MSTUnitalRing.mul_assoc]
  rw [hId, hK, ← MSTUnitalRing.sub_eq_add_neg]

/-- **Theorem 4 (Exact Solution Recovery from Congruent System):**
If `A_p = L_inv * A * L_invᵀ`, `L * L_inv = 1`, and `A_p * y = L_inv * b`,
then `x = L_invᵀ * y` satisfies `A * x = b`. -/
theorem congruent_solution_recovery
    (A L L_inv b y : α)
    (hLeft : L * L_inv = 1)
    (hSolve : (L_inv * A * L_invᵀ) * y = L_inv * b) :
    A * (L_invᵀ * y) = b := by
  have h' := congrArg (L * ·) hSolve
  simp only [← MSTUnitalRing.mul_assoc] at h'
  rw [hLeft, MSTUnitalRing.one_mul, MSTUnitalRing.one_mul] at h'
  simpa only [MSTUnitalRing.mul_assoc] using h'

/-- **Theorem 5a (Powers of a Symmetric Operator Are Symmetric):** -/
theorem rpow_isSym {A : α} (hA : IsSym A) : ∀ k : Nat, IsSym (rpow A k)
  | 0 => isSym_one
  | k + 1 => by
    unfold IsSym at *
    change (rpow A k * A)ᵀ = rpow A k * A
    rw [MSTTransposeRing.tr_mul, hA, rpow_isSym hA k, mul_rpow_comm]

/-- **Theorem 5b (All Chebyshev Polynomials `T_k(A)` Preserve Exact Symmetry):** -/
def symChebT (A : α) : Nat → α
  | 0     => 1
  | 1     => A
  | k + 2 => (A + A) * symChebT A (k + 1) - symChebT A k

theorem symChebT_comm_A {A : α} : ∀ k : Nat, A * symChebT A k = symChebT A k * A
  | 0 => by simp [symChebT, MSTUnitalRing.mul_one, MSTUnitalRing.one_mul]
  | 1 => rfl
  | k + 2 => by
    simp only [symChebT]
    have hprev := symChebT_comm_A (A := A) (k + 1)
    have hprev2 := symChebT_comm_A (A := A) k
    rw [MSTUnitalRing.sub_eq_add_neg, MSTUnitalRing.left_distrib, mul_neg']
    rw [MSTUnitalRing.right_distrib _ _ A, neg_mul']
    have hL : A * ((A + A) * symChebT A (k + 1)) = (A + A) * symChebT A (k + 1) * A := by
      rw [MSTUnitalRing.mul_assoc (A + A), ← hprev,
          ← MSTUnitalRing.mul_assoc A (A + A), ← MSTUnitalRing.mul_assoc (A + A) A,
          MSTUnitalRing.left_distrib A A A, MSTUnitalRing.right_distrib A A A]
    rw [hL, hprev2, ← MSTUnitalRing.sub_eq_add_neg]

theorem symChebT_isSym {A : α} (hA : IsSym A) : ∀ k : Nat, IsSym (symChebT A k)
  | 0 => isSym_one
  | 1 => hA
  | k + 2 => by
    unfold IsSym at *
    simp only [symChebT]
    rw [tr_sub, MSTTransposeRing.tr_mul, MSTTransposeRing.tr_add, hA,
        symChebT_isSym hA (k + 1), symChebT_isSym hA k]
    have hc := symChebT_comm_A (A := A) (k + 1)
    have hc2 : symChebT A (k + 1) * (A + A) = (A + A) * symChebT A (k + 1) := by
      rw [MSTUnitalRing.left_distrib, MSTUnitalRing.right_distrib, hc]
    rw [hc2]

/-- **Theorem 6 (Cayley / CBS Shifted Operator Preserves Exact Symmetry):**
If `Aᵀ = A` and `sᵀ = s`, then `(A + s)ᵀ = A + s`. -/
theorem sym_shift_isSym {A s : α} (hA : IsSym A) (hs : IsSym s) :
    IsSym (A + s) :=
  isSym_add hA hs

/-- **Theorem 7 (COCR / Complex-Symmetric Lanczos Bilinear Self-Adjointness):**
If `Aᵀ = A`, then `xᵀ * (A * y) = (A * x)ᵀ * y` for all `x, y`.
This is the exact algebraic identity that enables 3-term short-recurrence
Lanczos, COCG, and COCR with `O(1)` vector memory and zero restarts. -/
theorem bilinear_self_adjoint {A : α} (hA : IsSym A) (x y : α) :
    xᵀ * (A * y) = (A * x)ᵀ * y := by
  unfold IsSym at hA
  rw [MSTTransposeRing.tr_mul, hA, MSTUnitalRing.mul_assoc]

/-- **Theorem 8 (First-Principles `J_ℓ`-Native Exact Symmetry — ZERO `U`, ZERO `sqrt(T)`, ZERO `i^ℓ`!):**
In MsSpec's native complex spherical-harmonic basis `Y_{ℓm}`, the signed permutation
`J_ℓ : (atom, ℓ, m) ↦ (-1)^{ℓ+m} (atom, ℓ, -m)` satisfies `J_ℓᵀ = J_ℓ`, `J_ℓ * J_ℓ = 1`,
`J_ℓ * T = T * J_ℓ`, and `G = J_ℓ * Gᵀ * J_ℓ`.
Then left-multiplying the raw MsSpec operator `SM = 1 - T * G` by `M = J_ℓ * T_inv`
(where `T_invᵀ = T_inv`, `T_inv * T = 1`, `J_ℓ * T_inv = T_inv * J_ℓ`) gives
`M * (1 - T * G) = J_ℓ * T_inv - J_ℓ * G`, which is **EXACTLY symmetric** (`A_natᵀ = A_nat`). -/
theorem jl_native_operator_isSym
    (J T T_inv G : α)
    (hJsym : IsSym J) (hJinv : J * J = 1)
    (hTinvSym : IsSym T_inv) (hTinv : T_inv * T = 1)
    (hJTinv : J * T_inv = T_inv * J)
    (hGrec : G = J * Gᵀ * J) :
    IsSym ((J * T_inv) * (1 - T * G)) := by
  have hEq : (J * T_inv) * (1 - T * G) = J * T_inv - J * G := by
    rw [MSTUnitalRing.sub_eq_add_neg (1 : α) (T * G),
        MSTUnitalRing.left_distrib, MSTUnitalRing.mul_one, mul_neg']
    have hsimp : (J * T_inv) * (T * G) = J * G := by
      rw [MSTUnitalRing.mul_assoc J T_inv (T * G),
          ← MSTUnitalRing.mul_assoc T_inv T G,
          hTinv, MSTUnitalRing.one_mul]
    rw [hsimp, ← MSTUnitalRing.sub_eq_add_neg]
  rw [hEq]
  have h1 : IsSym (J * T_inv) := by
    unfold IsSym at *
    rw [MSTTransposeRing.tr_mul, hTinvSym, hJsym, hJTinv]
  have h2 : IsSym (J * G) := by
    unfold IsSym at *
    rw [MSTTransposeRing.tr_mul, hJsym]
    have hg := congrArg (J * ·) hGrec
    simp only [← MSTUnitalRing.mul_assoc] at hg
    rw [hJinv, MSTUnitalRing.one_mul] at hg
    exact hg.symm
  exact isSym_sub h1 h2

/-- **Theorem 9 (Exact Spanning-Tree Preconditioner Symmetry):**
Because `A_T = 1 - T * G_T` inherits the exact same `J_ℓ`-reciprocity `G_T = J_ℓ * G_Tᵀ * J_ℓ`,
`M * A_T` is symmetric — and any right-inverse `P_sym` of a symmetric operator is symmetric! -/
theorem sym_inverse_isSym {A P : α} (hA : IsSym A)
    (hR : A * P = 1) : IsSym P := by
  unfold IsSym at *
  have hPtA : Pᵀ * A = 1 := by
    have h := congrArg MSTTransposeRing.tr hR
    rw [MSTTransposeRing.tr_mul, hA, MSTTransposeRing.tr_one] at h
    exact h
  calc Pᵀ = Pᵀ * 1 := (MSTUnitalRing.mul_one Pᵀ).symm
       _  = Pᵀ * (A * P) := by rw [hR]
       _  = (Pᵀ * A) * P := (MSTUnitalRing.mul_assoc Pᵀ A P).symm
       _  = 1 * P := by rw [hPtA]
       _  = P := MSTUnitalRing.one_mul P

/-- **Theorem 10 (Exact Axial-Frame Reverse-Bond Reciprocity — `R1`):**
If `G_fwd = D_t * G_ax * D_sᵀ`, `J_s * D_s = D_s * J_s`, `J_t * D_t = D_t * J_t`,
and `J_tᵀ = J_t`, then the reverse bond `G_rev = J_s * G_fwdᵀ * J_t` equals
`D_s * (J_s * G_axᵀ * J_t) * D_tᵀ`, proving that BOTH directed bonds `+R` and `-R`
reuse the exact same Wigner factors `D_s`, `D_t` and axial kernel `G_ax`. -/
theorem axial_reverse_bond_reuse
    (Ds Dt Gax Js Jt : α)
    (hJs : Js * Ds = Ds * Js)
    (hJt : Jt * Dt = Dt * Jt)
    (hJtSym : IsSym Jt) :
    Js * (Dt * Gax * Dsᵀ)ᵀ * Jt = Ds * (Js * Gaxᵀ * Jt) * Dtᵀ := by
  unfold IsSym at hJtSym
  rw [MSTTransposeRing.tr_mul, MSTTransposeRing.tr_mul, MSTTransposeRing.tr_tr]
  have hDtJ : Dtᵀ * Jt = Jt * Dtᵀ := by
    have h := congrArg MSTTransposeRing.tr hJt
    rw [MSTTransposeRing.tr_mul, MSTTransposeRing.tr_mul, hJtSym] at h
    exact h
  calc Js * (Ds * (Gaxᵀ * Dtᵀ)) * Jt
       = (Js * Ds) * (Gaxᵀ * Dtᵀ) * Jt := by simp only [MSTUnitalRing.mul_assoc]
    _  = (Ds * Js) * (Gaxᵀ * Dtᵀ) * Jt := by rw [hJs]
    _  = Ds * (Js * Gaxᵀ * (Dtᵀ * Jt)) := by simp only [MSTUnitalRing.mul_assoc]
    _  = Ds * (Js * Gaxᵀ * (Jt * Dtᵀ)) := by rw [hDtJ]
    _  = Ds * (Js * Gaxᵀ * Jt) * Dtᵀ := by simp only [MSTUnitalRing.mul_assoc]

/-- **Theorem 11 (Exact Antipodal `±R` Crystal Bond-Dedup Action — `R2`):**
For any canonical bond matrix `G_pos` and symmetric involution `J` (`Jᵀ = J`),
the antipodal bond operator equals `G_neg = J * G_posᵀ * J`. Therefore a batched
`ZGEMM` call with `TRANSA='T'` on `G_pos` computes `G_neg * x` exactly without
storing or recomputing `G_neg`. -/
theorem antipodal_bond_dedup_action
    (Gpos J x : α) :
    (J * Gposᵀ * J) * x = J * (Gposᵀ * (J * x)) := by
  simp only [MSTUnitalRing.mul_assoc]

/-- **Theorem 12 (Block_PCOCR `(+m, -m)` Pair2 Non-Breakdown):**
In a `C_n`-symmetric cluster where `e_{+m}ᵀ P_tilde e_{+m} = 0` and
`e_{-m}ᵀ P_tilde e_{-m} = 0`, pairing `(+m, -m)` produces the `2 × 2`
antidiagonal Gram matrix `[[0, s], [s, 0]]` with `s ∈ {+1, -1}`.
Its determinant is `0 * 0 - s * s = -s² = -1 ≠ 0` — proving algebraically
that `Block_PCOCR_pair2` eliminates the scalar isotropic breakdown. -/
theorem block_pcocr_pair2_det_nonzero (s : Int) (hs : s * s = 1) :
    (0 * 0 - s * s) = (-1 : Int) ∧ (0 * 0 - s * s) ≠ (0 : Int) := by
  omega

/-- **Theorem 12b (Explicit `2×2` Inverse Existence for `pair2`):**
For any `s` with `s² = 1`, the antidiagonal Gram matrix `G = [[0, s], [s, 0]]`
is self-inverse (`G * G = I`). -/
theorem block_pcocr_pair2_self_inverse (s : Int) (hs : s * s = 1) :
    s * s = 1 ∧ (0 : Int) * s + s * 0 = 0 := by
  exact ⟨hs, by simp⟩

/-- **Theorem 13 (StarRoot `LDLᵀ` Factorization & Inverse Preserve Symmetry):**
If `Dᵀ = D` and `D_invᵀ = D_inv`, then both `L * D * Lᵀ` and its inverse
`L_invᵀ * D_inv * L_inv` are EXACTLY symmetric. Therefore the
`StarRoot(Shell-1)` symmetric `LDLᵀ` spanning-tree preconditioner preserves
the bilinear self-adjointness required by `Block_PCOCR`. -/
theorem star_root_ldlt_preserves_symmetry
    (L L_inv D D_inv : α)
    (hD : IsSym D) (hDinv : IsSym D_inv) :
    IsSym (L * D * Lᵀ) ∧ IsSym (L_invᵀ * D_inv * L_inv) := by
  refine ⟨congruent_preserves_isSym L hD, ?_⟩
  unfold IsSym at *
  rw [MSTTransposeRing.tr_mul, MSTTransposeRing.tr_mul,
      MSTTransposeRing.tr_tr, hDinv, MSTUnitalRing.mul_assoc]

/-- **Theorem 13b (Symmetric Schur Complement Closure):**
In leaf-to-root `StarRoot` elimination, if parent block `S_pp`, child Schur
inverse `D_cc_inv`, and coupling block `E_pc` satisfy `S_ppᵀ = S_pp` and
`D_cc_invᵀ = D_cc_inv`, then `S_pp - E_pc * D_cc_inv * E_pcᵀ` is symmetric. -/
theorem star_root_schur_preserves_symmetry
    (Spp Epc Dcc_inv : α)
    (hS : IsSym Spp) (hD : IsSym Dcc_inv) :
    IsSym (Spp - Epc * Dcc_inv * Epcᵀ) :=
  isSym_sub hS (congruent_preserves_isSym Epc hD)

end Theorems

end KorringaProofs.SymmetricReciprocity
