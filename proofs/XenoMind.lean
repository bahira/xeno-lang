/-! # XenoMind — Machine-Checked Core Theorems (Lean 4 core, zero Mathlib)

SPDX-License-Identifier: MIT

Pure Lean 4.16.0 core with zero Mathlib, zero external imports, zero proof
holes, and zero custom declarations of assumed truth.

Sections:
  1. `CertStop-K` Global Cauchy-Schwarz Argmax Invariance
  2. `QUBO / Ising Branch-and-Bound` Pruning Soundness & Exact Decomposition
     (mirroring `runtime/xl_qubo_bnb.h` & `runtime/xl_qubo_decomp.h`)
  3. `Block-SO(3)` Rodrigues Isometry & Invertible RevNet Coupling
     (mirroring `runtime/xl_lie_so3.h`)
  4. `Proof-of-Thought v2` `F_{2^61-1}` Freivalds Bilinear Completeness
  5. `SE(3)` Rigid-Body Group & Isometric Action
  6. `XPv4` AABB Exact Pruning & `Q8H` Walsh-Hadamard Orthogonality
  7. Binary Slack-Bit Cardinality Decomposition Completeness
     (mirroring `xlc_core/verticals.py::_bounded_slack_weights`)
  8. Tropical Semiring Laws & 2×2 Symplectic Shear Determinant-1 Area Conservation
  9. Mersenne-61 Canonical Reduction, QUBO Tie-Breaking Invariance & FWHT-`2^k`
     Inductive Orthogonality (`IN010`, `IM010`, `N082`)
  10. AnchorKV DP Bellman Optimality (`IN001`)
-/

namespace XenoMind

/-! ## Common Arithmetic Helpers -/

theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    simpa [Int.neg_mul_neg] using hmul

theorem sq_le_sq_of_nonneg {a b : Int} (ha : 0 ≤ a) (hab : a ≤ b) :
    a * a ≤ b * b := by
  have hb : 0 ≤ b := Int.le_trans ha hab
  exact Int.le_trans
    (Int.mul_le_mul_of_nonneg_left hab ha)
    (Int.mul_le_mul_of_nonneg_right hab hb)

theorem le_of_sq_le_sq_nonneg {x b : Int} (hb : 0 ≤ b) (h : x * x ≤ b * b) :
    x ≤ b := by
  by_cases hxb : x ≤ b
  · exact hxb
  · have hbx : b < x := by omega
    have h1 : b * b ≤ b * x := Int.mul_le_mul_of_nonneg_left (by omega) hb
    have h2 : b * x < x * x := by
      have hxpos : 0 < x := by omega
      have hdiff : 0 < x - b := by omega
      have hprod : 0 < (x - b) * x := Int.mul_pos hdiff hxpos
      have heq : (x - b) * x = x * x - b * x := Int.sub_mul x b x
      omega
    omega

theorem neg_le_of_sq_le_sq_nonneg {x b : Int} (hb : 0 ≤ b) (h : x * x ≤ b * b) :
    -b ≤ x := by
  have hneg : (-x) * (-x) ≤ b * b := by simpa [Int.neg_mul_neg] using h
  have hle : -x ≤ b := le_of_sq_le_sq_nonneg hb hneg
  omega

theorem int_natAbs_nonneg (x : Int) : 0 ≤ (Int.natAbs x : Int) := by
  omega

theorem int_le_natAbs (x : Int) : x ≤ (Int.natAbs x : Int) := by
  omega

theorem int_neg_le_natAbs (x : Int) : -x ≤ (Int.natAbs x : Int) := by
  omega

/-! ## Section 1: CertStop-K Global Cauchy-Schwarz Argmax Invariance -/

def dot : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: xs => a * b + dot xs

def normSqL : List (Int × Int) → Int
  | [] => 0
  | (a, _) :: xs => a * a + normSqL xs

def normSqR : List (Int × Int) → Int
  | [] => 0
  | (_, b) :: xs => b * b + normSqR xs

def lagrangeCross (a b : Int) : List (Int × Int) → Int
  | [] => 0
  | (c, d) :: xs => (a * d - b * c) * (a * d - b * c) + lagrangeCross a b xs

def lagrangeDefect : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: xs => lagrangeCross a b xs + lagrangeDefect xs

theorem normSqL_nonneg : ∀ xs : List (Int × Int), 0 ≤ normSqL xs
  | [] => by simp [normSqL]
  | (a, _) :: xs => by
    simp only [normSqL]
    exact Int.add_nonneg (sq_nonneg a) (normSqL_nonneg xs)

theorem normSqR_nonneg : ∀ xs : List (Int × Int), 0 ≤ normSqR xs
  | [] => by simp [normSqR]
  | (_, b) :: xs => by
    simp only [normSqR]
    exact Int.add_nonneg (sq_nonneg b) (normSqR_nonneg xs)

theorem lagrangeCross_nonneg (a b : Int) : ∀ xs : List (Int × Int), 0 ≤ lagrangeCross a b xs
  | [] => by simp [lagrangeCross]
  | (c, d) :: xs => by
    simp only [lagrangeCross]
    exact Int.add_nonneg (sq_nonneg (a * d - b * c)) (lagrangeCross_nonneg a b xs)

theorem lagrangeDefect_nonneg : ∀ xs : List (Int × Int), 0 ≤ lagrangeDefect xs
  | [] => by simp [lagrangeDefect]
  | (a, b) :: xs => by
    simp only [lagrangeDefect]
    exact Int.add_nonneg (lagrangeCross_nonneg a b xs) (lagrangeDefect_nonneg xs)

private theorem sq_sub_expand (x y : Int) :
    (x - y) * (x - y) = x * x + y * y - 2 * x * y := by
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg,
    Int.neg_neg]
  have hcomm : y * x = x * y := Int.mul_comm y x
  have h2 : 2 * x * y = x * y + x * y := by
    calc 2 * x * y = (1 + 1) * (x * y) := by rw [Int.mul_assoc]; rfl
      _ = 1 * (x * y) + 1 * (x * y) := Int.add_mul 1 1 (x * y)
      _ = x * y + x * y := by simp
  rw [hcomm, h2]
  omega

private theorem lagrange_cross_head (a b c d : Int) :
    (a * d - b * c) * (a * d - b * c) =
      a * a * (d * d) + b * b * (c * c) - 2 * a * b * (c * d) := by
  rw [sq_sub_expand]
  have h1 : a * d * (a * d) = a * a * (d * d) := by
    rw [Int.mul_assoc a d (a * d), Int.mul_left_comm d a d, ← Int.mul_assoc a a (d * d)]
  have h2 : b * c * (b * c) = b * b * (c * c) := by
    rw [Int.mul_assoc b c (b * c), Int.mul_left_comm c b c, ← Int.mul_assoc b b (c * c)]
  have h3 : 2 * (a * d) * (b * c) = 2 * a * b * (c * d) := by
    calc 2 * (a * d) * (b * c)
        = 2 * a * (d * (b * c)) := by simp [Int.mul_assoc]
      _ = 2 * a * (b * (d * c)) := by rw [Int.mul_left_comm d b c]
      _ = 2 * a * (b * (c * d)) := by rw [Int.mul_comm d c]
      _ = 2 * a * b * (c * d) := by simp [Int.mul_assoc]
  rw [h1, h2, h3]

theorem lagrangeCross_eq (a b : Int) : ∀ xs : List (Int × Int),
    lagrangeCross a b xs =
      a * a * normSqR xs + b * b * normSqL xs - 2 * a * b * dot xs
  | [] => by simp [lagrangeCross, normSqR, normSqL, dot]
  | (c, d) :: xs => by
    simp only [lagrangeCross, normSqR, normSqL, dot]
    rw [lagrangeCross_eq a b xs, lagrange_cross_head a b c d]
    rw [Int.mul_add (a * a) (d * d) (normSqR xs)]
    rw [Int.mul_add (b * b) (c * c) (normSqL xs)]
    rw [Int.mul_add (2 * a * b) (c * d) (dot xs)]
    omega

theorem lagrange_identity : ∀ xs : List (Int × Int),
    normSqL xs * normSqR xs - dot xs * dot xs = lagrangeDefect xs
  | [] => by simp [normSqL, normSqR, dot, lagrangeDefect]
  | (a, b) :: xs => by
    simp only [normSqL, normSqR, dot, lagrangeDefect]
    rw [lagrangeCross_eq a b xs, ← lagrange_identity xs]
    have hL : (a * a + normSqL xs) * (b * b + normSqR xs) =
        a * a * (b * b) + a * a * normSqR xs + b * b * normSqL xs +
        normSqL xs * normSqR xs := by
      simp only [Int.add_mul, Int.mul_add]
      have hcomm : normSqL xs * (b * b) = b * b * normSqL xs :=
        Int.mul_comm (normSqL xs) (b * b)
      omega
    have hD : (a * b + dot xs) * (a * b + dot xs) =
        a * a * (b * b) + 2 * a * b * dot xs + dot xs * dot xs := by
      simp only [Int.add_mul, Int.mul_add]
      have h1 : a * b * (a * b) = a * a * (b * b) := by
        rw [Int.mul_assoc a b (a * b), Int.mul_left_comm b a b, ← Int.mul_assoc a a (b * b)]
      have hcomm : dot xs * (a * b) = a * b * dot xs := Int.mul_comm _ _
      have h2 : 2 * a * b * dot xs = a * b * dot xs + a * b * dot xs := by
        calc 2 * a * b * dot xs
            = (1 + 1) * (a * b * dot xs) := by simp [Int.mul_assoc]
          _ = 1 * (a * b * dot xs) + 1 * (a * b * dot xs) := Int.add_mul _ _ _
          _ = a * b * dot xs + a * b * dot xs := by simp
      rw [h1, hcomm, h2]
      omega
    omega

/-- Discrete N-D Cauchy-Schwarz inequality over `List (Int × Int)`. -/
theorem cauchy_schwarz_list (xs : List (Int × Int)) :
    dot xs * dot xs ≤ normSqL xs * normSqR xs := by
  have h := lagrange_identity xs
  have hnn := lagrangeDefect_nonneg xs
  omega

/-- Upper-bound residual dot product from a squared-norm certificate. -/
theorem certstop_residual_le (res : List (Int × Int)) (remBound : Int)
    (hrem : 0 ≤ remBound)
    (hnorm : normSqL res * normSqR res ≤ remBound * remBound) :
    dot res ≤ remBound := by
  have hcs := cauchy_schwarz_list res
  exact le_of_sq_le_sq_nonneg hrem (Int.le_trans hcs hnorm)

/-- Pairwise CertStop-K invariance: certified upper bound implies full score ≤ leader. -/
theorem certstop_pair_invariance
    (leaderScore prefixR remBound : Int) (res : List (Int × Int))
    (hrem : 0 ≤ remBound)
    (hnorm : normSqL res * normSqR res ≤ remBound * remBound)
    (hcert : prefixR + remBound ≤ leaderScore) :
    prefixR + dot res ≤ leaderScore := by
  have hdot := certstop_residual_le res remBound hrem hnorm
  omega

/-- Strict pairwise CertStop-K invariance: strict certificate implies rival < leader. -/
theorem certstop_pair_strict_invariance
    (leaderScore prefixR remBound : Int) (res : List (Int × Int))
    (hrem : 0 ≤ remBound)
    (hnorm : normSqL res * normSqR res ≤ remBound * remBound)
    (hcert : prefixR + remBound < leaderScore) :
    prefixR + dot res < leaderScore := by
  have hdot := certstop_residual_le res remBound hrem hnorm
  omega

/-- Rival record for global CertStop-K certification. -/
structure CertRival where
  prefixScore : Int
  residual : List (Int × Int)
  remBound : Int
  remBound_nonneg : 0 ≤ remBound
  norm_cert : normSqL residual * normSqR residual ≤ remBound * remBound

def CertRival.fullScore (r : CertRival) : Int :=
  r.prefixScore + dot r.residual

/-- Global CertStop-K argmax invariance over an arbitrary rival list. -/
theorem certstop_global_invariance
    (leaderScore : Int) (rivals : List CertRival)
    (hAll : ∀ r ∈ rivals, r.prefixScore + r.remBound ≤ leaderScore) :
    ∀ r ∈ rivals, r.fullScore ≤ leaderScore := by
  intro r hr
  exact certstop_pair_invariance leaderScore r.prefixScore r.remBound r.residual
    r.remBound_nonneg r.norm_cert (hAll r hr)

/-- Strict global CertStop-K unique-argmax invariance over an arbitrary rival list. -/
theorem certstop_global_strict_invariance
    (leaderScore : Int) (rivals : List CertRival)
    (hAll : ∀ r ∈ rivals, r.prefixScore + r.remBound < leaderScore) :
    ∀ r ∈ rivals, r.fullScore < leaderScore := by
  intro r hr
  exact certstop_pair_strict_invariance leaderScore r.prefixScore r.remBound r.residual
    r.remBound_nonneg r.norm_cert (hAll r hr)

/-! ## Section 2: QUBO / Ising Branch-and-Bound Pruning Soundness & Exact Decomposition -/

/-- Binary Ising spin constraint matching `runtime/xl_qubo_bnb.h`. -/
def IsSpin (s : Int) : Prop := s = 1 ∨ s = -1

theorem spin_mul_is_spin {a b : Int} (ha : IsSpin a) (hb : IsSpin b) :
    IsSpin (a * b) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp [IsSpin]

theorem spin_term_le_abs (f z : Int) (hz : IsSpin z) :
    f * z ≤ (Int.natAbs f : Int) := by
  rcases hz with rfl | rfl <;> omega

theorem neg_spin_pair_le_abs (J za zb : Int) (ha : IsSpin za) (hb : IsSpin zb) :
    -(J * (za * zb)) ≤ (Int.natAbs J : Int) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> omega

/-- Remaining linear term sum `∑ f_j * z_j` over pairs `(f_j, z_j)`. -/
def linDot : List (Int × Int) → Int
  | [] => 0
  | (f, z) :: xs => f * z + linDot xs

/-- Remaining linear absolute bound `∑ |f_j|`. -/
def linAbsBound : List (Int × Int) → Int
  | [] => 0
  | (f, _) :: xs => (Int.natAbs f : Int) + linAbsBound xs

/-- All spin entries in linear list satisfy `IsSpin`. -/
def AllLinSpins : List (Int × Int) → Prop
  | [] => True
  | (_, z) :: xs => IsSpin z ∧ AllLinSpins xs

/-- Remaining quadratic score sum `∑ (-J_{ab} * z_a * z_b)` over triples `(J_{ab}, z_a, z_b)`. -/
def quadScore : List (Int × Int × Int) → Int
  | [] => 0
  | (J, za, zb) :: xs => -(J * (za * zb)) + quadScore xs

/-- Remaining quadratic absolute bound `∑ |J_{ab}|`. -/
def quadAbsBound : List (Int × Int × Int) → Int
  | [] => 0
  | (J, _, _) :: xs => (Int.natAbs J : Int) + quadAbsBound xs

/-- All spin pairs in quadratic list satisfy `IsSpin`. -/
def AllQuadSpins : List (Int × Int × Int) → Prop
  | [] => True
  | (_, za, zb) :: xs => IsSpin za ∧ IsSpin zb ∧ AllQuadSpins xs

theorem bnb_lin_bound : ∀ (xs : List (Int × Int)), AllLinSpins xs →
    linDot xs ≤ linAbsBound xs
  | [], _ => by simp [linDot, linAbsBound]
  | (f, z) :: xs, ⟨hz, hxs⟩ => by
    simp only [linDot, linAbsBound]
    have hhead := spin_term_le_abs f z hz
    have htail := bnb_lin_bound xs hxs
    omega

theorem bnb_quad_bound : ∀ (xs : List (Int × Int × Int)), AllQuadSpins xs →
    quadScore xs ≤ quadAbsBound xs
  | [], _ => by simp [quadScore, quadAbsBound]
  | (J, za, zb) :: xs, ⟨ha, hb, hxs⟩ => by
    simp only [quadScore, quadAbsBound]
    have hhead := neg_spin_pair_le_abs J za zb ha hb
    have htail := bnb_quad_bound xs hxs
    omega

/-- Branch-and-Bound upper-bound admissibility matching `xl_qubo_dfs`. -/
theorem bnb_upper_bound_admissible
    (c gamma : Int) (lin : List (Int × Int)) (quad : List (Int × Int × Int))
    (hgamma : 0 ≤ gamma) (hl : AllLinSpins lin) (hq : AllQuadSpins quad) :
    c + linDot lin + quadScore quad ≤
      c + linAbsBound lin + quadAbsBound quad + gamma := by
  have h1 := bnb_lin_bound lin hl
  have h2 := bnb_quad_bound quad hq
  omega

/-- Branch-and-Bound pruning soundness: zero false prunes. -/
theorem bnb_prune_sound
    (c gamma bestScore : Int)
    (lin : List (Int × Int)) (quad : List (Int × Int × Int))
    (hgamma : 0 ≤ gamma) (hl : AllLinSpins lin) (hq : AllQuadSpins quad)
    (hprune : c + linAbsBound lin + quadAbsBound quad + gamma < bestScore) :
    c + linDot lin + quadScore quad < bestScore := by
  have hadm := bnb_upper_bound_admissible c gamma lin quad hgamma hl hq
  omega

/-- Exact connected-component decomposition optimality matching `xl_qubo_decomp.h`. -/
theorem decomp_add_opt {α β : Type}
    (validA : α → Prop) (validB : β → Prop)
    (eA : α → Int) (eB : β → Int)
    (aStar : α) (bStar : β)
    (hAopt : ∀ a, validA a → eA aStar ≤ eA a)
    (hBopt : ∀ b, validB b → eB bStar ≤ eB b) :
    ∀ a b, validA a → validB b → eA aStar + eB bStar ≤ eA a + eB b := by
  intro a b ha hb
  have h1 := hAopt a ha
  have h2 := hBopt b hb
  omega

/-- Generalized exact optimality over a finite list of decoupled components. -/
def compEnergySum : List Int → Int
  | [] => 0
  | e :: es => e + compEnergySum es

theorem decomp_list_opt : ∀ (opt cur : List Int) (hlen : opt.length = cur.length),
    (∀ i (hi : i < opt.length), opt[i] ≤ cur[i]'(hlen ▸ hi)) →
    compEnergySum opt ≤ compEnergySum cur
  | [], [], _, _ => by simp [compEnergySum]
  | o :: os, c :: cs, hlen, hle => by
    simp only [compEnergySum]
    have hhead : o ≤ c := hle 0 (by simp)
    have htail_len : os.length = cs.length := by simp at hlen; omega
    have htail : compEnergySum os ≤ compEnergySum cs :=
      decomp_list_opt os cs htail_len (fun i hi => by
        have := hle (i + 1) (by simp; omega)
        simpa using this)
    omega

/-- Exact conditional-field LNS single-flip energy delta matching `xl_qubo_decomp.h`.
For `E(z) = restE + (h_i + crossField) * z_i`, flipping `z_i ↦ -z_i` yields
`E_new - E_old = -2 * z_i * (h_i + crossField)`. -/
theorem lns_cond_field_delta (restE h_i crossField z_i : Int) :
    (restE + (h_i + crossField) * (-z_i)) - (restE + (h_i + crossField) * z_i) =
      -2 * z_i * (h_i + crossField) := by
  have hneg : (h_i + crossField) * (-z_i) = -((h_i + crossField) * z_i) :=
    Int.mul_neg (h_i + crossField) z_i
  have hcomm : (h_i + crossField) * z_i = z_i * (h_i + crossField) :=
    Int.mul_comm _ _
  have h2 : -2 * z_i * (h_i + crossField) =
      -(z_i * (h_i + crossField)) - (z_i * (h_i + crossField)) := by
    calc -2 * z_i * (h_i + crossField)
        = (-1 + (-1)) * (z_i * (h_i + crossField)) := by simp [Int.mul_assoc]
      _ = (-1) * (z_i * (h_i + crossField)) + (-1) * (z_i * (h_i + crossField)) :=
          Int.add_mul _ _ _
      _ = -(z_i * (h_i + crossField)) - (z_i * (h_i + crossField)) := by
          simp [Int.sub_eq_add_neg]
  rw [hneg, hcomm, h2]
  omega

/-- Exact incremental field update after flipping spin `z_u ↦ newSpin = -z_u`
matching `xl_qubo_decomp.h:192-198` (`loc_field[b] += 2 * new_spin * J_{uv}`). -/
theorem lns_field_update_exact (baseField j_uv oldSpin : Int) :
    (baseField + j_uv * oldSpin) + (2 * (-oldSpin)) * j_uv =
      baseField + j_uv * (-oldSpin) := by
  have h1 : j_uv * (-oldSpin) = -(j_uv * oldSpin) := Int.mul_neg _ _
  have h2 : 2 * (-oldSpin) * j_uv = -(j_uv * oldSpin) - (j_uv * oldSpin) := by
    calc 2 * (-oldSpin) * j_uv
        = (1 + 1) * (-(j_uv * oldSpin)) := by
          rw [Int.mul_assoc, Int.mul_comm (-oldSpin) j_uv, h1]
          rfl
      _ = 1 * (-(j_uv * oldSpin)) + 1 * (-(j_uv * oldSpin)) := Int.add_mul _ _ _
      _ = -(j_uv * oldSpin) - (j_uv * oldSpin) := by simp [Int.sub_eq_add_neg]
  rw [h1, h2]
  omega

/-! ## Section 3: Block-SO(3) Rodrigues Isometry & Invertible RevNet Coupling -/

abbrev Vec3 := Int × Int × Int

def vec3Add (u v : Vec3) : Vec3 :=
  (u.1 + v.1, u.2.1 + v.2.1, u.2.2 + v.2.2)

def vec3Sub (u v : Vec3) : Vec3 :=
  (u.1 - v.1, u.2.1 - v.2.1, u.2.2 - v.2.2)

def scale3 (k : Int) (v : Vec3) : Vec3 :=
  (k * v.1, k * v.2.1, k * v.2.2)

def dot3 (u v : Vec3) : Int :=
  u.1 * v.1 + u.2.1 * v.2.1 + u.2.2 * v.2.2

def normSq3 (v : Vec3) : Int :=
  dot3 v v

def cross3 (u v : Vec3) : Vec3 :=
  (u.2.1 * v.2.2 - u.2.2 * v.2.1,
   u.2.2 * v.1 - u.1 * v.2.2,
   u.1 * v.2.1 - u.2.1 * v.1)

private theorem int_mul3 (a b c : Int) : a * b * c = a * (b * c) :=
  Int.mul_assoc a b c

/-- Orthogonality: `v · (w × v) = 0`. -/
theorem dot3_right_cross3 (w v : Vec3) : dot3 v (cross3 w v) = 0 := by
  rcases w with ⟨wx, wy, wz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [dot3, cross3, Int.mul_sub]
  have h1 : vx * (wy * vz) = vz * (wy * vx) := by
    calc vx * (wy * vz) = wy * (vx * vz) := Int.mul_left_comm _ _ _
      _ = wy * (vz * vx) := by rw [Int.mul_comm vx vz]
      _ = vz * (wy * vx) := Int.mul_left_comm _ _ _
  have h2 : vx * (wz * vy) = vy * (wz * vx) := by
    calc vx * (wz * vy) = wz * (vx * vy) := Int.mul_left_comm _ _ _
      _ = wz * (vy * vx) := by rw [Int.mul_comm vx vy]
      _ = vy * (wz * vx) := Int.mul_left_comm _ _ _
  have h3 : vy * (wx * vz) = vz * (wx * vy) := by
    calc vy * (wx * vz) = wx * (vy * vz) := Int.mul_left_comm _ _ _
      _ = wx * (vz * vy) := by rw [Int.mul_comm vy vz]
      _ = vz * (wx * vy) := Int.mul_left_comm _ _ _
  rw [h1, h2, h3]
  omega

/-- Orthogonality: `w · (w × v) = 0`. -/
theorem dot3_left_cross3 (w v : Vec3) : dot3 w (cross3 w v) = 0 := by
  rcases w with ⟨wx, wy, wz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [dot3, cross3, Int.mul_sub]
  have h1 : wx * (wy * vz) = wy * (wx * vz) := Int.mul_left_comm _ _ _
  have h2 : wx * (wz * vy) = wz * (wx * vy) := Int.mul_left_comm _ _ _
  have h3 : wy * (wz * vx) = wz * (wy * vx) := Int.mul_left_comm _ _ _
  rw [h1, h2, h3]
  omega

private theorem mul4_rearr (a b c d : Int) :
    (a * b) * (c * d) = (a * c) * (b * d) := by
  calc (a * b) * (c * d)
      = a * (b * (c * d)) := Int.mul_assoc a b (c * d)
    _ = a * (c * (b * d)) := by rw [Int.mul_left_comm b c d]
    _ = (a * c) * (b * d) := (Int.mul_assoc a c (b * d)).symm

private theorem cross_pair_cancel (a b c d : Int) :
    2 * (a * b) * (c * d) = 2 * ((a * d) * (b * c)) := by
  rw [Int.mul_assoc 2 (a * b) (c * d)]
  congr 1
  calc (a * b) * (c * d)
      = (a * b) * (d * c) := by rw [Int.mul_comm c d]
    _ = (a * d) * (b * c) := mul4_rearr a b d c

/-- Lagrange 3D identity: `‖w × v‖² = ‖w‖² ‖v‖² - (w · v)²`. -/
theorem lagrange3_identity (w v : Vec3) :
    normSq3 (cross3 w v) = normSq3 w * normSq3 v - dot3 w v * dot3 w v := by
  rcases w with ⟨wx, wy, wz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [normSq3, dot3, cross3]
  rw [sq_sub_expand (wy * vz) (wz * vy),
      sq_sub_expand (wz * vx) (wx * vz),
      sq_sub_expand (wx * vy) (wy * vx)]
  have hA : (wx * wx + wy * wy + wz * wz) * (vx * vx + vy * vy + vz * vz) =
      (wx * wx) * (vx * vx) + (wx * wx) * (vy * vy) + (wx * wx) * (vz * vz) +
      (wy * wy) * (vx * vx) + (wy * wy) * (vy * vy) + (wy * wy) * (vz * vz) +
      (wz * wz) * (vx * vx) + (wz * wz) * (vy * vy) + (wz * wz) * (vz * vz) := by
    simp only [Int.add_mul, Int.mul_add]
    omega
  have hB : (wx * vx + wy * vy + wz * vz) * (wx * vx + wy * vy + wz * vz) =
      (wx * vx) * (wx * vx) + (wy * vy) * (wy * vy) + (wz * vz) * (wz * vz) +
      2 * ((wx * vx) * (wy * vy)) +
      2 * ((wx * vx) * (wz * vz)) +
      2 * ((wy * vy) * (wz * vz)) := by
    simp only [Int.add_mul, Int.mul_add]
    have c1 : (wy * vy) * (wx * vx) = (wx * vx) * (wy * vy) := Int.mul_comm _ _
    have c2 : (wz * vz) * (wx * vx) = (wx * vx) * (wz * vz) := Int.mul_comm _ _
    have c3 : (wz * vz) * (wy * vy) = (wy * vy) * (wz * vz) := Int.mul_comm _ _
    have t1 : 2 * ((wx * vx) * (wy * vy)) = (wx * vx) * (wy * vy) + (wx * vx) * (wy * vy) := by
      rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul]; simp
    have t2 : 2 * ((wx * vx) * (wz * vz)) = (wx * vx) * (wz * vz) + (wx * vx) * (wz * vz) := by
      rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul]; simp
    have t3 : 2 * ((wy * vy) * (wz * vz)) = (wy * vy) * (wz * vz) + (wy * vy) * (wz * vz) := by
      rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul]; simp
    rw [c1, c2, c3, t1, t2, t3]
    omega
  rw [hA, hB]
  rw [mul4_rearr wy vz wy vz, mul4_rearr wz vy wz vy,
      mul4_rearr wz vx wz vx, mul4_rearr wx vz wx vz,
      mul4_rearr wx vy wx vy, mul4_rearr wy vx wy vx,
      mul4_rearr wx vx wx vx, mul4_rearr wy vy wy vy, mul4_rearr wz vz wz vz]
  rw [cross_pair_cancel wy vz wz vy,
      cross_pair_cancel wz vx wx vz,
      cross_pair_cancel wx vy wy vx]
  have n1 : vz * wz = wz * vz := Int.mul_comm _ _
  have n2 : vx * wx = wx * vx := Int.mul_comm _ _
  have n3 : vy * wy = wy * vy := Int.mul_comm _ _
  have c1 : (wz * vz) * (wx * vx) = (wx * vx) * (wz * vz) := Int.mul_comm _ _
  rw [n1, n2, n3, c1]
  omega

/-- BAC-CAB identity: `w × (w × v) = (w · v) w - ‖w‖² v`. -/
theorem bac_cab (w v : Vec3) :
    cross3 w (cross3 w v) =
      vec3Sub (scale3 (dot3 w v) w) (scale3 (normSq3 w) v) := by
  rcases w with ⟨wx, wy, wz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [cross3, vec3Sub, scale3, dot3, normSq3,
    Int.mul_sub, Int.mul_add, Int.add_mul, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩
  · have a1 : wy * (wx * vy) = (wy * vy) * wx := by
      rw [Int.mul_left_comm wy wx vy, Int.mul_comm wx (wy * vy)]
    have a2 : wy * (wy * vx) = (wy * wy) * vx := (Int.mul_assoc wy wy vx).symm
    have a3 : wz * (wz * vx) = (wz * wz) * vx := (Int.mul_assoc wz wz vx).symm
    have a4 : wz * (wx * vz) = (wz * vz) * wx := by
      rw [Int.mul_left_comm wz wx vz, Int.mul_comm wx (wz * vz)]
    have a5 : (wx * vx) * wx = (wx * wx) * vx := by
      rw [Int.mul_assoc, Int.mul_comm vx wx, ← Int.mul_assoc]
    rw [a1, a2, a3, a4, a5]; omega
  · have b1 : wz * (wy * vz) = (wz * vz) * wy := by
      rw [Int.mul_left_comm wz wy vz, Int.mul_comm wy (wz * vz)]
    have b2 : wz * (wz * vy) = (wz * wz) * vy := (Int.mul_assoc wz wz vy).symm
    have b3 : wx * (wx * vy) = (wx * wx) * vy := (Int.mul_assoc wx wx vy).symm
    have b4 : wx * (wy * vx) = (wx * vx) * wy := by
      rw [Int.mul_left_comm wx wy vx, Int.mul_comm wy (wx * vx)]
    have b5 : (wy * vy) * wy = (wy * wy) * vy := by
      rw [Int.mul_assoc, Int.mul_comm vy wy, ← Int.mul_assoc]
    rw [b1, b2, b3, b4, b5]; omega
  · have c1 : wx * (wz * vx) = (wx * vx) * wz := by
      rw [Int.mul_left_comm wx wz vx, Int.mul_comm wz (wx * vx)]
    have c2 : wx * (wx * vz) = (wx * wx) * vz := (Int.mul_assoc wx wx vz).symm
    have c3 : wy * (wy * vz) = (wy * wy) * vz := (Int.mul_assoc wy wy vz).symm
    have c4 : wy * (wz * vy) = (wy * vy) * wz := by
      rw [Int.mul_left_comm wy wz vy, Int.mul_comm wz (wy * vy)]
    have c5 : (wz * vz) * wz = (wz * wz) * vz := by
      rw [Int.mul_assoc, Int.mul_comm vz wz, ← Int.mul_assoc]
    rw [c1, c2, c3, c4, c5]; omega

/-- Vector algebra linearity helpers for Rodrigues proofs. -/
theorem dot3_comm (u v : Vec3) : dot3 u v = dot3 v u := by
  rcases u with ⟨ux, uy, uz⟩; rcases v with ⟨vx, vy, vz⟩
  simp only [dot3, Int.mul_comm]

theorem dot3_add_left (u v w : Vec3) :
    dot3 (vec3Add u v) w = dot3 u w + dot3 v w := by
  rcases u with ⟨ux, uy, uz⟩; rcases v with ⟨vx, vy, vz⟩; rcases w with ⟨wx, wy, wz⟩
  simp only [dot3, vec3Add, Int.add_mul]; omega

theorem dot3_add_right (u v w : Vec3) :
    dot3 u (vec3Add v w) = dot3 u v + dot3 u w := by
  rw [dot3_comm u, dot3_add_left, dot3_comm v, dot3_comm w]

theorem dot3_scale_left (k : Int) (u v : Vec3) :
    dot3 (scale3 k u) v = k * dot3 u v := by
  rcases u with ⟨ux, uy, uz⟩; rcases v with ⟨vx, vy, vz⟩
  simp only [dot3, scale3, Int.mul_add, Int.mul_assoc]

theorem dot3_scale_right (k : Int) (u v : Vec3) :
    dot3 u (scale3 k v) = k * dot3 u v := by
  rw [dot3_comm u, dot3_scale_left, dot3_comm v]

theorem cross3_add_right (w u v : Vec3) :
    cross3 w (vec3Add u v) = vec3Add (cross3 w u) (cross3 w v) := by
  rcases w with ⟨wx, wy, wz⟩; rcases u with ⟨ux, uy, uz⟩; rcases v with ⟨vx, vy, vz⟩
  simp only [cross3, vec3Add, Int.mul_add, Prod.mk.injEq]
  refine ⟨by omega, by omega, by omega⟩

theorem cross3_scale_right (k : Int) (w v : Vec3) :
    cross3 w (scale3 k v) = scale3 k (cross3 w v) := by
  rcases w with ⟨wx, wy, wz⟩; rcases v with ⟨vx, vy, vz⟩
  simp only [cross3, scale3, Int.mul_sub, Prod.mk.injEq]
  refine ⟨by simp only [Int.mul_left_comm], by simp only [Int.mul_left_comm],
    by simp only [Int.mul_left_comm]⟩

theorem cross3_self (w : Vec3) : cross3 w w = (0, 0, 0) := by
  rcases w with ⟨wx, wy, wz⟩
  simp only [cross3, Prod.mk.injEq]
  refine ⟨by rw [Int.mul_comm]; omega, by rw [Int.mul_comm]; omega,
    by rw [Int.mul_comm]; omega⟩

/-- Scaled Rodrigues rotation `d · R(w, θ) v` for unit axis `‖w‖² = 1` and
`c = d cos θ`, `s = d sin θ` (`c² + s² = d²`):
`rodrigues3 c s d w v = c v + s (w × v) + (d - c) (w · v) w`.
Equivalently `d v + s (w × v) + (d - c) (w × (w × v))` (matching `xl_lie_so3.h`). -/
def rodrigues3 (c s d : Int) (w v : Vec3) : Vec3 :=
  vec3Add (scale3 c v)
    (vec3Add (scale3 s (cross3 w v))
      (scale3 ((d - c) * dot3 w v) w))

/-- Exact equivalence between projection form and double-cross form in `xl_lie_so3.h`. -/
theorem rodrigues3_eq_double_cross (c s d : Int) (w v : Vec3)
    (hw : normSq3 w = 1) :
    rodrigues3 c s d w v =
      vec3Add (scale3 d v)
        (vec3Add (scale3 s (cross3 w v))
          (scale3 (d - c) (cross3 w (cross3 w v)))) := by
  rw [bac_cab w v, hw]
  rcases w with ⟨wx, wy, wz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [rodrigues3, vec3Add, vec3Sub, scale3, cross3, dot3,
    Int.mul_sub, Int.sub_mul, Int.mul_assoc, Int.one_mul, Prod.mk.injEq]
  refine ⟨by omega, by omega, by omega⟩

/-- Projection of rotated vector onto rotation axis scales by `d`. -/
theorem dot3_axis_rodrigues3 (c s d : Int) (w v : Vec3) (hw : normSq3 w = 1) :
    dot3 w (rodrigues3 c s d w v) = d * dot3 w v := by
  simp only [rodrigues3, dot3_add_right, dot3_scale_right, dot3_left_cross3]
  have hww : dot3 w w = 1 := hw
  rw [hww, Int.mul_zero, Int.mul_one, Int.zero_add, Int.sub_mul]
  omega

/-- Scaled Rodrigues exact norm preservation: `‖rodrigues3 c s d w v‖² = d² ‖v‖²`. -/
theorem rodrigues3_norm_preserved (c s d : Int) (w v : Vec3)
    (hw : normSq3 w = 1) (hpyth : c * c + s * s = d * d) :
    normSq3 (rodrigues3 c s d w v) = d * d * normSq3 v := by
  have hwu : dot3 w (cross3 w v) = 0 := dot3_left_cross3 w v
  have hvu : dot3 v (cross3 w v) = 0 := dot3_right_cross3 w v
  have huw : dot3 (cross3 w v) w = 0 := by rw [dot3_comm]; exact hwu
  have huv : dot3 (cross3 w v) v = 0 := by rw [dot3_comm]; exact hvu
  have hvw : dot3 v w = dot3 w v := dot3_comm v w
  have hww : dot3 w w = 1 := hw
  have huu : dot3 (cross3 w v) (cross3 w v) = dot3 v v - dot3 w v * dot3 w v := by
    have hl := lagrange3_identity w v
    simp only [normSq3] at hl hw
    rw [hw, Int.one_mul] at hl
    exact hl
  simp only [normSq3, rodrigues3, dot3_add_left, dot3_add_right,
    dot3_scale_left, dot3_scale_right]
  rw [hwu, hvu, huw, huv, hvw, hww, huu]
  simp only [Int.mul_zero, Int.mul_one, Int.add_zero, Int.zero_add, Int.mul_add]
  have hcc : c * (c * dot3 v v) = (c * c) * dot3 v v := (Int.mul_assoc c c _).symm
  have hss : s * (s * (dot3 v v - dot3 w v * dot3 w v)) =
      (s * s) * (dot3 v v - dot3 w v * dot3 w v) :=
    (Int.mul_assoc s s _).symm
  have hck : c * (((d - c) * dot3 w v) * dot3 w v) =
      (c * (d - c)) * (dot3 w v * dot3 w v) := by
    simp only [Int.mul_assoc]
  have hkc : ((d - c) * dot3 w v) * (c * dot3 w v) =
      (c * (d - c)) * (dot3 w v * dot3 w v) := by
    rw [mul4_rearr (d - c) (dot3 w v) c (dot3 w v), Int.mul_comm (d - c) c]
  have hkk : ((d - c) * dot3 w v) * ((d - c) * dot3 w v) =
      ((d - c) * (d - c)) * (dot3 w v * dot3 w v) :=
    mul4_rearr (d - c) (dot3 w v) (d - c) (dot3 w v)
  rw [hcc, hss, hck, hkc, hkk]
  have hp_coef : 2 * (c * (d - c)) + (d - c) * (d - c) = d * d - c * c := by
    rw [sq_sub_expand d c, Int.mul_sub c d c,
        show (2 : Int) * (c * d - c * c) = 2 * (c * d) - 2 * (c * c) from Int.mul_sub _ _ _]
    have hcd : 2 * d * c = 2 * (c * d) := by rw [Int.mul_assoc, Int.mul_comm d c]
    rw [hcd]; omega
  have hss_val : s * s = d * d - c * c := by omega
  have hp_sum :
      c * (d - c) * (dot3 w v * dot3 w v) +
      c * (d - c) * (dot3 w v * dot3 w v) +
      (d - c) * (d - c) * (dot3 w v * dot3 w v) =
      (s * s) * (dot3 w v * dot3 w v) := by
    calc c * (d - c) * (dot3 w v * dot3 w v) +
         c * (d - c) * (dot3 w v * dot3 w v) +
         (d - c) * (d - c) * (dot3 w v * dot3 w v)
        = (2 * (c * (d - c)) + (d - c) * (d - c)) * (dot3 w v * dot3 w v) := by
          simp only [Int.add_mul]
          have h2 : 2 * (c * (d - c)) = c * (d - c) + c * (d - c) := by
            rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul]; simp
          rw [h2]; simp only [Int.add_mul]
      _ = (d * d - c * c) * (dot3 w v * dot3 w v) := by rw [hp_coef]
      _ = (s * s) * (dot3 w v * dot3 w v) := by rw [← hss_val]
  rw [Int.mul_sub (s * s) (dot3 v v) (dot3 w v * dot3 w v)]
  have hdv : (c * c) * dot3 v v + (s * s) * dot3 v v = (d * d) * dot3 v v := by
    rw [← Int.add_mul, hpyth]
  omega

/-- Scaled Rodrigues exact reverse inverse:
`rodrigues3 c (-s) d w (rodrigues3 c s d w v) = scale3 (d^2) v`. -/
theorem rodrigues3_inverse (c s d : Int) (w v : Vec3)
    (hw : normSq3 w = 1) (hpyth : c * c + s * s = d * d) :
    rodrigues3 c (-s) d w (rodrigues3 c s d w v) = scale3 (d * d) v := by
  have hdot : dot3 w (rodrigues3 c s d w v) = d * dot3 w v :=
    dot3_axis_rodrigues3 c s d w v hw
  have hcross : cross3 w (rodrigues3 c s d w v) =
      vec3Add (scale3 c (cross3 w v))
        (scale3 s (vec3Sub (scale3 (dot3 w v) w) v)) := by
    simp only [rodrigues3, cross3_add_right, cross3_scale_right, cross3_self]
    rw [bac_cab w v, hw]
    rcases w with ⟨wx, wy, wz⟩
    rcases v with ⟨vx, vy, vz⟩
    simp only [vec3Add, vec3Sub, scale3, cross3, dot3, Int.mul_zero, Int.add_zero, Int.one_mul]
  rw [rodrigues3, hdot, hcross]
  rcases w with ⟨wx, wy, wz⟩
  rcases v with ⟨vx, vy, vz⟩
  have coord_eq (p vc uc wc : Int)
      (hzero : c * ((d - c) * p) + (-s) * (s * p) + (d - c) * (d * p) = 0) :
      c * (c * vc + (s * uc + (d - c) * p * wc)) +
        ((-s) * (c * uc + s * (p * wc - vc)) + (d - c) * (d * p) * wc) =
      d * d * vc := by
    have h1 : c * (c * vc + (s * uc + (d - c) * p * wc)) =
        c * c * vc + c * s * uc + c * ((d - c) * p) * wc := by
      simp only [Int.mul_add, Int.mul_assoc]; omega
    have h2 : (-s) * (c * uc + s * (p * wc - vc)) =
        -(c * s * uc) + (-s) * (s * p) * wc + s * s * vc := by
      simp only [Int.mul_add, Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.mul_assoc]
      rw [Int.mul_left_comm s c uc]
      omega
    rw [h1, h2]
    have hpc : c * ((d - c) * p) * wc + (-s) * (s * p) * wc + (d - c) * (d * p) * wc = 0 := by
      rw [← Int.add_mul, ← Int.add_mul, hzero, Int.zero_mul]
    have hvc : c * c * vc + s * s * vc = d * d * vc := by
      rw [← Int.add_mul, hpyth]
    omega
  have hcoeff (p : Int) :
      c * ((d - c) * p) + (-s) * (s * p) + (d - c) * (d * p) = 0 := by
    have h1 : c * ((d - c) * p) = (c * d - c * c) * p := by
      rw [← Int.mul_assoc, Int.mul_sub]
    have h2 : (-s) * (s * p) = (-(s * s)) * p := by
      rw [← Int.mul_assoc, Int.neg_mul]
    have h3 : (d - c) * (d * p) = (d * d - c * d) * p := by
      rw [← Int.mul_assoc, Int.sub_mul, Int.mul_comm c d]
    rw [h1, h2, h3, ← Int.add_mul, ← Int.add_mul]
    have hz : c * d - c * c + -(s * s) + (d * d - c * d) = 0 := by omega
    rw [hz, Int.zero_mul]
  simp only [rodrigues3, vec3Add, vec3Sub, scale3, cross3, dot3, Prod.mk.injEq]
  refine ⟨?_, ?_, ?_⟩
  · exact coord_eq (wx * vx + wy * vy + wz * vz) vx (wy * vz - wz * vy) wx (hcoeff _)
  · exact coord_eq (wx * vx + wy * vy + wz * vz) vy (wz * vx - wx * vz) wy (hcoeff _)
  · exact coord_eq (wx * vx + wy * vy + wz * vz) vz (wx * vy - wy * vx) wz (hcoeff _)

/-- 2-half RevNet forward coupling matching `xl_block_so3_revnet_step_f64`. -/
def revnetFwd {L R : Type}
    (stepL : R → L → L) (stepR : L → R → R) (state : L × R) : L × R :=
  let hL' := stepL state.2 state.1
  let hR' := stepR hL' state.2
  (hL', hR')

/-- 2-half RevNet inverse coupling matching `xl_block_so3_revnet_inv_f64`. -/
def revnetInv {L R : Type}
    (invL : R → L → L) (invR : L → R → R) (state : L × R) : L × R :=
  let hR := invR state.1 state.2
  let hL := invL hR state.1
  (hL, hR)

/-- Exact 2-half RevNet invertibility for any invertible coupling steps. -/
theorem revnet_exact_inverse {L R : Type}
    (stepL : R → L → L) (invL : R → L → L)
    (stepR : L → R → R) (invR : L → R → R)
    (hInvL : ∀ r l, invL r (stepL r l) = l)
    (hInvR : ∀ l r, invR l (stepR l r) = r)
    (hL : L) (hR : R) :
    revnetInv invL invR (revnetFwd stepL stepR (hL, hR)) = (hL, hR) := by
  simp only [revnetFwd, revnetInv, hInvR, hInvL]

/-- Concrete 2-half `rodrigues3` RevNet step with exact scaled invertibility. -/
structure UnitRodriguesTwist where
  c : Int
  s : Int
  d : Int
  axis : Vec3
  unit_axis : normSq3 axis = 1
  pyth : c * c + s * s = d * d

def applyTwistFwd (t : UnitRodriguesTwist) (v : Vec3) : Vec3 :=
  rodrigues3 t.c t.s t.d t.axis v

def applyTwistInv (t : UnitRodriguesTwist) (v : Vec3) : Vec3 :=
  rodrigues3 t.c (-t.s) t.d t.axis v

/-- Norm squared after a single 2-half `rodrigues3` RevNet layer. -/
theorem revnet_rodrigues3_norm_preserved
    (g f : Vec3 → UnitRodriguesTwist) (hL hR : Vec3) :
    let out := revnetFwd (fun r l => applyTwistFwd (g r) l)
                         (fun l r => applyTwistFwd (f l) r) (hL, hR)
    normSq3 out.1 + normSq3 out.2 =
      (g hR).d * (g hR).d * normSq3 hL +
      (f (applyTwistFwd (g hR) hL)).d * (f (applyTwistFwd (g hR) hL)).d * normSq3 hR := by
  simp only [revnetFwd, applyTwistFwd]
  rw [rodrigues3_norm_preserved (g hR).c (g hR).s (g hR).d (g hR).axis hL
        (g hR).unit_axis (g hR).pyth,
      rodrigues3_norm_preserved (f _).c (f _).s (f _).d (f _).axis hR
        (f _).unit_axis (f _).pyth]

/-- Exact inverse of a 2-half `rodrigues3` RevNet layer when `g` is invariant to positive
`d²` scaling of the right half (matching directional twist maps). -/
theorem revnet_rodrigues3_scaled_inverse
    (g f : Vec3 → UnitRodriguesTwist) (hL hR : Vec3)
    (hgScale : g (scale3 ((f (applyTwistFwd (g hR) hL)).d *
                          (f (applyTwistFwd (g hR) hL)).d) hR) = g hR) :
    let fwd := revnetFwd (fun r l => applyTwistFwd (g r) l)
                         (fun l r => applyTwistFwd (f l) r) (hL, hR)
    let inv := revnetInv (fun r l => applyTwistInv (g r) l)
                         (fun l r => applyTwistInv (f l) r) fwd
    inv = (scale3 ((g hR).d * (g hR).d) hL,
           scale3 ((f fwd.1).d * (f fwd.1).d) hR) := by
  simp only [applyTwistFwd] at hgScale
  simp only [revnetFwd, revnetInv, applyTwistFwd, applyTwistInv]
  rw [rodrigues3_inverse (f _).c (f _).s (f _).d (f _).axis hR
        (f _).unit_axis (f _).pyth,
      hgScale,
      rodrigues3_inverse (g hR).c (g hR).s (g hR).d (g hR).axis hL
        (g hR).unit_axis (g hR).pyth]

/-! ## Section 4: Proof-of-Thought v2 `F_{2^61-1}` Freivalds Bilinear Completeness -/

/-- Mersenne prime modulus `2^61 - 1 = 2305843009213693951`. -/
def mersenne61 : Int := (2 : Int) ^ 61 - 1

theorem mersenne61_pos : (0 : Int) < mersenne61 := by
  decide

/-- Finite sum `∑_{i=0}^{n-1} f i`. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

theorem sumRange_zero : ∀ n : Nat, sumRange n (fun _ => 0) = 0
  | 0 => rfl
  | n + 1 => by simp [sumRange, sumRange_zero n]

theorem sumRange_add (f g : Nat → Int) : ∀ n : Nat,
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g
  | 0 => by simp [sumRange]
  | n + 1 => by
    simp only [sumRange, sumRange_add f g n]
    omega

theorem sumRange_mul_left (c : Int) (f : Nat → Int) : ∀ n : Nat,
    c * sumRange n f = sumRange n (fun i => c * f i)
  | 0 => by simp [sumRange]
  | n + 1 => by
    simp only [sumRange, Int.mul_add, sumRange_mul_left c f n]

theorem sumRange_mul_right (f : Nat → Int) (c : Int) : ∀ n : Nat,
    sumRange n f * c = sumRange n (fun i => f i * c)
  | 0 => by simp [sumRange]
  | n + 1 => by
    simp only [sumRange, Int.add_mul, sumRange_mul_right f c n]

/-- Finite Fubini exchange of double sums. -/
theorem sumRange_comm (f : Nat → Nat → Int) : ∀ K J : Nat,
    sumRange K (fun k => sumRange J (fun j => f k j)) =
    sumRange J (fun j => sumRange K (fun k => f k j))
  | 0, J => by simp [sumRange, sumRange_zero]
  | K + 1, J => by
    simp only [sumRange, sumRange_comm f K J, ← sumRange_add]

/-- Exact integer bilinear associativity for Freivalds verification. -/
theorem freivalds_bilinear_eq (K J : Nat)
    (v : Nat → Int) (W : Nat → Nat → Int) (h : Nat → Int) :
    sumRange K (fun k => v k * sumRange J (fun j => W k j * h j)) =
    sumRange J (fun j => sumRange K (fun k => v k * W k j) * h j) := by
  calc sumRange K (fun k => v k * sumRange J (fun j => W k j * h j))
      = sumRange K (fun k => sumRange J (fun j => v k * (W k j * h j))) := by
        congr 1; funext k; exact sumRange_mul_left (v k) (fun j => W k j * h j) J
    _ = sumRange J (fun j => sumRange K (fun k => v k * (W k j * h j))) :=
        sumRange_comm (fun k j => v k * (W k j * h j)) K J
    _ = sumRange J (fun j => sumRange K (fun k => (v k * W k j) * h j)) := by
        congr 1; funext j; congr 1; funext k; exact (Int.mul_assoc _ _ _).symm
    _ = sumRange J (fun j => sumRange K (fun k => v k * W k j) * h j) := by
        congr 1; funext j; exact (sumRange_mul_right (fun k => v k * W k j) (h j) K).symm

/-- Freivalds bilinear completeness modulo any `m > 0`:
`((∑_k v_k * (∑_j W_{k,j} h_j)) % m) = ((∑_j (∑_k v_k W_{k,j}) * h_j) % m)`. -/
theorem freivalds_matvec_complete (K J : Nat)
    (v : Nat → Int) (W : Nat → Nat → Int) (h : Nat → Int)
    (m : Int) (_hm : 0 < m) :
    (sumRange K (fun k => v k * sumRange J (fun j => W k j * h j))) % m =
    (sumRange J (fun j => sumRange K (fun k => v k * W k j) * h j)) % m := by
  rw [freivalds_bilinear_eq K J v W h]

/-- Modular-sum helper: reducing every summand mod `m` preserves total sum mod `m`. -/
theorem sumRange_emod (f : Nat → Int) (m : Int) : ∀ n : Nat,
    (sumRange n (fun i => f i % m)) % m = (sumRange n f) % m
  | 0 => rfl
  | n + 1 => by
    simp only [sumRange]
    rw [Int.add_emod, sumRange_emod f m n, Int.emod_emod, ← Int.add_emod]

/-- Freivalds bilinear completeness with intermediate inner-sum reduction mod `m`. -/
theorem freivalds_matvec_mod_inner (K J : Nat)
    (v : Nat → Int) (W : Nat → Nat → Int) (h : Nat → Int)
    (m : Int) (hm : 0 < m) :
    (sumRange K (fun k => v k * ((sumRange J (fun j => W k j * h j)) % m))) % m =
    (sumRange J (fun j => ((sumRange K (fun k => v k * W k j)) % m) * h j)) % m := by
  have hL : (sumRange K (fun k => v k * ((sumRange J (fun j => W k j * h j)) % m))) % m =
      (sumRange K (fun k => v k * sumRange J (fun j => W k j * h j))) % m := by
    rw [← sumRange_emod _ m K]
    have hpt : ∀ k, (v k * ((sumRange J (fun j => W k j * h j)) % m)) % m =
        (v k * sumRange J (fun j => W k j * h j)) % m := by
      intro k
      rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
    rw [show (fun k => (v k * ((sumRange J (fun j => W k j * h j)) % m)) % m) =
             (fun k => (v k * sumRange J (fun j => W k j * h j)) % m) from funext hpt]
    exact sumRange_emod _ m K
  have hR : (sumRange J (fun j => ((sumRange K (fun k => v k * W k j)) % m) * h j)) % m =
      (sumRange J (fun j => sumRange K (fun k => v k * W k j) * h j)) % m := by
    rw [← sumRange_emod _ m J]
    have hpt : ∀ j, (((sumRange K (fun k => v k * W k j)) % m) * h j) % m =
        (sumRange K (fun k => v k * W k j) * h j) % m := by
      intro j
      rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
    rw [show (fun j => (((sumRange K (fun k => v k * W k j)) % m) * h j) % m) =
             (fun j => (sumRange K (fun k => v k * W k j) * h j) % m) from funext hpt]
    exact sumRange_emod _ m J
  rw [hL, hR]
  exact freivalds_matvec_complete K J v W h m hm

/-- Specialization of Freivalds bilinear completeness to `F_{2^61-1}`. -/
theorem freivalds_matvec_complete_m61 (K J : Nat)
    (v : Nat → Int) (W : Nat → Nat → Int) (h : Nat → Int) :
    (sumRange K (fun k => v k * sumRange J (fun j => W k j * h j))) % mersenne61 =
    (sumRange J (fun j => sumRange K (fun k => v k * W k j) * h j)) % mersenne61 :=
  freivalds_matvec_complete K J v W h mersenne61 mersenne61_pos

/-! ## Section 5: SE(3) Rigid-Body Group & Isometric Action -/

/-- 3×3 integer matrix stored as three row vectors. -/
abbrev Mat3 := Vec3 × Vec3 × Vec3

/-- 3×3 identity matrix. -/
def id3 : Mat3 := ((1, 0, 0), (0, 1, 0), (0, 0, 1))

/-- 3×3 matrix transpose. -/
def transpose3 (A : Mat3) : Mat3 :=
  ((A.1.1, A.2.1.1, A.2.2.1),
   (A.1.2.1, A.2.1.2.1, A.2.2.2.1),
   (A.1.2.2, A.2.1.2.2, A.2.2.2.2))

/-- Matrix-vector product `A v`. -/
def apply3 (A : Mat3) (v : Vec3) : Vec3 :=
  (dot3 A.1 v, dot3 A.2.1 v, dot3 A.2.2 v)

/-- 3×3 matrix multiplication `A B`. -/
def mul3 (A B : Mat3) : Mat3 :=
  let Bt := transpose3 B
  ((dot3 A.1 Bt.1, dot3 A.1 Bt.2.1, dot3 A.1 Bt.2.2),
   (dot3 A.2.1 Bt.1, dot3 A.2.1 Bt.2.1, dot3 A.2.1 Bt.2.2),
   (dot3 A.2.2 Bt.1, dot3 A.2.2 Bt.2.1, dot3 A.2.2 Bt.2.2))

/-- Orthogonality predicate `Rᵀ R = I ∧ R Rᵀ = I`. -/
def IsOrthogonal3 (R : Mat3) : Prop :=
  mul3 (transpose3 R) R = id3 ∧ mul3 R (transpose3 R) = id3

/-- Rigid-body transformation `(R, t)` in `SE(3)`. -/
structure SE3 where
  R : Mat3
  t : Vec3

/-- Identity rigid-body transformation `(I, 0)`. -/
def se3Id : SE3 := ⟨id3, (0, 0, 0)⟩

/-- Group composition `(R₁, t₁) ∘ (R₂, t₂) = (R₁ R₂, R₁ t₂ + t₁)`. -/
def se3Compose (g h : SE3) : SE3 :=
  ⟨mul3 g.R h.R, vec3Add (apply3 g.R h.t) g.t⟩

/-- Group inverse `(R, t)⁻¹ = (Rᵀ, -Rᵀ t)`. -/
def se3Inv (g : SE3) : SE3 :=
  ⟨transpose3 g.R, scale3 (-1) (apply3 (transpose3 g.R) g.t)⟩

/-- Rigid-body action on a 3D point: `g · p = R p + t`. -/
def se3Act (g : SE3) (p : Vec3) : Vec3 :=
  vec3Add (apply3 g.R p) g.t

private theorem bilinear3_assoc
    (a1 a2 a3 : Int)
    (b11 b12 b13 b21 b22 b23 b31 b32 b33 : Int)
    (c1 c2 c3 : Int) :
    (a1 * b11 + a2 * b21 + a3 * b31) * c1 +
    (a1 * b12 + a2 * b22 + a3 * b32) * c2 +
    (a1 * b13 + a2 * b23 + a3 * b33) * c3 =
    a1 * (b11 * c1 + b12 * c2 + b13 * c3) +
    a2 * (b21 * c1 + b22 * c2 + b23 * c3) +
    a3 * (b31 * c1 + b32 * c2 + b33 * c3) := by
  simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
  omega

private theorem dot3_apply3_left (A : Mat3) (u v : Vec3) :
    dot3 (apply3 A u) v = dot3 u (apply3 (transpose3 A) v) := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  rcases u with ⟨ux, uy, uz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [dot3, apply3, transpose3, Int.add_mul, Int.mul_add]
  have h : ∀ x y z : Int, x * y * z = y * (x * z) := fun x y z => by
    rw [Int.mul_assoc, Int.mul_left_comm]
  simp only [h]
  omega

private theorem apply3_add (A : Mat3) (u v : Vec3) :
    apply3 A (vec3Add u v) = vec3Add (apply3 A u) (apply3 A v) := by
  simp only [apply3]
  rw [dot3_add_right, dot3_add_right, dot3_add_right]
  rfl

private theorem apply3_scale (A : Mat3) (k : Int) (v : Vec3) :
    apply3 A (scale3 k v) = scale3 k (apply3 A v) := by
  simp only [apply3]
  rw [dot3_scale_right, dot3_scale_right, dot3_scale_right]
  rfl

private theorem vec3_add_assoc (u v w : Vec3) :
    vec3Add (vec3Add u v) w = vec3Add u (vec3Add v w) := by
  rcases u with ⟨ux, uy, uz⟩; rcases v with ⟨vx, vy, vz⟩; rcases w with ⟨wx, wy, wz⟩
  simp only [vec3Add, Prod.mk.injEq]; exact ⟨by omega, by omega, by omega⟩

private theorem vec3_add_zero (v : Vec3) : vec3Add v (0, 0, 0) = v := by
  rcases v with ⟨vx, vy, vz⟩
  simp only [vec3Add, Int.add_zero]

private theorem vec3_zero_add (v : Vec3) : vec3Add (0, 0, 0) v = v := by
  rcases v with ⟨vx, vy, vz⟩
  simp only [vec3Add, Int.zero_add]

private theorem vec3_add_neg_left (v : Vec3) : vec3Add (scale3 (-1) v) v = (0, 0, 0) := by
  rcases v with ⟨vx, vy, vz⟩
  simp only [vec3Add, scale3, Prod.mk.injEq]; exact ⟨by omega, by omega, by omega⟩

private theorem vec3_add_neg_right (v : Vec3) : vec3Add v (scale3 (-1) v) = (0, 0, 0) := by
  rcases v with ⟨vx, vy, vz⟩
  simp only [vec3Add, scale3, Prod.mk.injEq]; exact ⟨by omega, by omega, by omega⟩

private theorem vec3_sub_add_cancel_right (u v t : Vec3) :
    vec3Sub (vec3Add u t) (vec3Add v t) = vec3Sub u v := by
  rcases u with ⟨ux, uy, uz⟩; rcases v with ⟨vx, vy, vz⟩; rcases t with ⟨tx, ty, tz⟩
  simp only [vec3Sub, vec3Add, Prod.mk.injEq]; exact ⟨by omega, by omega, by omega⟩

/-- Associativity of 3×3 matrix multiplication. -/
theorem mul3_assoc (A B C : Mat3) :
    mul3 (mul3 A B) C = mul3 A (mul3 B C) := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  rcases B with ⟨⟨b11, b12, b13⟩, ⟨b21, b22, b23⟩, ⟨b31, b32, b33⟩⟩
  rcases C with ⟨⟨c11, c12, c13⟩, ⟨c21, c22, c23⟩, ⟨c31, c32, c33⟩⟩
  simp only [mul3, transpose3, dot3, Prod.mk.injEq]
  refine ⟨⟨bilinear3_assoc .., bilinear3_assoc .., bilinear3_assoc ..⟩,
          ⟨bilinear3_assoc .., bilinear3_assoc .., bilinear3_assoc ..⟩,
          ⟨bilinear3_assoc .., bilinear3_assoc .., bilinear3_assoc ..⟩⟩

/-- Left identity for 3×3 matrix multiplication. -/
theorem mul3_id_left (A : Mat3) : mul3 id3 A = A := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  simp only [mul3, id3, transpose3, dot3,
    Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add]

/-- Right identity for 3×3 matrix multiplication. -/
theorem mul3_id_right (A : Mat3) : mul3 A id3 = A := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  simp only [mul3, id3, transpose3, dot3,
    Int.mul_one, Int.mul_zero, Int.add_zero, Int.zero_add]

/-- Matrix transpose is an involution: `(Aᵀ)ᵀ = A`. -/
theorem transpose3_transpose3 (A : Mat3) : transpose3 (transpose3 A) = A := by
  rcases A with ⟨⟨_, _, _⟩, ⟨_, _, _⟩, ⟨_, _, _⟩⟩
  rfl

/-- Transpose anti-homomorphism: `(A B)ᵀ = Bᵀ Aᵀ`. -/
theorem transpose3_mul3 (A B : Mat3) :
    transpose3 (mul3 A B) = mul3 (transpose3 B) (transpose3 A) := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  rcases B with ⟨⟨b11, b12, b13⟩, ⟨b21, b22, b23⟩, ⟨b31, b32, b33⟩⟩
  simp only [transpose3, mul3, dot3, Int.mul_comm]

/-- The 3×3 identity matrix is orthogonal. -/
theorem ortho3_id : IsOrthogonal3 id3 :=
  ⟨by decide, by decide⟩

/-- The transpose of an orthogonal matrix is orthogonal. -/
theorem ortho3_transpose {R : Mat3} (hR : IsOrthogonal3 R) :
    IsOrthogonal3 (transpose3 R) := by
  refine ⟨?_, ?_⟩
  · rw [transpose3_transpose3]; exact hR.2
  · rw [transpose3_transpose3]; exact hR.1

/-- Product of two orthogonal 3×3 matrices is orthogonal. -/
theorem ortho3_mul {R S : Mat3} (hR : IsOrthogonal3 R) (hS : IsOrthogonal3 S) :
    IsOrthogonal3 (mul3 R S) := by
  refine ⟨?_, ?_⟩
  · rw [transpose3_mul3, mul3_assoc, ← mul3_assoc (transpose3 R) R S,
        hR.1, mul3_id_left, hS.1]
  · rw [transpose3_mul3, mul3_assoc, ← mul3_assoc S (transpose3 S) (transpose3 R),
        hS.2, mul3_id_left, hR.2]

/-- Identity matrix acts trivially on vectors. -/
theorem apply3_id (v : Vec3) : apply3 id3 v = v := by
  rcases v with ⟨vx, vy, vz⟩
  simp only [apply3, id3, dot3, Int.one_mul, Int.zero_mul, Int.add_zero, Int.zero_add]

/-- Action compatibility with matrix multiplication: `(A B) v = A (B v)`. -/
theorem apply3_mul (A B : Mat3) (v : Vec3) :
    apply3 (mul3 A B) v = apply3 A (apply3 B v) := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  rcases B with ⟨⟨b11, b12, b13⟩, ⟨b21, b22, b23⟩, ⟨b31, b32, b33⟩⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [apply3, mul3, transpose3, dot3, Prod.mk.injEq]
  exact ⟨bilinear3_assoc .., bilinear3_assoc .., bilinear3_assoc ..⟩

/-- Linearity of `apply3` with respect to vector subtraction. -/
theorem apply3_sub (A : Mat3) (u v : Vec3) :
    apply3 A (vec3Sub u v) = vec3Sub (apply3 A u) (apply3 A v) := by
  rcases A with ⟨⟨a11, a12, a13⟩, ⟨a21, a22, a23⟩, ⟨a31, a32, a33⟩⟩
  rcases u with ⟨ux, uy, uz⟩
  rcases v with ⟨vx, vy, vz⟩
  simp only [apply3, vec3Sub, dot3, Int.mul_sub, Prod.mk.injEq]
  exact ⟨by omega, by omega, by omega⟩

/-- Orthogonal 3×3 matrices preserve the 3D dot product. -/
theorem ortho3_preserves_dot3 (R : Mat3) (hR : IsOrthogonal3 R) (u v : Vec3) :
    dot3 (apply3 R u) (apply3 R v) = dot3 u v := by
  rw [dot3_apply3_left, ← apply3_mul, hR.1, apply3_id]

/-- Orthogonal 3×3 matrices preserve the squared Euclidean norm. -/
theorem ortho3_preserves_normSq3 (R : Mat3) (hR : IsOrthogonal3 R) (v : Vec3) :
    normSq3 (apply3 R v) = normSq3 v :=
  ortho3_preserves_dot3 R hR v v

/-- Associativity of `SE(3)` group composition. -/
theorem se3_compose_assoc (g h k : SE3) :
    se3Compose (se3Compose g h) k = se3Compose g (se3Compose h k) := by
  simp only [se3Compose, mul3_assoc, apply3_add, apply3_mul, vec3_add_assoc]

/-- Left identity law for `SE(3)`. -/
theorem se3_id_left (g : SE3) : se3Compose se3Id g = g := by
  cases g with
  | mk R t =>
    simp only [se3Compose, se3Id, mul3_id_left, apply3_id, vec3_add_zero]

/-- Right identity law for `SE(3)`. -/
theorem se3_id_right (g : SE3) : se3Compose g se3Id = g := by
  cases g with
  | mk R t =>
    have h0 : apply3 R (0, 0, 0) = (0, 0, 0) := by
      simp only [apply3, dot3, Int.mul_zero, Int.add_zero]
    simp only [se3Compose, se3Id, mul3_id_right, h0, vec3_zero_add]

/-- Left inverse law for `SE(3)` with orthogonal rotation component. -/
theorem se3_inv_left (g : SE3) (hR : IsOrthogonal3 g.R) :
    se3Compose (se3Inv g) g = se3Id := by
  simp only [se3Compose, se3Inv, se3Id, hR.1, vec3_add_neg_right]

/-- Right inverse law for `SE(3)` with orthogonal rotation component. -/
theorem se3_inv_right (g : SE3) (hR : IsOrthogonal3 g.R) :
    se3Compose g (se3Inv g) = se3Id := by
  simp only [se3Compose, se3Inv, se3Id, hR.2, apply3_scale, ← apply3_mul,
    apply3_id, vec3_add_neg_left]

/-- Self-relative pose `g⁻¹ ∘ g` equals the `SE(3)` identity. -/
theorem se3_rel_pose_self (g : SE3) (hR : IsOrthogonal3 g.R) :
    se3Compose (se3Inv g) g = se3Id :=
  se3_inv_left g hR

/-- `SE(3)` composition preserves orthogonality of the rotation component. -/
theorem se3_compose_preserves_ortho {g h : SE3}
    (hg : IsOrthogonal3 g.R) (hh : IsOrthogonal3 h.R) :
    IsOrthogonal3 (se3Compose g h).R :=
  ortho3_mul hg hh

/-- `SE(3)` group action respects composition: `(g ∘ h) · p = g · (h · p)`. -/
theorem se3_act_compose (g h : SE3) (p : Vec3) :
    se3Act (se3Compose g h) p = se3Act g (se3Act h p) := by
  simp only [se3Act, se3Compose, apply3_mul, apply3_add, vec3_add_assoc]

/-- Rigid-body `SE(3)` action preserves squared Euclidean distance between any two points. -/
theorem se3_act_preserves_dist_sq (g : SE3) (hR : IsOrthogonal3 g.R) (p q : Vec3) :
    normSq3 (vec3Sub (se3Act g p) (se3Act g q)) = normSq3 (vec3Sub p q) := by
  simp only [se3Act]
  rw [vec3_sub_add_cancel_right, ← apply3_sub, ortho3_preserves_normSq3 g.R hR]

/-! ## Section 6: XPv4 AABB Exact Pruning & Q8H Walsh-Hadamard Orthogonality -/

/-! ### 6A. XPv4 Axis-Aligned Bounding Box (AABB) Exact Pruning -/

/-- Query coordinate `q` paired with an axis-aligned interval `[lo, hi]`. -/
structure BoxCoord where
  q : Int
  lo : Int
  hi : Int

/-- Exact single-coordinate AABB upper bound for `q * x` over `x ∈ [lo, hi]`. -/
def boxTermMax (q lo hi : Int) : Int :=
  if 0 ≤ q then q * hi else q * lo

/-- Axis-aligned box dot-product upper bound (depends only on `q` and `[lo, hi]`). -/
def boxDotUpper : List BoxCoord → Int
  | [] => 0
  | c :: cs => boxTermMax c.q c.lo c.hi + boxDotUpper cs

/-- Dot product between query coordinates stored in `box` and a point `xs`. -/
def boxDot : List BoxCoord → List Int → Int
  | [], [] => 0
  | c :: cs, x :: xs => c.q * x + boxDot cs xs
  | _, _ => 0

/-- Membership of a point `xs` inside an axis-aligned bounding box `box`. -/
def InBox : List BoxCoord → List Int → Prop
  | [], [] => True
  | c :: cs, x :: xs => (c.lo ≤ x ∧ x ≤ c.hi) ∧ InBox cs xs
  | _, _ => False

/-- Singleton box predicate: every interval collapses to `[x_i, x_i]`. -/
def IsSingletonBox : List BoxCoord → List Int → Prop
  | [], [] => True
  | c :: cs, x :: xs => (c.lo = x ∧ c.hi = x) ∧ IsSingletonBox cs xs
  | _, _ => False

/-- Single-coordinate AABB admissibility: `lo ≤ x ≤ hi → q * x ≤ boxTermMax q lo hi`. -/
theorem box_term_admissible (q lo hi x : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    q * x ≤ boxTermMax q lo hi := by
  unfold boxTermMax
  split
  · rename_i hq
    exact Int.mul_le_mul_of_nonneg_left hhi hq
  · rename_i hq
    have hnq : 0 ≤ -q := by omega
    have hneg_le : -x ≤ -lo := by omega
    have hmul : (-q) * (-x) ≤ (-q) * (-lo) :=
      Int.mul_le_mul_of_nonneg_left hneg_le hnq
    simpa [Int.neg_mul_neg] using hmul

/-- Single-coordinate exactness on a degenerate interval `[x, x]`. -/
private theorem box_term_singleton (q x : Int) : boxTermMax q x x = q * x := by
  unfold boxTermMax
  split <;> rfl

/-- Full-box AABB admissibility: every point in the box satisfies `boxDot ≤ boxDotUpper`. -/
theorem box_dot_upper_admissible : ∀ (box : List BoxCoord) (xs : List Int),
    InBox box xs → boxDot box xs ≤ boxDotUpper box
  | [], [], _ => by simp [boxDot, boxDotUpper]
  | c :: cs, x :: xs, ⟨⟨hlo, hhi⟩, hrest⟩ => by
    simp only [boxDot, boxDotUpper]
    have hhead := box_term_admissible c.q c.lo c.hi x hlo hhi
    have htail := box_dot_upper_admissible cs xs hrest
    omega
  | [], _ :: _, h => False.elim h
  | _ :: _, [], h => False.elim h

/-- XPv4 AABB pruning soundness: zero false prunes when upper bound `< threshold`. -/
theorem xpv4_aabb_prune_sound
    (box : List BoxCoord) (xs : List Int) (threshold : Int)
    (hin : InBox box xs)
    (hprune : boxDotUpper box < threshold) :
    boxDot box xs < threshold := by
  have hadm := box_dot_upper_admissible box xs hin
  omega

/-- XPv4 margin pruning soundness with nonnegative rounding slack `slack`. -/
theorem xpv4_margin_prune_sound
    (box : List BoxCoord) (xs : List Int) (leaderScore margin slack : Int)
    (hslack : 0 ≤ slack)
    (hin : InBox box xs)
    (hprune : boxDotUpper box + slack < leaderScore - margin) :
    boxDot box xs + margin < leaderScore := by
  have hadm := box_dot_upper_admissible box xs hin
  omega

/-- Exactness on singleton boxes: zero relaxation gap when every interval is `[x_i, x_i]`. -/
theorem box_dot_singleton_eq : ∀ (box : List BoxCoord) (xs : List Int),
    IsSingletonBox box xs → boxDotUpper box = boxDot box xs
  | [], [], _ => by simp [boxDot, boxDotUpper]
  | c :: cs, x :: xs, ⟨⟨hlo, hhi⟩, hrest⟩ => by
    simp only [boxDot, boxDotUpper]
    rw [hlo, hhi, box_term_singleton, box_dot_singleton_eq cs xs hrest]
  | [], _ :: _, h => False.elim h
  | _ :: _, [], h => False.elim h

/-! ### 6B. Q8H Walsh-Hadamard Orthogonality -/

abbrev Vec2 := Int × Int
abbrev Vec4 := Int × Int × Int × Int

def scale2 (k : Int) (v : Vec2) : Vec2 :=
  (k * v.1, k * v.2)

def scale4 (k : Int) (v : Vec4) : Vec4 :=
  (k * v.1, k * v.2.1, k * v.2.2.1, k * v.2.2.2)

def vec4Add (u v : Vec4) : Vec4 :=
  (u.1 + v.1, u.2.1 + v.2.1, u.2.2.1 + v.2.2.1, u.2.2.2 + v.2.2.2)

def dot2 (u v : Vec2) : Int :=
  u.1 * v.1 + u.2 * v.2

def normSq2 (v : Vec2) : Int :=
  dot2 v v

def dot4 (u v : Vec4) : Int :=
  u.1 * v.1 + u.2.1 * v.2.1 + u.2.2.1 * v.2.2.1 + u.2.2.2 * v.2.2.2

def normSq4 (v : Vec4) : Int :=
  dot4 v v

/-- Unnormalized 2-point Walsh-Hadamard butterfly `H₂ (a, b) = (a + b, a - b)`. -/
def fwht2 (v : Vec2) : Vec2 :=
  (v.1 + v.2, v.1 - v.2)

/-- Unnormalized 4-point Fast Walsh-Hadamard transform `H₄ = H₂ ⊗ H₂`. -/
def fwht4 (v : Vec4) : Vec4 :=
  let s0 := fwht2 (v.1, v.2.1)
  let s1 := fwht2 (v.2.2.1, v.2.2.2)
  let t0 := fwht2 (s0.1, s1.1)
  let t1 := fwht2 (s0.2, s1.2)
  (t0.1, t1.1, t0.2, t1.2)

/-- `H₂` scaled involution: `H₂ (H₂ v) = 2 v`. -/
theorem fwht2_involution (v : Vec2) : fwht2 (fwht2 v) = scale2 2 v := by
  rcases v with ⟨a, b⟩
  simp only [fwht2, scale2, Prod.mk.injEq]
  exact ⟨by omega, by omega⟩

/-- `H₄` scaled involution: `H₄ (H₄ v) = 4 v`. -/
theorem fwht4_involution (v : Vec4) : fwht4 (fwht4 v) = scale4 4 v := by
  rcases v with ⟨a, b, c, d⟩
  simp only [fwht4, fwht2, scale4, Prod.mk.injEq]
  exact ⟨by omega, by omega, by omega, by omega⟩

/-- `H₂` scaled inner-product preservation: `⟨H₂ u, H₂ v⟩ = 2 ⟨u, v⟩`. -/
theorem fwht2_dot_scaled (u v : Vec2) :
    dot2 (fwht2 u) (fwht2 v) = 2 * dot2 u v := by
  rcases u with ⟨u0, u1⟩
  rcases v with ⟨v0, v1⟩
  simp only [dot2, fwht2, Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
  have h2 : ∀ x : Int, 2 * x = x + x := fun x => by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
  rw [h2, h2]
  omega

/-- `H₄` scaled inner-product preservation: `⟨H₄ u, H₄ v⟩ = 4 ⟨u, v⟩`. -/
theorem fwht4_dot_scaled (u v : Vec4) :
    dot4 (fwht4 u) (fwht4 v) = 4 * dot4 u v := by
  rcases u with ⟨u0, u1, u2, u3⟩
  rcases v with ⟨v0, v1, v2, v3⟩
  have hpair :
      dot4 (fwht4 (u0, u1, u2, u3)) (fwht4 (v0, v1, v2, v3)) =
        dot2 (fwht2 (u0 + u1, u2 + u3)) (fwht2 (v0 + v1, v2 + v3)) +
        dot2 (fwht2 (u0 - u1, u2 - u3)) (fwht2 (v0 - v1, v2 - v3)) := by
    simp only [fwht4, fwht2, dot4, dot2]
    omega
  rw [hpair, fwht2_dot_scaled, fwht2_dot_scaled]
  simp only [dot2]
  have hre :
      2 * ((u0 + u1) * (v0 + v1) + (u2 + u3) * (v2 + v3)) +
      2 * ((u0 - u1) * (v0 - v1) + (u2 - u3) * (v2 - v3)) =
      2 * (dot2 (fwht2 (u0, u1)) (fwht2 (v0, v1)) +
           dot2 (fwht2 (u2, u3)) (fwht2 (v2, v3))) := by
    simp only [dot2, fwht2]
    omega
  rw [hre, fwht2_dot_scaled, fwht2_dot_scaled]
  simp only [dot2, dot4]
  omega

/-- `H₂` scaled Parseval norm identity: `‖H₂ v‖² = 2 ‖v‖²`. -/
theorem fwht2_norm_sq (v : Vec2) :
    normSq2 (fwht2 v) = 2 * normSq2 v :=
  fwht2_dot_scaled v v

/-- `H₄` scaled Parseval norm identity: `‖H₄ v‖² = 4 ‖v‖²`. -/
theorem fwht4_norm_sq (v : Vec4) :
    normSq4 (fwht4 v) = 4 * normSq4 v :=
  fwht4_dot_scaled v v

/-- Additivity of `fwht4`: `H₄ (u + v) = H₄ u + H₄ v`. -/
theorem fwht4_linearity_add (u v : Vec4) :
    fwht4 (vec4Add u v) = vec4Add (fwht4 u) (fwht4 v) := by
  rcases u with ⟨u0, u1, u2, u3⟩
  rcases v with ⟨v0, v1, v2, v3⟩
  simp only [fwht4, fwht2, vec4Add, Prod.mk.injEq]
  exact ⟨by omega, by omega, by omega, by omega⟩

/-- Homogeneity of `fwht4`: `H₄ (k v) = k (H₄ v)`. -/
theorem fwht4_linearity_scale (k : Int) (v : Vec4) :
    fwht4 (scale4 k v) = scale4 k (fwht4 v) := by
  rcases v with ⟨a, b, c, d⟩
  simp only [fwht4, fwht2, scale4, Int.mul_add, Int.mul_sub]

/-! ## Section 7: Binary Slack-Bit Cardinality Decomposition Completeness -/

/-- Fueled binary slack-weight generator mirroring `xlc_core/verticals.py::_bounded_slack_weights`.
While `p ≤ rem`, emits `p`, subtracts `p` from `rem`, and doubles `p`;
if a positive remainder remains, appends it as the final slack weight. -/
def slackWeightsFuel : Nat → Nat → Nat → List Nat
  | 0, _, rem => if rem > 0 then [rem] else []
  | fuel + 1, p, rem =>
    if p ≤ rem then
      p :: slackWeightsFuel fuel (2 * p) (rem - p)
    else if rem > 0 then
      [rem]
    else
      []

/-- Exact binary slack-bit decomposition for capacity `m`. -/
def slackWeights (m : Nat) : List Nat :=
  slackWeightsFuel m 1 m

/-- Sum of a list of natural-number weights. -/
def listSum : List Nat → Nat
  | [] => 0
  | w :: ws => w + listSum ws

/-- Binary subset-sum representability: `k` is a sum of a subset of `ws`. -/
def canRepresent : List Nat → Nat → Prop
  | [], k => k = 0
  | w :: ws, k => canRepresent ws k ∨ (w ≤ k ∧ canRepresent ws (k - w))

/-- Contiguous interval coverage predicate: `ws` represents every `v ≤ bound`. -/
def CoversUpTo (ws : List Nat) (bound : Nat) : Prop :=
  ∀ v : Nat, v ≤ bound → canRepresent ws v

/-- Geometric sequence `[start, 2*start, ..., 2^(len-1)*start]`. -/
def pow2List : Nat → Nat → List Nat
  | _, 0 => []
  | start, len + 1 => start :: pow2List (2 * start) len

/-- Standard binary prefix `[1, 2, ..., 2^(k-1)]`. -/
def pow2Weights (k : Nat) : List Nat :=
  pow2List 1 k

private theorem slackWeightsFuel_sum : ∀ (fuel p rem : Nat),
    listSum (slackWeightsFuel fuel p rem) = rem
  | 0, _, rem => by
    unfold slackWeightsFuel
    split
    · simp [listSum]
    · simp [listSum]; omega
  | fuel + 1, p, rem => by
    unfold slackWeightsFuel
    split
    · rename_i hpr
      simp only [listSum]
      rw [slackWeightsFuel_sum fuel (2 * p) (rem - p)]
      omega
    · split
      · simp [listSum]
      · simp [listSum]; omega

/-- Exactness of total slack weight: `listSum (slackWeights m) = m`. -/
theorem slack_weights_sum_eq (m : Nat) : listSum (slackWeights m) = m :=
  slackWeightsFuel_sum m 1 m

/-- Every representable target is bounded above by the total weight sum. -/
theorem canRepresent_le_listSum : ∀ (ws : List Nat) (v : Nat),
    canRepresent ws v → v ≤ listSum ws
  | [], v, h => by
    simp only [canRepresent] at h
    simp only [listSum]
    omega
  | w :: ws, v, h => by
    simp only [listSum]
    rcases h with hskip | ⟨hw, htake⟩
    · have ih := canRepresent_le_listSum ws v hskip
      omega
    · have ih := canRepresent_le_listSum ws (v - w) htake
      omega

/-- Soundness bound: any value representable by `slackWeights m` satisfies `v ≤ m`. -/
theorem slack_weights_bounded (m v : Nat) (h : canRepresent (slackWeights m) v) :
    v ≤ m := by
  have hle := canRepresent_le_listSum (slackWeights m) v h
  rw [slack_weights_sum_eq m] at hle
  exact hle

/-- Subset-sum closure under list concatenation. -/
theorem canRepresent_append : ∀ (ws1 ws2 : List Nat) (a b : Nat),
    canRepresent ws1 a → canRepresent ws2 b → canRepresent (ws1 ++ ws2) (a + b)
  | [], ws2, a, b, h1, h2 => by
    simp only [canRepresent] at h1
    subst h1
    simpa using h2
  | w :: ws1, ws2, a, b, h1, h2 => by
    simp only [List.cons_append, canRepresent]
    rcases h1 with hskip | ⟨hw, htake⟩
    · exact Or.inl (canRepresent_append ws1 ws2 a b hskip h2)
    · refine Or.inr ⟨by omega, ?_⟩
      have heq : a + b - w = (a - w) + b := by omega
      rw [heq]
      exact canRepresent_append ws1 ws2 (a - w) b htake h2

/-- Single-step completeness extension: appending `w ≤ S + 1` extends coverage from `[0, S]` to `[0, S + w]`. -/
private theorem covers_append_singleton (ws : List Nat) (S w : Nat)
    (hcov : CoversUpTo ws S) (hw : w ≤ S + 1) :
    CoversUpTo (ws ++ [w]) (S + w) := by
  intro v hv
  by_cases hvs : v ≤ S
  · have h1 := hcov v hvs
    have h2 : canRepresent [w] 0 := Or.inl rfl
    simpa using canRepresent_append ws [w] v 0 h1 h2
  · have hwv : w ≤ v := by omega
    have h1 := hcov (v - w) (by omega)
    have h2 : canRepresent [w] w := Or.inr ⟨Nat.le_refl w, by simp [canRepresent]⟩
    have happ := canRepresent_append ws [w] (v - w) w h1 h2
    have heq : (v - w) + w = v := by omega
    rw [heq] at happ
    exact happ

private theorem covers_pow2List :
    ∀ (len : Nat) (acc : List Nat) (S p : Nat),
      p = S + 1 →
      CoversUpTo acc S →
      CoversUpTo (acc ++ pow2List p len) (S + p * (2 ^ len - 1))
  | 0, acc, S, p, _, hcov => by
    simpa [pow2List] using hcov
  | len + 1, acc, S, p, hp, hcov => by
    have hcov' : CoversUpTo (acc ++ [p]) (S + p) :=
      covers_append_singleton acc S p hcov (by omega)
    have hih := covers_pow2List len (acc ++ [p]) (S + p) (2 * p) (by omega) hcov'
    have hpow : 1 ≤ 2 ^ len := Nat.one_le_two_pow
    have heq_list : (acc ++ [p]) ++ pow2List (2 * p) len = acc ++ pow2List p (len + 1) := by
      simp [pow2List, List.append_assoc]
    have heq_bound : S + p + 2 * p * (2 ^ len - 1) = S + p * (2 ^ (len + 1) - 1) := by
      have hsub1 : 2 ^ (len + 1) - 1 = 1 + 2 * (2 ^ len - 1) := by
        have hstep : 2 ^ (len + 1) = 2 ^ len * 2 := Nat.pow_succ 2 len
        omega
      rw [hsub1, Nat.mul_add, Nat.mul_one]
      have hassoc : p * (2 * (2 ^ len - 1)) = 2 * p * (2 ^ len - 1) := by
        rw [← Nat.mul_assoc, Nat.mul_comm p 2]
      rw [hassoc, Nat.add_assoc]
    rw [heq_list, heq_bound] at hih
    exact hih

/-- Binary prefix completeness: powers `[1, 2, ..., 2^(k-1)]` represent every `v ≤ 2^k - 1`. -/
theorem binary_prefix_complete (k v : Nat) (hv : v ≤ 2 ^ k - 1) :
    canRepresent (pow2Weights k) v := by
  have h0 : CoversUpTo [] 0 := fun u hu => by
    have : u = 0 := by omega
    subst this
    rfl
  have hcov := covers_pow2List k [] 0 1 rfl h0
  simpa [pow2Weights] using hcov v (by simpa using hv)

private theorem covers_slackWeightsFuel :
    ∀ (fuel : Nat) (acc : List Nat) (S p rem : Nat),
      p = S + 1 →
      rem ≤ fuel →
      CoversUpTo acc S →
      CoversUpTo (acc ++ slackWeightsFuel fuel p rem) (S + rem)
  | 0, acc, S, _, rem, _, hfuel, hcov => by
    have hr : rem = 0 := by omega
    subst hr
    simpa [slackWeightsFuel] using hcov
  | fuel + 1, acc, S, p, rem, hp, hfuel, hcov => by
    unfold slackWeightsFuel
    split
    · rename_i hpr
      have hcov' : CoversUpTo (acc ++ [p]) (S + p) :=
        covers_append_singleton acc S p hcov (by omega)
      have hih := covers_slackWeightsFuel fuel (acc ++ [p]) (S + p) (2 * p) (rem - p)
        (by omega) (by omega) hcov'
      have heq1 : (acc ++ [p]) ++ slackWeightsFuel fuel (2 * p) (rem - p) =
                  acc ++ (p :: slackWeightsFuel fuel (2 * p) (rem - p)) := by
        simp [List.append_assoc]
      have heq2 : S + p + (rem - p) = S + rem := by omega
      rw [heq1, heq2] at hih
      exact hih
    · rename_i hnpr
      split
      · exact covers_append_singleton acc S rem hcov (by omega)
      · rename_i hnrem
        have hr : rem = 0 := by omega
        subst hr
        simpa using hcov

/-- Completeness of binary slack-bit decomposition: every `k ≤ m` is representable by `slackWeights m`. -/
theorem slack_weights_complete (m k : Nat) (hk : k ≤ m) :
    canRepresent (slackWeights m) k := by
  have h0 : CoversUpTo [] 0 := fun u hu => by
    have : u = 0 := by omega
    subst this
    rfl
  have hcov := covers_slackWeightsFuel m [] 0 1 m rfl (Nat.le_refl m) h0
  simpa [slackWeights] using hcov k (by simpa using hk)

/-! ## Section 8: Tropical Semiring Laws & 2×2 Symplectic Shear Area Conservation -/

/-! ### 8A. Tropical `(min, +)` Semiring on `Int` -/

/-- Tropical addition on `Int`: `min a b`. -/
def tropAdd (a b : Int) : Int := min a b

/-- Tropical multiplication on `Int`: `a + b`. -/
def tropMul (a b : Int) : Int := a + b

/-- Commutativity of tropical addition: `min a b = min b a`. -/
theorem tropical_add_comm (a b : Int) : tropAdd a b = tropAdd b a := by
  simp only [tropAdd, Int.min_def]
  split <;> split <;> omega

/-- Associativity of tropical addition: `min (min a b) c = min a (min b c)`. -/
theorem tropical_add_assoc (a b c : Int) :
    tropAdd (tropAdd a b) c = tropAdd a (tropAdd b c) := by
  simp only [tropAdd, Int.min_def]
  repeat (first | split | omega)

/-- Idempotence of tropical addition: `min a a = a`. -/
theorem tropical_add_idem (a : Int) : tropAdd a a = a := by
  simp only [tropAdd, Int.min_def]
  split <;> omega

/-- Associativity of tropical multiplication: `(a + b) + c = a + (b + c)`. -/
theorem tropical_mul_assoc (a b c : Int) :
    tropMul (tropMul a b) c = tropMul a (tropMul b c) := by
  unfold tropMul
  omega

/-- Commutativity of tropical multiplication: `a + b = b + a`. -/
theorem tropical_mul_comm (a b : Int) : tropMul a b = tropMul b a := by
  unfold tropMul
  omega

/-- Left distributivity: `a + min b c = min (a + b) (a + c)`. -/
theorem tropical_left_distrib (a b c : Int) :
    tropMul a (tropAdd b c) = tropAdd (tropMul a b) (tropMul a c) := by
  simp only [tropAdd, tropMul, Int.min_def]
  split <;> split <;> omega

/-- Right distributivity: `min a b + c = min (a + c) (b + c)`. -/
theorem tropical_right_distrib (a b c : Int) :
    tropMul (tropAdd a b) c = tropAdd (tropMul a c) (tropMul b c) := by
  simp only [tropAdd, tropMul, Int.min_def]
  split <;> split <;> omega

/-- Monotonicity of Floyd-Warshall tropical relaxation `min d (b + c)`. -/
theorem tropical_triangle_monotone (d1 d2 b1 b2 c1 c2 : Int)
    (hd : d1 ≤ d2) (hb : b1 ≤ b2) (hc : c1 ≤ c2) :
    tropAdd d1 (tropMul b1 c1) ≤ tropAdd d2 (tropMul b2 c2) := by
  simp only [tropAdd, tropMul, Int.min_def]
  split <;> split <;> omega

/-! ### 8B. 2×2 Symplectic Shear Determinant-1 Area Conservation -/

/-- 2×2 integer matrix representing a linearized phase-space map on `(q, p)`. -/
structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int

/-- 2×2 integer identity matrix. -/
def Mat2.id : Mat2 := ⟨1, 0, 0, 1⟩

/-- 2×2 integer matrix multiplication. -/
def Mat2.mul (M N : Mat2) : Mat2 :=
  ⟨M.a * N.a + M.b * N.c, M.a * N.b + M.b * N.d,
   M.c * N.a + M.d * N.c, M.c * N.b + M.d * N.d⟩

/-- Determinant `a*d - b*c` (signed phase-space area factor). -/
def Mat2.det (M : Mat2) : Int :=
  M.a * M.d - M.b * M.c

/-- Drift shear `(q, p) ↦ (q + dt * p, p)`. -/
def driftShear (dt : Int) : Mat2 := ⟨1, dt, 0, 1⟩

/-- Kick shear `(q, p) ↦ (q, p + k * q)`. -/
def kickShear (k : Int) : Mat2 := ⟨1, 0, k, 1⟩

/-- Störmer-Verlet drift-kick-drift step matrix. -/
def verletStep (dt k : Int) : Mat2 :=
  Mat2.mul (driftShear dt) (Mat2.mul (kickShear k) (driftShear dt))

/-- Composition of a sequence of 2×2 phase-space transfer matrices. -/
def mat2Compose : List Mat2 → Mat2
  | [] => Mat2.id
  | M :: Ms => Mat2.mul M (mat2Compose Ms)

private theorem int_mul4_swap_mid (x y z w : Int) :
    (x * y) * (z * w) = (x * z) * (y * w) := by
  rw [Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm y z w]

/-- Multiplicativity of the 2×2 determinant: `det (M N) = det M * det N`. -/
theorem mat2_det_mul (M N : Mat2) :
    (Mat2.mul M N).det = M.det * N.det := by
  rcases M with ⟨a1, b1, c1, d1⟩
  rcases N with ⟨a2, b2, c2, d2⟩
  simp only [Mat2.mul, Mat2.det, Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
  have h1 : (a1 * a2) * (c1 * b2) = (a1 * b2) * (c1 * a2) := by
    rw [int_mul4_swap_mid a1 a2 c1 b2, int_mul4_swap_mid a1 b2 c1 a2,
        Int.mul_assoc, Int.mul_assoc, Int.mul_comm a2 b2]
  have h2 : (b1 * c2) * (d1 * d2) = (b1 * d2) * (d1 * c2) := by
    rw [int_mul4_swap_mid b1 c2 d1 d2, int_mul4_swap_mid b1 d2 d1 c2,
        Int.mul_assoc, Int.mul_assoc, Int.mul_comm c2 d2]
  have h3 : (a1 * a2) * (d1 * d2) = (a1 * d1) * (a2 * d2) :=
    int_mul4_swap_mid a1 a2 d1 d2
  have h4 : (b1 * c2) * (c1 * b2) = (b1 * c1) * (b2 * c2) := by
    rw [int_mul4_swap_mid b1 c2 c1 b2, Int.mul_comm c2 b2]
  have h5 : (a1 * b2) * (d1 * c2) = (a1 * d1) * (b2 * c2) :=
    int_mul4_swap_mid a1 b2 d1 c2
  have h6 : (b1 * d2) * (c1 * a2) = (b1 * c1) * (a2 * d2) := by
    rw [int_mul4_swap_mid b1 d2 c1 a2, Int.mul_comm d2 a2]
  rw [h1, h2, h3, h4, h5, h6]
  omega

/-- Every drift shear preserves phase-space area (`det = 1`). -/
theorem driftShear_det_one (dt : Int) : (driftShear dt).det = 1 := by
  simp [driftShear, Mat2.det]

/-- Every kick shear preserves phase-space area (`det = 1`). -/
theorem kickShear_det_one (k : Int) : (kickShear k).det = 1 := by
  simp [kickShear, Mat2.det]

/-- Every Störmer-Verlet drift-kick-drift step preserves phase-space area (`det = 1`). -/
theorem verlet_step_det_one (dt k : Int) : (verletStep dt k).det = 1 := by
  rw [verletStep, mat2_det_mul, mat2_det_mul, driftShear_det_one, kickShear_det_one]
  rfl

/-- Composition of any finite sequence of area-preserving steps preserves `det = 1`. -/
theorem symplectic_composition_det_one :
    ∀ (steps : List Mat2), (∀ M ∈ steps, M.det = 1) → (mat2Compose steps).det = 1
  | [], _ => by decide
  | M :: Ms, h => by
    simp only [mat2Compose]
    rw [mat2_det_mul]
    have hM : M.det = 1 := h M (List.mem_cons.mpr (Or.inl rfl))
    have hMs : (mat2Compose Ms).det = 1 :=
      symplectic_composition_det_one Ms (fun N hN => h N (List.mem_cons.mpr (Or.inr hN)))
    rw [hM, hMs]
    rfl

/-! ## Section 9: Mersenne-61 Canonical Reduction, QUBO Tie-Breaking Invariance & FWHT-`2^k` Orthogonality -/

/-! ### 9A. Mersenne-61 Canonical Bit-Fold Reduction (`IN010`) -/

/-- Natural-number Mersenne prime modulus `2^61 - 1 = 2305843009213693951`. -/
def M61 : Nat := 2 ^ 61 - 1

theorem M61_pos : 0 < M61 := by
  decide

/-- Single-fold Mersenne-61 canonical reduction matching C99 `xeno_mod61`. -/
def mod61Reduce (x : Nat) : Nat :=
  let s := (x &&& M61) + (x >>> 61)
  if s ≥ M61 then s - M61 else s

private theorem M61_two_pow_eq : 2 ^ 61 = M61 + 1 := by
  have h : 1 ≤ 2 ^ 61 := Nat.one_le_two_pow
  unfold M61
  omega

private theorem testBit_two_pow_sub_one_pure :
    ∀ (n i : Nat), (2 ^ n - 1).testBit i = decide (i < n)
  | 0, i => by
    simp [Nat.zero_testBit]
  | n + 1, 0 => by
    have hpow : 1 ≤ 2 ^ n := Nat.one_le_two_pow
    have hdecomp : 2 ^ (n + 1) - 1 = 2 * (2 ^ n - 1) + 1 := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ n) 2]
      omega
    rw [hdecomp, Nat.testBit_zero]
    have hmod : (2 * (2 ^ n - 1) + 1) % 2 = 1 := by omega
    rw [hmod]
    simp
  | n + 1, i + 1 => by
    have hpow : 1 ≤ 2 ^ n := Nat.one_le_two_pow
    have hdecomp : 2 ^ (n + 1) - 1 = 2 * (2 ^ n - 1) + 1 := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ n) 2]
      omega
    rw [hdecomp, Nat.testBit_succ]
    have hdiv : (2 * (2 ^ n - 1) + 1) / 2 = 2 ^ n - 1 := by omega
    rw [hdiv, testBit_two_pow_sub_one_pure n i]
    by_cases h : i < n
    · rw [decide_eq_true h, decide_eq_true (Nat.succ_lt_succ h)]
    · rw [decide_eq_false h, decide_eq_false (fun h' => h (Nat.lt_of_succ_lt_succ h'))]

private theorem and_two_pow_sub_one_eq_mod (x n : Nat) :
    x &&& (2 ^ n - 1) = x % 2 ^ n := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, testBit_two_pow_sub_one_pure, Nat.testBit_mod_two_pow, Bool.and_comm]

private theorem two_pow_64_eq : 2 ^ 64 = 2 ^ 61 * 8 := by
  have h : (64 : Nat) = 61 + 3 := by decide
  rw [h, Nat.pow_add]

/-- Canonical range bound: for every `x < 2^64`, `mod61Reduce x < M61`. -/
theorem mod61Reduce_lt (x : Nat) (hx : x < 2 ^ 64) : mod61Reduce x < M61 := by
  unfold mod61Reduce
  have hlo : x &&& M61 = x % 2 ^ 61 := and_two_pow_sub_one_eq_mod x 61
  have hhi : x >>> 61 = x / 2 ^ 61 := Nat.shiftRight_eq_div_pow x 61
  rw [hlo, hhi]
  dsimp only
  have hpow_pos : 0 < 2 ^ 61 :=
    Nat.lt_of_lt_of_le (by decide : 0 < 1) Nat.one_le_two_pow
  have hlo_lt : x % 2 ^ 61 < 2 ^ 61 := Nat.mod_lt x hpow_pos
  have hlo_le : x % 2 ^ 61 ≤ M61 := by
    rw [M61_two_pow_eq] at hlo_lt
    exact Nat.le_of_lt_succ hlo_lt
  have hhi_lt : x / 2 ^ 61 < 8 := by
    rw [two_pow_64_eq] at hx
    rcases Nat.lt_or_ge (x / 2 ^ 61) 8 with hlt | hge
    · exact hlt
    · exfalso
      have hmul : 2 ^ 61 * 8 ≤ 2 ^ 61 * (x / 2 ^ 61) := Nat.mul_le_mul_left (2 ^ 61) hge
      have hdm : 2 ^ 61 * (x / 2 ^ 61) ≤ x := Nat.mul_div_le x (2 ^ 61)
      exact Nat.not_lt_of_ge (Nat.le_trans hmul hdm) hx
  have hm_gt : 8 < M61 := by decide
  have hhi_lt_m : x / 2 ^ 61 < M61 := Nat.lt_trans hhi_lt hm_gt
  by_cases hge : x % 2 ^ 61 + x / 2 ^ 61 ≥ M61
  · rw [if_pos hge]
    exact Nat.sub_lt_left_of_lt_add hge (Nat.add_lt_add_of_le_of_lt hlo_le hhi_lt_m)
  · rw [if_neg hge]
    exact Nat.lt_of_not_ge hge

/-- Congruence preservation: `mod61Reduce x % M61 = x % M61` for all `x : Nat`. -/
theorem mod61Reduce_mod_eq (x : Nat) : mod61Reduce x % M61 = x % M61 := by
  unfold mod61Reduce
  have hlo : x &&& M61 = x % 2 ^ 61 := and_two_pow_sub_one_eq_mod x 61
  have hhi : x >>> 61 = x / 2 ^ 61 := Nat.shiftRight_eq_div_pow x 61
  rw [hlo, hhi]
  dsimp only
  have hs_mod : (x % 2 ^ 61 + x / 2 ^ 61) % M61 = x % M61 := by
    have hdecomp : x = (x % 2 ^ 61 + x / 2 ^ 61) + M61 * (x / 2 ^ 61) := by
      have hdm : 2 ^ 61 * (x / 2 ^ 61) + x % 2 ^ 61 = x := Nat.div_add_mod x (2 ^ 61)
      have hmul : 2 ^ 61 * (x / 2 ^ 61) = M61 * (x / 2 ^ 61) + x / 2 ^ 61 := by
        rw [M61_two_pow_eq, Nat.add_mul, Nat.one_mul]
      rw [hmul] at hdm
      omega
    have hstep : ((x % 2 ^ 61 + x / 2 ^ 61) + M61 * (x / 2 ^ 61)) % M61 =
        (x % 2 ^ 61 + x / 2 ^ 61) % M61 :=
      Nat.add_mul_mod_self_left (x % 2 ^ 61 + x / 2 ^ 61) M61 (x / 2 ^ 61)
    rw [← hdecomp] at hstep
    exact hstep.symm
  split
  · rename_i hge
    rw [← Nat.mod_eq_sub_mod hge, hs_mod]
  · exact hs_mod

/-- Exact equality corollary for 64-bit inputs: `mod61Reduce x = x % M61`. -/
theorem mod61Reduce_eq_mod (x : Nat) (hx : x < 2 ^ 64) : mod61Reduce x = x % M61 := by
  have hlt := mod61Reduce_lt x hx
  have hmod := mod61Reduce_mod_eq x
  rw [Nat.mod_eq_of_lt hlt] at hmod
  exact hmod

/-! ### 9B. Canonical QUBO Tie-Breaking Invariance (`IM010`) -/

/-- Canonical QUBO candidate selector over `(score, bitmask)`.
Higher score wins; exact score ties break by smaller bitmask. -/
def pickBest (a b : Int × Nat) : Int × Nat :=
  if b.1 > a.1 then b
  else if b.1 < a.1 then a
  else if b.2 < a.2 then b
  else a

/-- Total order underlying `pickBest`: higher score first, smaller bitmask on ties. -/
private abbrev betterLe (a b : Int × Nat) : Prop :=
  b.1 < a.1 ∨ (b.1 = a.1 ∧ a.2 ≤ b.2)

private theorem pickBest_eq_betterLe (a b : Int × Nat) :
    pickBest a b = if betterLe a b then a else b := by
  unfold pickBest betterLe
  rcases a with ⟨sa, ma⟩
  rcases b with ⟨sb, mb⟩
  dsimp only
  by_cases h1 : sb > sa
  · rw [if_pos h1, if_neg (by omega)]
  · rw [if_neg h1]
    by_cases h2 : sb < sa
    · rw [if_pos h2, if_pos (Or.inl h2)]
    · rw [if_neg h2]
      have hEq : sb = sa := by omega
      by_cases h3 : mb < ma
      · rw [if_pos h3, if_neg (by omega)]
      · rw [if_neg h3, if_pos (Or.inr ⟨hEq, by omega⟩)]

private theorem betterLe_refl (a : Int × Nat) : betterLe a a :=
  Or.inr ⟨rfl, Nat.le_refl a.2⟩

private theorem betterLe_antisymm {a b : Int × Nat}
    (hab : betterLe a b) (hba : betterLe b a) : a = b := by
  rcases a with ⟨sa, ma⟩
  rcases b with ⟨sb, mb⟩
  unfold betterLe at hab hba
  dsimp only at hab hba
  have hs : sa = sb := by omega
  have hm : ma = mb := by omega
  rw [hs, hm]

private theorem betterLe_trans {a b c : Int × Nat}
    (hab : betterLe a b) (hbc : betterLe b c) : betterLe a c := by
  rcases a with ⟨sa, ma⟩
  rcases b with ⟨sb, mb⟩
  rcases c with ⟨sc, mc⟩
  dsimp only [betterLe] at hab hbc ⊢
  rcases hab with hab1 | ⟨habEq, hab2⟩
  · rcases hbc with hbc1 | ⟨hbcEq, _⟩
    · exact Or.inl (Int.lt_trans hbc1 hab1)
    · rw [hbcEq]; exact Or.inl hab1
  · rcases hbc with hbc1 | ⟨hbcEq, hbc2⟩
    · rw [← habEq]; exact Or.inl hbc1
    · exact Or.inr ⟨hbcEq.trans habEq, Nat.le_trans hab2 hbc2⟩

private theorem betterLe_total (a b : Int × Nat) : betterLe a b ∨ betterLe b a := by
  rcases a with ⟨sa, ma⟩
  rcases b with ⟨sb, mb⟩
  dsimp only [betterLe]
  rcases Int.lt_trichotomy sb sa with hlt | heq | hgt
  · exact Or.inl (Or.inl hlt)
  · rcases Nat.lt_or_ge ma mb with hm | hm
    · exact Or.inl (Or.inr ⟨heq, Nat.le_of_lt hm⟩)
    · exact Or.inr (Or.inr ⟨heq.symm, hm⟩)
  · exact Or.inr (Or.inl hgt)

/-- Commutativity of canonical QUBO tie-breaking. -/
theorem pickBest_comm (a b : Int × Nat) : pickBest a b = pickBest b a := by
  rw [pickBest_eq_betterLe a b, pickBest_eq_betterLe b a]
  by_cases hab : betterLe a b <;> by_cases hba : betterLe b a
  · rw [if_pos hab, if_pos hba]; exact betterLe_antisymm hab hba
  · rw [if_pos hab, if_neg hba]
  · rw [if_neg hab, if_pos hba]
  · exact False.elim ((betterLe_total a b).elim hab hba)

/-- Associativity of canonical QUBO tie-breaking. -/
theorem pickBest_assoc (a b c : Int × Nat) :
    pickBest (pickBest a b) c = pickBest a (pickBest b c) := by
  rw [pickBest_eq_betterLe a b, pickBest_eq_betterLe b c]
  by_cases hab : betterLe a b <;> by_cases hbc : betterLe b c
  · rw [if_pos hab, if_pos hbc, pickBest_eq_betterLe a c, pickBest_eq_betterLe a b,
        if_pos (betterLe_trans hab hbc), if_pos hab]
  · rw [if_pos hab, if_neg hbc]
  · have hba : betterLe b a := (betterLe_total a b).resolve_left hab
    rw [if_neg hab, if_pos hbc, pickBest_eq_betterLe b c, pickBest_eq_betterLe a b,
        if_pos hbc, if_neg hab]
  · have hba : betterLe b a := (betterLe_total a b).resolve_left hab
    have hcb : betterLe c b := (betterLe_total b c).resolve_left hbc
    have hca : betterLe c a := betterLe_trans hcb hba
    rw [if_neg hab, if_neg hbc, pickBest_eq_betterLe b c, pickBest_eq_betterLe a c,
        if_neg hbc]
    by_cases hac : betterLe a c
    · rw [if_pos hac]; exact (betterLe_antisymm hac hca).symm
    · rw [if_neg hac]

/-- Idempotence of canonical QUBO tie-breaking. -/
theorem pickBest_idem (a : Int × Nat) : pickBest a a = a := by
  rw [pickBest_eq_betterLe a a, if_pos (betterLe_refl a)]

/-- Canonical `pickBest` never lowers the score compared to either operand. -/
theorem pickBest_score_ge_left (a b : Int × Nat) : a.1 ≤ (pickBest a b).1 := by
  rw [pickBest_eq_betterLe a b]
  by_cases hab : betterLe a b
  · rw [if_pos hab]; exact Int.le_refl a.1
  · rw [if_neg hab]
    have hba : betterLe b a := (betterLe_total a b).resolve_left hab
    unfold betterLe at hba
    omega

theorem pickBest_score_ge_right (a b : Int × Nat) : b.1 ≤ (pickBest a b).1 := by
  rw [pickBest_comm]
  exact pickBest_score_ge_left b a

/-- Order-independence of folding `pickBest` over any permutation of candidates:
the optimal score and canonical winning bitmask are invariant to branch traversal order. -/
theorem fold_pickBest_perm_invariant {xs ys : List (Int × Nat)}
    (hp : xs.Perm ys) (init : Int × Nat) :
    xs.foldl pickBest init = ys.foldl pickBest init := by
  induction hp generalizing init with
  | nil => rfl
  | cons x _ ih =>
    simp only [List.foldl_cons]
    exact ih (pickBest init x)
  | swap x y l =>
    simp only [List.foldl_cons]
    have hstep : pickBest (pickBest init y) x = pickBest (pickBest init x) y := by
      rw [pickBest_assoc, pickBest_comm y x, ← pickBest_assoc]
    rw [hstep]
  | trans _ _ ih1 ih2 =>
    exact (ih1 init).trans (ih2 init)

/-! ### 9C. Inductive FWHT-`2^k` Orthogonality (`N082`) -/

/-- Sum of squared entries of an integer vector. -/
def sumSq : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSq xs

theorem sumSq_append : ∀ (a b : List Int), sumSq (a ++ b) = sumSq a + sumSq b
  | [], b => by simp [sumSq]
  | x :: xs, b => by
    simp only [List.cons_append, sumSq, sumSq_append xs b]
    omega

private theorem sumSq_take_drop (m : Nat) (v : List Int) :
    sumSq (v.take m) + sumSq (v.drop m) = sumSq v := by
  rw [← sumSq_append, List.take_append_drop]

private theorem butterfly_energy_pair (x y : Int) :
    (x + y) * (x + y) + (x - y) * (x - y) = 2 * (x * x + y * y) := by
  simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
  have hcomm : y * x = x * y := Int.mul_comm y x
  have h2a : 2 * (x * x) = x * x + x * x := by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
  have h2b : 2 * (y * y) = y * y + y * y := by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]
  rw [hcomm, h2a, h2b]
  omega

private theorem sumSq_zipWith_add_sub :
    ∀ (a b : List Int), a.length = b.length →
      sumSq (List.zipWith (· + ·) a b) + sumSq (List.zipWith (· - ·) a b) =
        2 * (sumSq a + sumSq b)
  | [], [], _ => by simp [sumSq]
  | x :: xs, y :: ys, hlen => by
    have htail_len : xs.length = ys.length := by simp at hlen; omega
    have hih := sumSq_zipWith_add_sub xs ys htail_len
    have hpair := butterfly_energy_pair x y
    simp only [List.zipWith_cons_cons, sumSq]
    simp only [Int.mul_add] at hpair hih ⊢
    omega

/-- Unnormalized inductive `2^k`-point Fast Walsh-Hadamard transform `H_{2^k} = H_2 ⊗ H_{2^{k-1}}`. -/
def fwhtPow2 : Nat → List Int → List Int
  | 0, v => v
  | k + 1, v =>
    let half := 2 ^ k
    let fu := fwhtPow2 k (v.take half)
    let fw := fwhtPow2 k (v.drop half)
    List.zipWith (· + ·) fu fw ++ List.zipWith (· - ·) fu fw

private theorem two_pow_succ_add (k : Nat) : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
  rw [Nat.pow_succ, Nat.mul_two]

/-- Length preservation for `fwhtPow2`: maps length `2^k` vectors to length `2^k`. -/
theorem fwhtPow2_length : ∀ (k : Nat) (v : List Int),
    v.length = 2 ^ k → (fwhtPow2 k v).length = 2 ^ k
  | 0, v, hv => hv
  | k + 1, v, hv => by
    unfold fwhtPow2
    have hsucc : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := two_pow_succ_add k
    have htake : (v.take (2 ^ k)).length = 2 ^ k := by
      rw [List.length_take, hv, hsucc]; omega
    have hdrop : (v.drop (2 ^ k)).length = 2 ^ k := by
      rw [List.length_drop, hv, hsucc]; omega
    have hfu : (fwhtPow2 k (v.take (2 ^ k))).length = 2 ^ k := fwhtPow2_length k _ htake
    have hfw : (fwhtPow2 k (v.drop (2 ^ k))).length = 2 ^ k := fwhtPow2_length k _ hdrop
    simp only [List.length_append, List.length_zipWith, hfu, hfw, Nat.min_self, ← hsucc]

/-- Inductive `FWHT-2^k` scaled Parseval energy conservation for all `k : Nat`:
`sumSq (fwhtPow2 k v) = 2^k * sumSq v`. -/
theorem fwhtPow2_energy_scale : ∀ (k : Nat) (v : List Int),
    v.length = 2 ^ k →
    sumSq (fwhtPow2 k v) = ((2 ^ k : Nat) : Int) * sumSq v
  | 0, v, _ => by
    simp [fwhtPow2]
  | k + 1, v, hv => by
    unfold fwhtPow2
    have hsucc : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := two_pow_succ_add k
    have htake : (v.take (2 ^ k)).length = 2 ^ k := by
      rw [List.length_take, hv, hsucc]; omega
    have hdrop : (v.drop (2 ^ k)).length = 2 ^ k := by
      rw [List.length_drop, hv, hsucc]; omega
    have hfu_len : (fwhtPow2 k (v.take (2 ^ k))).length = 2 ^ k := fwhtPow2_length k _ htake
    have hfw_len : (fwhtPow2 k (v.drop (2 ^ k))).length = 2 ^ k := fwhtPow2_length k _ hdrop
    rw [sumSq_append,
        sumSq_zipWith_add_sub _ _ (hfu_len.trans hfw_len.symm),
        fwhtPow2_energy_scale k (v.take (2 ^ k)) htake,
        fwhtPow2_energy_scale k (v.drop (2 ^ k)) hdrop,
        ← Int.mul_add,
        sumSq_take_drop (2 ^ k) v,
        ← Int.mul_assoc]
    have hpow_cast : (2 : Int) * ((2 ^ k : Nat) : Int) = ((2 ^ (k + 1) : Nat) : Int) := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2]
      push_cast
      rfl
    rw [hpow_cast]

/-- Instantiation certifying `group=64` (`k = 6`, `2^6 = 64`). -/
theorem fwht64_energy_scale (v : List Int) (hv : v.length = 64) :
    sumSq (fwhtPow2 6 v) = 64 * sumSq v := by
  exact fwhtPow2_energy_scale 6 v hv

/-! ## Section 10: AnchorKV DP Bellman Optimality (`IN001`) -/

/-- Minimum of `f t` over all `t` with `0 ≤ t ≤ m`. -/
def minOver : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | m + 1, f => Nat.min (minOver m f) (f (m + 1))

theorem minOver_le : ∀ (m t : Nat) (f : Nat → Nat), t ≤ m → minOver m f ≤ f t
  | 0, t, f, ht => by
    have : t = 0 := by omega
    subst this
    exact Nat.le_refl (f 0)
  | m + 1, t, f, ht => by
    unfold minOver
    by_cases heq : t = m + 1
    · subst heq
      exact Nat.min_le_right _ _
    · exact Nat.le_trans (Nat.min_le_left _ _) (minOver_le m t f (by omega))

/-- Total cost of an ordered sequence of partition boundaries `[p₀, p₁, ..., pₘ]`. -/
def partCost (segCost : Nat → Nat → Nat) : List Nat → Nat
  | [] => 0
  | [_] => 0
  | a :: b :: rest => segCost a b + partCost segCost (b :: rest)

/-- Predicate asserting a list of partition boundaries is non-decreasing. -/
def isNonDecreasing : List Nat → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => a ≤ b ∧ isNonDecreasing (b :: rest)

/-- Validity predicate for `inner` cut points partitioning `[lo, hi]`. -/
def ValidPartition (lo hi : Nat) (inner : List Nat) : Prop :=
  isNonDecreasing (lo :: inner ++ [hi])

/-- Bellman optimal DP cost for partitioning `[0, len]` using `k` cut points. -/
def dpOpt (segCost : Nat → Nat → Nat) : Nat → Nat → Nat
  | 0, len => segCost 0 len
  | k + 1, len => minOver len (fun t => dpOpt segCost k t + segCost t len)

private theorem partCost_append_two (segCost : Nat → Nat → Nat) :
    ∀ (xs : List Nat) (t n : Nat),
      partCost segCost (xs ++ [t, n]) = partCost segCost (xs ++ [t]) + segCost t n
  | [], t, n => by
    simp [partCost]
  | [a], t, n => by
    simp [partCost]
  | a :: b :: rest, t, n => by
    have hih := partCost_append_two segCost (b :: rest) t n
    simp only [List.cons_append, partCost] at hih ⊢
    rw [hih, Nat.add_assoc]

private theorem validPartition_snoc_inv :
    ∀ (xs : List Nat) (t n : Nat),
      isNonDecreasing (xs ++ [t, n]) → isNonDecreasing (xs ++ [t]) ∧ t ≤ n
  | [], t, n, h => by
    simp only [List.nil_append, isNonDecreasing] at h ⊢
    exact ⟨trivial, h.1⟩
  | [a], t, n, h => by
    simp only [List.cons_append, List.nil_append, isNonDecreasing] at h ⊢
    exact ⟨⟨h.1, trivial⟩, h.2.1⟩
  | a :: b :: rest, t, n, h => by
    simp only [List.cons_append, isNonDecreasing] at h ⊢
    have hih := validPartition_snoc_inv (b :: rest) t n h.2
    exact ⟨⟨h.1, hih.1⟩, hih.2⟩

private theorem anchorkv_dp_le_partition_rev (segCost : Nat → Nat → Nat) :
    ∀ (k n : Nat) (inner : List Nat),
      inner.length = k →
      ValidPartition 0 n inner →
      dpOpt segCost k n ≤ partCost segCost (0 :: inner ++ [n])
  | 0, _, [], _, _ => Nat.le_refl _
  | 0, _, _ :: _, hlen, _ => nomatch hlen
  | k + 1, n, inner, hlen, hvalid => by
    cases hr : inner.reverse with
    | nil =>
      have h0 : inner.length = 0 := by
        rw [← List.length_reverse, hr]
        rfl
      rw [h0] at hlen
      exact nomatch hlen
    | cons t revPrefix =>
      have hinner : inner = revPrefix.reverse ++ [t] := by
        have hrev := List.reverse_reverse inner
        rw [hr, List.reverse_cons] at hrev
        exact hrev.symm
      have hpre_len : revPrefix.reverse.length = k := by
        rw [hinner, List.length_append] at hlen
        exact Nat.succ.inj hlen
      have hform : (0 :: inner ++ [n]) = ((0 :: revPrefix.reverse) ++ [t, n]) := by
        rw [hinner, List.cons_append, List.cons_append, List.append_assoc]
        rfl
      have hvalid_split : isNonDecreasing ((0 :: revPrefix.reverse) ++ [t]) ∧ t ≤ n := by
        unfold ValidPartition at hvalid
        rw [hform] at hvalid
        exact validPartition_snoc_inv (0 :: revPrefix.reverse) t n hvalid
      have hpre_valid : ValidPartition 0 t revPrefix.reverse := hvalid_split.1
      have hih : dpOpt segCost k t ≤ partCost segCost (0 :: revPrefix.reverse ++ [t]) :=
        anchorkv_dp_le_partition_rev segCost k t revPrefix.reverse hpre_len hpre_valid
      have hbell : dpOpt segCost (k + 1) n ≤ dpOpt segCost k t + segCost t n :=
        minOver_le n t (fun s => dpOpt segCost k s + segCost s n) hvalid_split.2
      have hcost : partCost segCost (0 :: inner ++ [n]) =
          partCost segCost (0 :: revPrefix.reverse ++ [t]) + segCost t n := by
        rw [hform, partCost_append_two]
      rw [hcost]
      exact Nat.le_trans hbell (Nat.add_le_add_right hih (segCost t n))

/-- AnchorKV DP Bellman optimality (`IN001`): `dpOpt` is at most the cost of EVERY
valid `k`-cut partition of `[0, n]`. -/
theorem anchorkv_dp_le_partition (segCost : Nat → Nat → Nat)
    (k n : Nat) (inner : List Nat)
    (hlen : inner.length = k)
    (hvalid : ValidPartition 0 n inner) :
    dpOpt segCost k n ≤ partCost segCost (0 :: inner ++ [n]) :=
  anchorkv_dp_le_partition_rev segCost k n inner hlen hvalid

/-- Monotonicity in the cut budget `k`: adding one extra cut never increases the
optimal cost when zero-length trailing segments have zero cost (`segCost n n = 0`). -/
theorem anchorkv_dp_monotone_k (segCost : Nat → Nat → Nat)
    (k n : Nat) (hzero : segCost n n = 0) :
    dpOpt segCost (k + 1) n ≤ dpOpt segCost k n := by
  have h := minOver_le n n (fun t => dpOpt segCost k t + segCost t n) (Nat.le_refl n)
  dsimp only at h
  simp only [dpOpt]
  rw [hzero, Nat.add_zero] at h
  exact h

end XenoMind

