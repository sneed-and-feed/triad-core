/-!
# TriadFixedPoint — Zero-Mathlib Constructive Lean 4.36 Specification

Purely constructive, zero-Mathlib formalization of:
1. 32D Cayley-Dickson Pathion `Q8.8` algebra (`cdBasisSign`, recursive doubling
   `cdMulRecAux` vs. sign-table bilinear sum `cdMulTableAux`, exact equivalence
   for every dimension `2^n`, conjugate involution, `i64` accumulator overflow
   freedom `32 * 32768^2 = 34,359,738,368 < 2^63 - 1`, and saturating/wrapping
   `Q8.8` narrowing semantics).
2. Static SRAM arena byte-disjointness & alignment for all three Triad arenas:
   - `TriadUniversalArena` (24 partitions, 64B-aligned, `894,912 B <= 1,258,291 B`)
   - `TrackerStateArena` (15 fields, 64B struct/ring alignment, `677,952 B <= 1,572,864 B`)
   - `LOBStateArena` (24 regions, 64B struct alignment, `254,720 B <= 1,572,864 B`)
3. Pure-integer 3-point discrete Morse strict-extremum equivalence and 4-state
   causal transition machine (`NOMINAL`, `PENDING_IMPULSE`, `STEP_MANEUVER`,
   `GLINT_REJECTED`).

License: CC0-1.0 (Public Domain)
-/

namespace TriadFixedPoint

/-! ## Section 1: Cayley-Dickson Basis Sign & Power-of-Two XOR Algebra -/

/-- Structurally recursive Cayley-Dickson basis multiplication sign `sigma(i, j) in {-1, +1}`
on dimension `2^n`, matching `triad_core_rs::pathion::cd_basis_sign(1 << n, i, j)`. -/
def cdBasisSignPow2 : (n : Nat) → Nat → Nat → Int
  | 0, _, _ => 1
  | n + 1, i, j =>
    let h := 2 ^ n
    if i < h then
      if j < h then
        cdBasisSignPow2 n i j
      else
        cdBasisSignPow2 n (j - h) i
    else
      if j < h then
        let s := cdBasisSignPow2 n (i - h) j
        if j == 0 then s else -s
      else
        let jp := j - h
        let s := cdBasisSignPow2 n jp (i - h)
        if jp == 0 then -s else s

/-- `cdBasisSign 32 i j` specialized to the 32D Pathion algebra (`2^5 = 32`). -/
def cdBasisSign32 (i j : Nat) : Int := cdBasisSignPow2 5 i j

theorem cdBasisSignPow2_pm_one (n i j : Nat) :
    cdBasisSignPow2 n i j = 1 ∨ cdBasisSignPow2 n i j = -1 := by
  induction n generalizing i j with
  | zero => exact Or.inl rfl
  | succ n ih =>
    unfold cdBasisSignPow2
    dsimp only
    split
    · split
      · exact ih i j
      · exact ih (j - 2 ^ n) i
    · split
      · rcases ih (i - 2 ^ n) j with h1 | h2
        · split
          · exact Or.inl h1
          · exact Or.inr (by rw [h1])
        · split
          · exact Or.inr h2
          · exact Or.inl (by rw [h2]; rfl)
      · rcases ih (j - 2 ^ n) (i - 2 ^ n) with h1 | h2
        · split
          · exact Or.inr (by rw [h1])
          · exact Or.inl h1
        · split
          · exact Or.inl (by rw [h2]; rfl)
          · exact Or.inr h2

/-- Basic algebraic identities of `cdBasisSign32` verified by kernel reduction. -/
theorem cdBasisSign32_identities :
    (∀ j : Fin 32, cdBasisSign32 0 j.val = 1) ∧
    (∀ i : Fin 32, cdBasisSign32 i.val 0 = 1) ∧
    (∀ i : Fin 32, i.val > 0 → cdBasisSign32 i.val i.val = -1) ∧
    (∀ i j : Fin 32, i.val > 0 → j.val > 0 → i.val ≠ j.val →
      cdBasisSign32 i.val j.val = -cdBasisSign32 j.val i.val) := by
  decide

/-- Bit-level characterization of `2^n + i` when `i < 2^n`. -/
private theorem testBit_two_pow_add (n i b : Nat) (hi : i < 2 ^ n) :
    (2 ^ n + i).testBit b = (decide (b = n) || i.testBit b) := by
  simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
  by_cases hlt : b < n
  · have hne : ¬ (b = n) := by omega
    simp only [hne, decide_false, Bool.false_or]
    have hsplit : 2 ^ n = 2 ^ (n - b) * 2 ^ b := by
      rw [← Nat.pow_add]; congr 1; omega
    have hpos : 0 < 2 ^ b := Nat.two_pow_pos b
    have hdiv : (2 ^ n + i) / 2 ^ b = 2 ^ (n - b) + i / 2 ^ b := by
      rw [hsplit, Nat.mul_comm (2 ^ (n - b)) (2 ^ b), Nat.mul_add_div hpos]
    have heven : 2 ^ (n - b) % 2 = 0 := by
      have hge : 1 ≤ n - b := by omega
      have h2 : 2 ^ (n - b) = 2 * 2 ^ (n - b - 1) := by
        conv => lhs; rw [show n - b = 1 + (n - b - 1) by omega]
        rw [Nat.pow_add, Nat.pow_one]
      rw [h2]; omega
    rw [hdiv]
    have hmod : (2 ^ (n - b) + i / 2 ^ b) % 2 = (i / 2 ^ b) % 2 := by omega
    rw [Nat.and_comm 1, Nat.and_comm 1, Nat.and_one_is_mod, Nat.and_one_is_mod, hmod]
  · by_cases heq : b = n
    · subst heq
      simp only [decide_true, Bool.true_or]
      have hdiv : (2 ^ b + i) / 2 ^ b = 1 := by
        have hpos : 0 < 2 ^ b := Nat.two_pow_pos b
        rw [Nat.add_comm, Nat.add_div_right i hpos, Nat.div_eq_of_lt hi]
      simp [hdiv]
    · have hgt : n < b := by omega
      have hne : ¬ (b = n) := by omega
      simp only [hne, decide_false, Bool.false_or]
      have hpow_le : 2 ^ (n + 1) ≤ 2 ^ b := Nat.pow_le_pow_right (by omega) (by omega)
      have hsum_lt : 2 ^ n + i < 2 ^ b := by
        have : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
        omega
      have hi_lt : i < 2 ^ b := by omega
      rw [Nat.div_eq_of_lt hsum_lt, Nat.div_eq_of_lt hi_lt]

private theorem xor_lt_pow2 (n i j : Nat) (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    i ^^^ j < 2 ^ n :=
  Nat.xor_lt_two_pow hi hj

private theorem xor_add_pow2_left (n i j : Nat) (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    (2 ^ n + i) ^^^ j = 2 ^ n + (i ^^^ j) := by
  apply Nat.eq_of_testBit_eq
  intro b
  rw [Nat.testBit_xor, testBit_two_pow_add n i b hi,
      testBit_two_pow_add n (i ^^^ j) b (xor_lt_pow2 n i j hi hj),
      Nat.testBit_xor]
  by_cases hbn : b = n
  · subst hbn
    have hi_b : i.testBit b = false := Nat.testBit_lt_two_pow hi
    have hj_b : j.testBit b = false := Nat.testBit_lt_two_pow hj
    simp [hi_b, hj_b]
  · simp [hbn]

private theorem xor_add_pow2_right (n i j : Nat) (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    i ^^^ (2 ^ n + j) = 2 ^ n + (i ^^^ j) := by
  rw [Nat.xor_comm, xor_add_pow2_left n j i hj hi, Nat.xor_comm]

private theorem xor_add_pow2_both (n i j : Nat) (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    (2 ^ n + i) ^^^ (2 ^ n + j) = i ^^^ j := by
  apply Nat.eq_of_testBit_eq
  intro b
  rw [Nat.testBit_xor, testBit_two_pow_add n i b hi,
      testBit_two_pow_add n j b hj, Nat.testBit_xor]
  by_cases hbn : b = n
  · subst hbn
    have hi_b : i.testBit b = false := Nat.testBit_lt_two_pow hi
    have hj_b : j.testBit b = false := Nat.testBit_lt_two_pow hj
    simp [hi_b, hj_b]
  · simp [hbn]

private theorem xor_invol (i k : Nat) : (i ^^^ k) ^^^ k = i := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-! ## Section 2: Finite Integer Sums & Recursive vs. Sign-Table Pathion Multiplication -/

/-- Exact finite sum `∑_{i=0}^{m-1} f i`. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | m + 1, f => sumRange m f + f m

theorem sumRange_congr (m : Nat) (f g : Nat → Int)
    (h : ∀ i, i < m → f i = g i) : sumRange m f = sumRange m g := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumRange]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h m (Nat.lt_succ_self m)]

theorem sumRange_neg (m : Nat) (f : Nat → Int) :
    sumRange m (fun i => -f i) = -sumRange m f := by
  induction m with
  | zero => simp [sumRange]
  | succ m ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_split (a b : Nat) (f : Nat → Int) :
    sumRange (a + b) f = sumRange a f + sumRange b (fun i => f (a + i)) := by
  induction b with
  | zero => simp [sumRange]
  | succ b ih =>
    have h1 : a + (b + 1) = (a + b) + 1 := by omega
    rw [h1, sumRange, ih, sumRange]
    omega

theorem sumRange_xor_perm (n k : Nat) (hk : k < 2 ^ n) (f : Nat → Int) :
    sumRange (2 ^ n) (fun i => f (i ^^^ k)) = sumRange (2 ^ n) f := by
  induction n generalizing k f with
  | zero =>
    obtain rfl : k = 0 := by omega
    simp [sumRange]
  | succ n ih =>
    have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
    rw [hpow, sumRange_split, sumRange_split]
    by_cases hkl : k < 2 ^ n
    · rw [ih k hkl f,
          sumRange_congr (2 ^ n) (fun i => f ((2 ^ n + i) ^^^ k)) (fun i => f (2 ^ n + (i ^^^ k)))
            (fun i hi => by rw [xor_add_pow2_left n i k hi hkl]),
          ih k hkl (fun i => f (2 ^ n + i))]
    · have hk' : k - 2 ^ n < 2 ^ n := by omega
      have hk_eq : k = 2 ^ n + (k - 2 ^ n) := by omega
      rw [sumRange_congr (2 ^ n) (fun i => f (i ^^^ k)) (fun i => f (2 ^ n + (i ^^^ (k - 2 ^ n))))
            (fun i hi => by conv => lhs; rw [hk_eq]
                            rw [xor_add_pow2_right n i (k - 2 ^ n) hi hk']),
          ih _ hk' (fun i => f (2 ^ n + i)),
          sumRange_congr (2 ^ n) (fun i => f ((2 ^ n + i) ^^^ k)) (fun i => f (i ^^^ (k - 2 ^ n)))
            (fun i hi => by conv => lhs; rw [hk_eq]
                            rw [xor_add_pow2_both n i (k - 2 ^ n) hi hk']),
          ih _ hk' f, Int.add_comm]

/-- Textbook recursive Cayley-Dickson multiplication on dimension `2^n`. -/
def cdMulRecAux : (n : Nat) → (Nat → Int) → (Nat → Int) → (Nat → Int)
  | 0, a, b => fun k => if k == 0 then a 0 * b 0 else 0
  | n + 1, a, b =>
    let h := 2 ^ n
    let a0 := fun i => a i
    let a1 := fun i => a (h + i)
    let b0 := fun i => b i
    let b1 := fun i => b (h + i)
    let conjB0 := fun i => if i == 0 then b0 0 else -b0 i
    let conjB1 := fun i => if i == 0 then b1 0 else -b1 i
    let ac := cdMulRecAux n a0 b0
    let db := cdMulRecAux n conjB1 a1
    let da := cdMulRecAux n b1 a0
    let bc := cdMulRecAux n a1 conjB0
    fun k => if k < h then ac k - db k else da (k - h) + bc (k - h)

/-- Sign-table bilinear accumulation `acc[k] = ∑_{i < 2^n} a[i] * sigma(i, i ^ k) * b[i ^ k]`. -/
def cdMulTableAux (n : Nat) (a b : Nat → Int) (k : Nat) : Int :=
  sumRange (2 ^ n) (fun i => a i * cdBasisSignPow2 n i (i ^^^ k) * b (i ^^^ k))

private theorem cdBasisSignPow2_ll (n i j : Nat) (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    cdBasisSignPow2 (n + 1) i j = cdBasisSignPow2 n i j := by
  simp [cdBasisSignPow2, hi, hj]

private theorem cdBasisSignPow2_lr (n i j : Nat) (hi : i < 2 ^ n) :
    cdBasisSignPow2 (n + 1) i (2 ^ n + j) = cdBasisSignPow2 n j i := by
  simp [cdBasisSignPow2, hi, Nat.not_lt.mpr (Nat.le_add_right _ _)]

private theorem cdBasisSignPow2_rl (n i j : Nat) (hj : j < 2 ^ n) :
    cdBasisSignPow2 (n + 1) (2 ^ n + i) j =
      if j == 0 then cdBasisSignPow2 n i j else -cdBasisSignPow2 n i j := by
  simp [cdBasisSignPow2, hj, Nat.not_lt.mpr (Nat.le_add_right _ _)]

private theorem cdBasisSignPow2_rr (n i j : Nat) :
    cdBasisSignPow2 (n + 1) (2 ^ n + i) (2 ^ n + j) =
      if j == 0 then -cdBasisSignPow2 n j i else cdBasisSignPow2 n j i := by
  simp [cdBasisSignPow2, Nat.not_lt.mpr (Nat.le_add_right _ _)]

private theorem int_mul3_swap (x s y : Int) : x * s * y = y * s * x := by
  rw [Int.mul_assoc, Int.mul_comm s y, ← Int.mul_assoc, Int.mul_comm x y, Int.mul_assoc,
      Int.mul_comm x s, ← Int.mul_assoc]

private theorem int_mul3_neg_swap (x s y : Int) : x * (-s) * y = -(y * s * x) := by
  rw [Int.mul_neg, Int.neg_mul, int_mul3_swap]

private theorem int_mul3_neg_left (x s y : Int) : x * s * y = -((-y) * s * x) := by
  rw [Int.neg_mul, Int.neg_mul, Int.neg_neg, int_mul3_swap]

private theorem int_mul3_neg_mid (x s y : Int) : x * (-s) * y = x * s * (-y) := by
  rw [Int.mul_neg, Int.neg_mul, Int.mul_neg]

/-- **Core Equivalence Theorem**: Recursive Cayley-Dickson multiplication equals
sign-table bilinear accumulation for EVERY dimension `2^n`, EVERY pair of integer
vectors `a, b`, and EVERY lane `k < 2^n`. -/
theorem cdMulRec_eq_cdMulTable (n : Nat) (a b : Nat → Int) (k : Nat) (hk : k < 2 ^ n) :
    cdMulRecAux n a b k = cdMulTableAux n a b k := by
  induction n generalizing a b k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0
    simp [cdMulRecAux, cdMulTableAux, sumRange, cdBasisSignPow2]
  | succ n ih =>
    unfold cdMulTableAux
    have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
    rw [hpow, sumRange_split]
    unfold cdMulRecAux
    dsimp only
    by_cases hkl : k < 2 ^ n
    · simp only [hkl, ↓reduceIte]
      rw [ih (fun i => a i) (fun i => b i) k hkl]
      rw [ih (fun i => if i == 0 then b (2 ^ n + 0) else -b (2 ^ n + i)) (fun i => a (2 ^ n + i)) k hkl]
      unfold cdMulTableAux
      have hAC : sumRange (2 ^ n) (fun i => a i * cdBasisSignPow2 (n + 1) i (i ^^^ k) * b (i ^^^ k)) =
          sumRange (2 ^ n) (fun i => a i * cdBasisSignPow2 n i (i ^^^ k) * b (i ^^^ k)) := by
        refine sumRange_congr (2 ^ n) _ _ (fun i hi => ?_)
        have hx : i ^^^ k < 2 ^ n := xor_lt_pow2 n i k hi hkl
        rw [cdBasisSignPow2_ll n i (i ^^^ k) hi hx]
      have hDB : sumRange (2 ^ n) (fun i =>
            a (2 ^ n + i) * cdBasisSignPow2 (n + 1) (2 ^ n + i) ((2 ^ n + i) ^^^ k) *
              b ((2 ^ n + i) ^^^ k)) =
          -sumRange (2 ^ n) (fun i =>
            (if i == 0 then b (2 ^ n + 0) else -b (2 ^ n + i)) *
              cdBasisSignPow2 n i (i ^^^ k) * a (2 ^ n + (i ^^^ k))) := by
        rw [← sumRange_neg]
        rw [← sumRange_xor_perm n k hkl (fun i =>
            -((if i == 0 then b (2 ^ n + 0) else -b (2 ^ n + i)) *
              cdBasisSignPow2 n i (i ^^^ k) * a (2 ^ n + (i ^^^ k))))]
        refine sumRange_congr (2 ^ n) _ _ (fun i hi => ?_)
        rw [xor_add_pow2_left n i k hi hkl, cdBasisSignPow2_rr n i (i ^^^ k), xor_invol]
        by_cases h0 : (i ^^^ k) == 0
        · have h0' : i ^^^ k = 0 := beq_iff_eq.mp h0
          simp only [h0', beq_self_eq_true, ↓reduceIte]
          exact int_mul3_neg_swap (a (2 ^ n + i)) (cdBasisSignPow2 n 0 i) (b (2 ^ n + 0))
        · simp only [h0, Bool.false_eq_true, ↓reduceIte]
          exact int_mul3_neg_left (a (2 ^ n + i)) (cdBasisSignPow2 n (i ^^^ k) i) (b (2 ^ n + (i ^^^ k)))
      rw [hAC, hDB]
      dsimp only
      omega
    · simp only [hkl, ↓reduceIte]
      have hk' : k - 2 ^ n < 2 ^ n := by omega
      have hk_eq : k = 2 ^ n + (k - 2 ^ n) := by omega
      rw [ih (fun i => b (2 ^ n + i)) (fun i => a i) (k - 2 ^ n) hk']
      rw [ih (fun i => a (2 ^ n + i)) (fun i => if i == 0 then b 0 else -b i) (k - 2 ^ n) hk']
      unfold cdMulTableAux
      have hDA : sumRange (2 ^ n) (fun i => a i * cdBasisSignPow2 (n + 1) i (i ^^^ k) * b (i ^^^ k)) =
          sumRange (2 ^ n) (fun i => b (2 ^ n + i) * cdBasisSignPow2 n i (i ^^^ (k - 2 ^ n)) *
            a (i ^^^ (k - 2 ^ n))) := by
        rw [← sumRange_xor_perm n (k - 2 ^ n) hk' (fun i =>
            b (2 ^ n + i) * cdBasisSignPow2 n i (i ^^^ (k - 2 ^ n)) * a (i ^^^ (k - 2 ^ n)))]
        refine sumRange_congr (2 ^ n) _ _ (fun i hi => ?_)
        conv => lhs; rw [hk_eq]
        rw [xor_add_pow2_right n i (k - 2 ^ n) hi hk', cdBasisSignPow2_lr n i (i ^^^ (k - 2 ^ n)) hi, xor_invol]
        exact int_mul3_swap (a i) (cdBasisSignPow2 n (i ^^^ (k - 2 ^ n)) i) (b (2 ^ n + (i ^^^ (k - 2 ^ n))))
      have hBC : sumRange (2 ^ n) (fun i =>
            a (2 ^ n + i) * cdBasisSignPow2 (n + 1) (2 ^ n + i) ((2 ^ n + i) ^^^ k) *
              b ((2 ^ n + i) ^^^ k)) =
          sumRange (2 ^ n) (fun i =>
            a (2 ^ n + i) * cdBasisSignPow2 n i (i ^^^ (k - 2 ^ n)) *
              (if (i ^^^ (k - 2 ^ n)) == 0 then b 0 else -b (i ^^^ (k - 2 ^ n)))) := by
        refine sumRange_congr (2 ^ n) _ _ (fun i hi => ?_)
        have hx : i ^^^ (k - 2 ^ n) < 2 ^ n := xor_lt_pow2 n i (k - 2 ^ n) hi hk'
        conv => lhs; rw [hk_eq]
        rw [xor_add_pow2_both n i (k - 2 ^ n) hi hk', cdBasisSignPow2_rl n i (i ^^^ (k - 2 ^ n)) hx]
        by_cases h0 : (i ^^^ (k - 2 ^ n)) == 0
        · have h0' : i ^^^ (k - 2 ^ n) = 0 := beq_iff_eq.mp h0
          simp only [h0', beq_self_eq_true, ↓reduceIte]
        · simp only [h0, Bool.false_eq_true, ↓reduceIte]
          exact int_mul3_neg_mid (a (2 ^ n + i)) (cdBasisSignPow2 n i (i ^^^ (k - 2 ^ n))) (b (i ^^^ (k - 2 ^ n)))
      rw [hDA, hBC]

/-! ## Section 3: PathionQ88 Concrete Type, Conjugate Involution & Overflow Freedom -/

/-- Fixed-point `Q8.8` 32D Pathion represented as a total function `Fin 32 → Int`. -/
abbrev Pathion := Fin 32 → Int

def pathionOne : Pathion := fun i => if i.val == 0 then 256 else 0

def pathionBasis (idx : Fin 32) : Pathion := fun i => if i == idx then 256 else 0

/-- Exact mathematical Cayley-Dickson conjugate `x* = (x_0, -x_1, ..., -x_31)`. -/
def pathionConj (x : Pathion) : Pathion :=
  fun i => if i.val == 0 then x i else -x i

/-- Exact conjugate involution `conj(conj(x)) = x`. -/
theorem pathionConj_involutive (x : Pathion) : pathionConj (pathionConj x) = x := by
  funext i
  unfold pathionConj
  by_cases h : i.val == 0
  · simp [h]
  · simp [h]

/-- Exact `i16` range predicate `[-32768, 32767]`. -/
def inI16Range (v : Int) : Prop := -32768 ≤ v ∧ v ≤ 32767

/-- Saturating Q8.8 narrowing `(acc >> 8).clamp(-32768, 32767)` matching Rust `finalize_q88`. -/
def clampI16 (x : Int) : Int :=
  if x < -32768 then -32768 else if x > 32767 then 32767 else x

/-- Wrapping Q8.8 narrowing `(acc >> 8) as i16` matching Rust `finalize_q88`. -/
def wrapI16 (x : Int) : Int :=
  let m := x.emod 65536
  if m ≥ 32768 then m - 65536 else m

/-- Arithmetic right shift by 8 bits (floor division by 256), identical to Rust `acc >> 8` on `i64`. -/
def ashr8 (acc : Int) : Int := Int.fdiv acc 256

/-- Saturating Cayley-Dickson conjugate matching `PathionQ88::conj_saturating`. -/
def pathionConjSaturating (x : Pathion) : Pathion :=
  fun i => if i.val == 0 then x i else clampI16 (-x i)

theorem clampI16_in_range (x : Int) : inI16Range (clampI16 x) := by
  unfold clampI16 inI16Range
  split
  · omega
  · split
    · omega
    · omega

theorem wrapI16_in_range (x : Int) : inI16Range (wrapI16 x) := by
  unfold wrapI16 inI16Range
  dsimp only
  have h1 : 0 ≤ x.emod 65536 := Int.emod_nonneg x (by omega)
  have h2 : x.emod 65536 < 65536 := Int.emod_lt_of_pos x (by omega)
  split
  · omega
  · omega

/-- Exact `i64` accumulator bound for PathionQ88 multiplication (`32 * 32768^2`). -/
def pathionAccumMax : Int := 34359738368

def i64Max : Int := 9223372036854775807
def i64Min : Int := -9223372036854775808

private theorem int_prod_bound_32768 (a b : Int)
    (ha : -32768 ≤ a ∧ a ≤ 32768) (hb : -32768 ≤ b ∧ b ≤ 32768) :
    -1073741824 ≤ a * b ∧ a * b ≤ 1073741824 := by
  have hp1 : 0 ≤ (32768 + a) * (32768 + b) := Int.mul_nonneg (by omega) (by omega)
  have hp2 : 0 ≤ (32768 - a) * (32768 - b) := Int.mul_nonneg (by omega) (by omega)
  have hp3 : 0 ≤ (32768 + a) * (32768 - b) := Int.mul_nonneg (by omega) (by omega)
  have hp4 : 0 ≤ (32768 - a) * (32768 + b) := Int.mul_nonneg (by omega) (by omega)
  have e1 : (32768 + a) * (32768 + b) = 1073741824 + 32768 * a + 32768 * b + a * b := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have e2 : (32768 - a) * (32768 - b) = 1073741824 - 32768 * a - 32768 * b + a * b := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  have e3 : (32768 + a) * (32768 - b) = 1073741824 + 32768 * a - 32768 * b - a * b := by
    rw [Int.add_mul, Int.mul_sub, Int.mul_sub]; omega
  have e4 : (32768 - a) * (32768 + b) = 1073741824 - 32768 * a + 32768 * b - a * b := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
  omega

theorem pathion_term_bound (ai bi si : Int)
    (ha : inI16Range ai) (hb : inI16Range bi)
    (hs : si = 1 ∨ si = -1) :
    -1073741824 ≤ ai * si * bi ∧ ai * si * bi ≤ 1073741824 := by
  unfold inI16Range at ha hb
  have hab := int_prod_bound_32768 ai bi ⟨ha.1, by omega⟩ ⟨hb.1, by omega⟩
  rcases hs with rfl | rfl
  · simp only [Int.mul_one]; exact hab
  · have hneg : ai * (-1) * bi = -(ai * bi) := by rw [Int.mul_neg, Int.mul_one, Int.neg_mul]
    rw [hneg]; omega

private theorem sumRange_bound (m : Nat) (B : Int) (f : Nat → Int)
    (h : ∀ i, i < m → -B ≤ f i ∧ f i ≤ B) :
    -(Int.ofNat m * B) ≤ sumRange m f ∧ sumRange m f ≤ Int.ofNat m * B := by
  induction m with
  | zero => simp [sumRange]
  | succ m ih =>
    have hprev := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hlast := h m (Nat.lt_succ_self m)
    simp only [sumRange]
    have hcast : Int.ofNat (m + 1) * B = Int.ofNat m * B + B := by
      change (Int.ofNat m + 1) * B = Int.ofNat m * B + B
      rw [Int.add_mul, Int.one_mul]
    rw [hcast]
    omega

/-- **Theorem (`pathion_accum_i64_overflow_free`)**: For ALL `a, b` with lanes in `[i16::MIN, i16::MAX]`,
every lane `k < 32` of both `cdMulRecAux 5 a b k` and `cdMulTableAux 5 a b k` is strictly within
`[-34,359,738,368, +34,359,738,368]`, well inside signed 64-bit integer range `[i64::MIN, i64::MAX]`. -/
theorem pathion_accum_i64_overflow_free (a b : Nat → Int)
    (ha : ∀ i, i < 32 → inI16Range (a i))
    (hb : ∀ i, i < 32 → inI16Range (b i))
    (k : Nat) (hk : k < 32) :
    i64Min ≤ cdMulTableAux 5 a b k ∧
    cdMulTableAux 5 a b k ≤ i64Max ∧
    -pathionAccumMax ≤ cdMulTableAux 5 a b k ∧
    cdMulTableAux 5 a b k ≤ pathionAccumMax ∧
    cdMulRecAux 5 a b k = cdMulTableAux 5 a b k := by
  have heq : cdMulRecAux 5 a b k = cdMulTableAux 5 a b k :=
    cdMulRec_eq_cdMulTable 5 a b k (by omega)
  have hsum := sumRange_bound 32 1073741824
    (fun i => a i * cdBasisSignPow2 5 i (i ^^^ k) * b (i ^^^ k))
    (fun i hi => by
      have hx : i ^^^ k < 32 := xor_lt_pow2 5 i k (by omega) (by omega)
      exact pathion_term_bound (a i) (b (i ^^^ k)) (cdBasisSignPow2 5 i (i ^^^ k))
        (ha i hi) (hb (i ^^^ k) hx) (cdBasisSignPow2_pm_one 5 i (i ^^^ k)))
  have hbound : -pathionAccumMax ≤ cdMulTableAux 5 a b k ∧ cdMulTableAux 5 a b k ≤ pathionAccumMax := by
    unfold cdMulTableAux pathionAccumMax
    exact hsum
  refine ⟨?_, ?_, hbound.1, hbound.2, heq⟩
  · unfold i64Min pathionAccumMax at *; omega
  · unfold i64Max pathionAccumMax at *; omega

/-- Executable `Array Int` PathionQ88 multiplication (length-32 arrays) for vector export. -/
def pathionAccumArr (a b : Array Int) : Array Int :=
  Array.ofFn (n := 32) fun k =>
    sumRange 32 (fun i =>
      let ai := a.getD i 0
      let bj := b.getD (i ^^^ k.val) 0
      ai * cdBasisSign32 i (i ^^^ k.val) * bj)

def pathionMulArr (a b : Array Int) (wrapping : Bool) : Array Int :=
  let acc := pathionAccumArr a b
  Array.ofFn (n := 32) fun k =>
    let shifted := ashr8 (acc.getD k.val 0)
    if wrapping then wrapI16 shifted else clampI16 shifted

def pathionConjSatArr (a : Array Int) : Array Int :=
  Array.ofFn (n := 32) fun k =>
    let v := a.getD k.val 0
    if k.val == 0 then v else clampI16 (-v)

/-! ## Section 4: Static SRAM Arena Layouts (`TriadUniversalArena`, `TrackerStateArena`, `LOBStateArena`) -/

/-- `TriadUniversalArena` 24-partition offsets (bytes), matching `triad_core_rs/src/lib.rs`. -/
def triadArenaOffsets (i : Fin 24) : Nat :=
  match i.val with
  | 0 => 0       | 1 => 65536   | 2 => 131072  | 3 => 196608
  | 4 => 262144  | 5 => 786432  | 6 => 802816  | 7 => 819200
  | 8 => 835584  | 9 => 851968  | 10 => 868352 | 11 => 884736
  | 12 => 885760 | 13 => 886784 | 14 => 886848 | 15 => 886912
  | 16 => 886976 | 17 => 887168 | 18 => 887360 | 19 => 887552
  | 20 => 890624 | 21 => 894720 | 22 => 894784 | 23 => 894848
  | _ => 0

def triadArenaSizes (i : Fin 24) : Nat :=
  match i.val with
  | 0 => 65536   | 1 => 65536   | 2 => 65536   | 3 => 65536
  | 4 => 524288  | 5 => 16384   | 6 => 16384   | 7 => 16384
  | 8 => 16384   | 9 => 16384   | 10 => 16384  | 11 => 1024
  | 12 => 1024   | 13 => 64     | 14 => 64     | 15 => 64
  | 16 => 192    | 17 => 192    | 18 => 192    | 19 => 3072
  | 20 => 4096   | 21 => 64     | 22 => 64     | 23 => 64
  | _ => 0

def triadArenaExactBytes : Nat := 894912
def triadArenaCeilingBytes : Nat := 1258291

theorem triad_universal_arena_24_partition_verified :
    (∀ i : Fin 24, triadArenaOffsets i % 64 = 0 ∧ triadArenaSizes i > 0) ∧
    (∀ i : Fin 23, triadArenaOffsets ⟨i.val, by omega⟩ + triadArenaSizes ⟨i.val, by omega⟩ =
      triadArenaOffsets ⟨i.val + 1, by omega⟩) ∧
    (∀ i j : Fin 24, i.val < j.val → triadArenaOffsets i + triadArenaSizes i ≤ triadArenaOffsets j) ∧
    (triadArenaOffsets ⟨23, by omega⟩ + triadArenaSizes ⟨23, by omega⟩ = triadArenaExactBytes ∧
     triadArenaExactBytes % 64 = 0 ∧
     triadArenaExactBytes ≤ triadArenaCeilingBytes) := by
  decide

/-- `TrackerStateArena` 15-field layout (bytes), matching `stylo/rust/darksnail_tracker_rs/include/darksnail_tracker.h`. -/
def trackerArenaOffsets (i : Fin 15) : Nat :=
  match i.val with
  | 0 => 0       | 1 => 524288  | 2 => 524296  | 3 => 524304
  | 4 => 524784  | 5 => 524792  | 6 => 525016  | 7 => 530392
  | 8 => 530424  | 9 => 595960  | 10 => 612344 | 11 => 628728
  | 12 => 645112 | 13 => 677880 | 14 => 677888
  | _ => 0

def trackerArenaSizes (i : Fin 15) : Nat :=
  match i.val with
  | 0 => 524288  | 1 => 8       | 2 => 8       | 3 => 480
  | 4 => 8       | 5 => 224     | 6 => 5376    | 7 => 32
  | 8 => 65536   | 9 => 16384   | 10 => 16384  | 11 => 16384
  | 12 => 32768  | 13 => 8      | 14 => 64
  | _ => 0

def trackerArenaExactBytes : Nat := 677952
def trackerArenaCeilingBytes : Nat := 1572864

theorem tracker_state_arena_verified :
    (trackerArenaExactBytes % 64 = 0 ∧
     trackerArenaOffsets ⟨0, by omega⟩ % 64 = 0 ∧
     trackerArenaOffsets ⟨1, by omega⟩ % 64 = 0 ∧
     ∀ i : Fin 15, trackerArenaOffsets i % 8 = 0 ∧ trackerArenaSizes i > 0) ∧
    (∀ i : Fin 14, trackerArenaOffsets ⟨i.val, by omega⟩ + trackerArenaSizes ⟨i.val, by omega⟩ =
      trackerArenaOffsets ⟨i.val + 1, by omega⟩) ∧
    (∀ i j : Fin 15, i.val < j.val → trackerArenaOffsets i + trackerArenaSizes i ≤ trackerArenaOffsets j) ∧
    (trackerArenaOffsets ⟨14, by omega⟩ + trackerArenaSizes ⟨14, by omega⟩ = trackerArenaExactBytes ∧
     trackerArenaExactBytes ≤ trackerArenaCeilingBytes) := by
  decide

/-- `LOBStateArena` 24-region layout (bytes), matching `lob_triad_rs/src/lib.rs` `offset_of!` assertions. -/
def lobArenaOffsets (i : Fin 24) : Nat :=
  match i.val with
  | 0 => 0       | 1 => 1024    | 2 => 2048    | 3 => 2560
  | 4 => 2568    | 5 => 3592    | 6 => 4616    | 7 => 5128
  | 8 => 5136    | 9 => 168976  | 10 => 177168 | 11 => 177176
  | 12 => 185880 | 13 => 185888 | 14 => 185896 | 15 => 186408
  | 16 => 186920 | 17 => 186968 | 18 => 187032 | 19 => 189080
  | 20 => 189112 | 21 => 189144 | 22 => 189160 | 23 => 189176
  | _ => 0

def lobArenaSizes (i : Fin 24) : Nat :=
  match i.val with
  | 0 => 1024    | 1 => 1024    | 2 => 512     | 3 => 8
  | 4 => 1024    | 5 => 1024    | 6 => 512     | 7 => 8
  | 8 => 163840  | 9 => 8192    | 10 => 8      | 11 => 8704
  | 12 => 8      | 13 => 8      | 14 => 512    | 15 => 512
  | 16 => 48     | 17 => 64     | 18 => 2048   | 19 => 32
  | 20 => 32     | 21 => 16     | 22 => 16     | 23 => 65544
  | _ => 0

def lobArenaExactBytes : Nat := 254720
def lobArenaCeilingBytes : Nat := 1572864

theorem lob_state_arena_verified :
    (lobArenaExactBytes % 64 = 0 ∧
     lobArenaOffsets ⟨0, by omega⟩ = 0 ∧
     lobArenaOffsets ⟨8, by omega⟩ = 5136 ∧
     lobArenaOffsets ⟨9, by omega⟩ = 168976 ∧
     lobArenaOffsets ⟨11, by omega⟩ = 177176 ∧
     lobArenaOffsets ⟨14, by omega⟩ = 185896 ∧
     lobArenaOffsets ⟨17, by omega⟩ = 186968 ∧
     lobArenaOffsets ⟨18, by omega⟩ = 187032 ∧
     lobArenaOffsets ⟨23, by omega⟩ = 189176 ∧
     ∀ i : Fin 24, lobArenaOffsets i % 8 = 0 ∧ lobArenaSizes i > 0) ∧
    (∀ i : Fin 23, lobArenaOffsets ⟨i.val, by omega⟩ + lobArenaSizes ⟨i.val, by omega⟩ =
      lobArenaOffsets ⟨i.val + 1, by omega⟩) ∧
    (∀ i j : Fin 24, i.val < j.val → lobArenaOffsets i + lobArenaSizes i ≤ lobArenaOffsets j) ∧
    (lobArenaOffsets ⟨23, by omega⟩ + lobArenaSizes ⟨23, by omega⟩ = lobArenaExactBytes ∧
     lobArenaExactBytes ≤ lobArenaCeilingBytes) := by
  decide

/-! ## Section 5: Pure-Integer 3-Point Discrete Morse Strict-Extremum Equivalence & 4-State Machine -/

/-- Integer 3-point discrete Morse critical-point impulse product `(v_t - v_{t-1}) * (v_t - v_{t+1})`. -/
def iMorseInt (vPrev vCurr vNext : Int) : Int :=
  (vCurr - vPrev) * (vCurr - vNext)

/-- **Theorem (`iMorseInt_pos_iff_strict_extremum`)**:
`iMorseInt vPrev vCurr vNext > 0` if and only if `vCurr` is a strict local maximum
or strict local minimum relative to its immediate causal neighbors `(vPrev, vNext)`. -/
theorem iMorseInt_pos_iff_strict_extremum (vPrev vCurr vNext : Int) :
    iMorseInt vPrev vCurr vNext > 0 ↔
      (vCurr > vPrev ∧ vCurr > vNext) ∨ (vCurr < vPrev ∧ vCurr < vNext) := by
  unfold iMorseInt
  constructor
  · intro h
    by_cases h1 : vCurr - vPrev > 0
    · by_cases h2 : vCurr - vNext > 0
      · exact Or.inl ⟨by omega, by omega⟩
      · have hle : (vCurr - vPrev) * (vCurr - vNext) ≤ 0 := by
          have := Int.mul_nonneg (show 0 ≤ vCurr - vPrev by omega) (show 0 ≤ -(vCurr - vNext) by omega)
          rw [Int.mul_neg] at this
          omega
        omega
    · by_cases h1z : vCurr - vPrev = 0
      · rw [h1z, Int.zero_mul] at h; omega
      · by_cases h2 : vCurr - vNext < 0
        · exact Or.inr ⟨by omega, by omega⟩
        · have hle : (vCurr - vPrev) * (vCurr - vNext) ≤ 0 := by
            have := Int.mul_nonneg (show 0 ≤ -(vCurr - vPrev) by omega) (show 0 ≤ vCurr - vNext by omega)
            rw [Int.neg_mul] at this
            omega
          omega
  · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
    · exact Int.mul_pos (by omega) (by omega)
    · have hp := Int.mul_pos (show 0 < -(vCurr - vPrev) by omega) (show 0 < -(vCurr - vNext) by omega)
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hp
      exact hp

/-- Monotone integer transitions (step ramps or plateaus) never satisfy `iMorseInt > 0`. -/
theorem iMorseInt_nonpos_of_monotone (vPrev vCurr vNext : Int)
    (h : (vPrev ≤ vCurr ∧ vCurr ≤ vNext) ∨ (vPrev ≥ vCurr ∧ vCurr ≥ vNext)) :
    iMorseInt vPrev vCurr vNext ≤ 0 := by
  have hiff := iMorseInt_pos_iff_strict_extremum vPrev vCurr vNext
  by_cases hp : iMorseInt vPrev vCurr vNext > 0
  · rcases hiff.mp hp with ⟨a, b⟩ | ⟨a, b⟩ <;> rcases h with ⟨c, d⟩ | ⟨c, d⟩ <;> omega
  · omega

/-- 4-state integer Morse classification codes matching `TRIAD_MORSE_*`. -/
inductive MorseStatus : Type
  | nominal        -- 0
  | pendingImpulse -- 1
  | stepManeuver   -- 2
  | glintRejected  -- 3
  deriving DecidableEq, Repr

def MorseStatus.toNat : MorseStatus → Nat
  | .nominal => 0
  | .pendingImpulse => 1
  | .stepManeuver => 2
  | .glintRejected => 3

/-- Pure-integer 4-state discrete Morse state machine mirroring `TriadMorseState`. -/
structure IntMorseState where
  vCurr : Int
  pendingV : Int
  eps : Int
  threshSq : Int
  status : MorseStatus
  totalGlints : Nat
  totalSteps : Nat
  initialized : Bool
  deriving DecidableEq, Repr

def intAbs (x : Int) : Int := if x < 0 then -x else x

/-- Causal 1-sample step of the pure-integer 3-point discrete Morse gate. -/
def stepIntMorse (st : IntMorseState) (obs : Int) : IntMorseState × MorseStatus :=
  if !st.initialized then
    ({ st with vCurr := obs, status := .nominal, initialized := true }, .nominal)
  else if st.status == .pendingImpulse then
    let vTm1 := st.vCurr
    let vT := st.pendingV
    let vTp1 := obs
    let deltaMinus := vT - vTm1
    let deltaPlus := vT - vTp1
    let iMorse := deltaMinus * deltaPlus
    let returnDiff := intAbs (vTp1 - vTm1)
    let stepDiff := intAbs (vTp1 - vT)
    let sameDir := (vTp1 - vTm1) * deltaMinus > 0
    if iMorse > 0 && (returnDiff ≤ st.eps || !sameDir || returnDiff < stepDiff) then
      ({ st with
          vCurr := vTp1
          status := .glintRejected
          totalGlints := st.totalGlints + 1 }, .glintRejected)
    else if sameDir && (stepDiff ≤ st.eps || (returnDiff > st.eps && stepDiff ≤ returnDiff)) then
      ({ st with
          vCurr := vTp1
          status := .stepManeuver
          totalSteps := st.totalSteps + 1 }, .stepManeuver)
    else
      ({ st with vCurr := vTp1, status := .nominal }, .nominal)
  else
    let diff := obs - st.vCurr
    if diff * diff > st.threshSq then
      ({ st with pendingV := obs, status := .pendingImpulse }, .pendingImpulse)
    else
      ({ st with vCurr := obs, status := .nominal }, .nominal)

/-- **Theorem (`stepIntMorse_pending_resolves_in_one_step`)**:
Every `pendingImpulse` state resolves deterministically in 1 sample to a non-pending
verdict (`glintRejected`, `stepManeuver`, or `nominal`), never stalling in `pendingImpulse`. -/
theorem stepIntMorse_pending_resolves_in_one_step (st : IntMorseState) (obs : Int)
    (hinit : st.initialized = true) (hpend : st.status = .pendingImpulse) :
    (stepIntMorse st obs).2 ≠ .pendingImpulse ∧
    (stepIntMorse st obs).1.status = (stepIntMorse st obs).2 := by
  simp only [stepIntMorse, hinit, hpend, Bool.not_true, Bool.false_eq_true, ↓reduceIte, beq_self_eq_true]
  split
  · exact ⟨by simp, rfl⟩
  · split
    · exact ⟨by simp, rfl⟩
    · exact ⟨by simp, rfl⟩

/-- **Theorem (`stepIntMorse_counters_monotonic`)**:
`totalGlints` and `totalSteps` are monotonically non-decreasing across every step. -/
theorem stepIntMorse_counters_monotonic (st : IntMorseState) (obs : Int) :
    st.totalGlints ≤ (stepIntMorse st obs).1.totalGlints ∧
    st.totalSteps ≤ (stepIntMorse st obs).1.totalSteps := by
  simp only [stepIntMorse]
  split
  · exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  · split
    · split
      · exact ⟨Nat.le_succ _, Nat.le_refl _⟩
      · split
        · exact ⟨Nat.le_refl _, Nat.le_succ _⟩
        · exact ⟨Nat.le_refl _, Nat.le_refl _⟩
    · split
      · exact ⟨Nat.le_refl _, Nat.le_refl _⟩
      · exact ⟨Nat.le_refl _, Nat.le_refl _⟩

end TriadFixedPoint
