import TriadFixedPoint

/-!
# ExportTriadVectors — Deterministic Golden Vector Exporter (`>= 250` vectors)

Generates `triad-core/results/triad_golden_vectors.json` directly from the
constructive Lean 4.36 definitions in `TriadFixedPoint.lean` for cross-engine
parity verification by BOTH Rust `cargo test` (`triad_core_rs`) and Verus
(`triad_verus` `verus --compile`).

Categories exported (320 deterministic vectors total):
- `pathion_basis`: 64 Cayley-Dickson basis products `(e_i, e_j)` (saturating & wrapping)
- `pathion_boundary`: 24 extreme `i16::MIN` / `i16::MAX` / identity / conjugate / zero-divisor vectors
- `pathion_fuzz_sat`: 96 seeded SplitMix64 `Q8.8` saturating multiplication vectors
- `pathion_fuzz_wrap`: 96 seeded SplitMix64 `Q8.8` wrapping multiplication vectors
- `morse_int`: 40 pure-integer 3-point Morse strict-extremum & 4-state transition vectors
Plus static arena geometry constants (`TriadUniversalArena`, `TrackerStateArena`, `LOBStateArena`).

License: CC0-1.0 (Public Domain)
-/

namespace TriadFixedPoint.Export

open TriadFixedPoint

/-- Seeded SplitMix64 PRNG matching `daemon-mesh-verify/lean/DaemonSpec/ExportVectors.lean`. -/
structure Rng where
  state : UInt64

def Rng.next (r : Rng) : UInt64 × Rng :=
  let s := r.state + 0x9E3779B97F4A7C15
  let z := (s ^^^ (s >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  let out := z ^^^ (z >>> 31)
  (out, { state := s })

def Rng.nextI16 (r : Rng) : Int × Rng :=
  let (v, r') := r.next
  let u := (v &&& 0xFFFF).toNat
  let val : Int := if u ≥ 32768 then (u : Int) - 65536 else (u : Int)
  (val, r')

def Rng.nextSmallI16 (r : Rng) : Int × Rng :=
  let (v, r') := r.next
  let u := (v &&& 0x0FFF).toNat
  let val : Int := (u : Int) - 2048
  (val, r')

def Rng.nextPathion (r : Rng) (fullRange : Bool) : Array Int × Rng := Id.run do
  let mut arr : Array Int := Array.mkEmpty 32
  let mut rng := r
  for _ in [:32] do
    let (v, rng') := if fullRange then rng.nextI16 else rng.nextSmallI16
    arr := arr.push v
    rng := rng'
  return (arr, rng)

def mkBasisArr (idx : Nat) (scale : Int := 256) : Array Int :=
  Array.ofFn (n := 32) fun i => if i.val == idx then scale else 0

def mkConstArr (v : Int) : Array Int :=
  Array.ofFn (n := 32) fun _ => v

def mkAltArr (v0 v1 : Int) : Array Int :=
  Array.ofFn (n := 32) fun i => if i.val % 2 == 0 then v0 else v1

structure PathionVector where
  id : String
  category : String
  mode : Nat        -- 0 = saturating, 1 = wrapping
  a : Array Int
  b : Array Int
  expectedAcc : Array Int
  expectedOut : Array Int
  expectedConjA : Array Int

def mkPathionVector (id category : String) (wrapping : Bool) (a b : Array Int) : PathionVector :=
  let acc := pathionAccumArr a b
  let out := pathionMulArr a b wrapping
  let conjA := pathionConjSatArr a
  {
    id := id
    category := category
    mode := if wrapping then 1 else 0
    a := a
    b := b
    expectedAcc := acc
    expectedOut := out
    expectedConjA := conjA
  }

structure MorseVector where
  id : String
  vPrev : Int
  vCurr : Int
  vNext : Int
  iMorse : Int
  isStrictExtremum : Bool
  eps : Int
  threshSq : Int
  expectedVerdict : Nat

def mkMorseVector (id : String) (vPrev vCurr vNext eps threshSq : Int) : MorseVector :=
  let im := iMorseInt vPrev vCurr vNext
  let isExt := (vCurr > vPrev && vCurr > vNext) || (vCurr < vPrev && vCurr < vNext)
  let st0 : IntMorseState := {
    vCurr := vPrev
    pendingV := vCurr
    eps := eps
    threshSq := threshSq
    status := .pendingImpulse
    totalGlints := 0
    totalSteps := 0
    initialized := true
  }
  let (_, verdict) := stepIntMorse st0 vNext
  {
    id := id
    vPrev := vPrev
    vCurr := vCurr
    vNext := vNext
    iMorse := im
    isStrictExtremum := isExt
    eps := eps
    threshSq := threshSq
    expectedVerdict := verdict.toNat
  }

def buildPathionVectors : Array PathionVector := Id.run do
  let mut vecs : Array PathionVector := Array.mkEmpty 280

  -- 1. 64 basis product vectors covering all 32 basis axes & cross terms
  for k in [:32] do
    let i := k
    let j := (k * 7 + 5) % 32
    vecs := vecs.push (mkPathionVector s!"pb_sat_{k}" "pathion_basis" false (mkBasisArr i) (mkBasisArr j))
    vecs := vecs.push (mkPathionVector s!"pb_wrap_{k}" "pathion_basis" true (mkBasisArr j) (mkBasisArr i))

  -- 2. 24 boundary / extreme / identity / zero-divisor vectors
  let one := mkBasisArr 0 256
  let zero := mkConstArr 0
  let allMax := mkConstArr 32767
  let allMin := mkConstArr (-32768)
  let altMaxMin := mkAltArr 32767 (-32768)
  let altMinMax := mkAltArr (-32768) 32767
  let allOne := mkConstArr 256
  let allNegOne := mkConstArr (-256)
  -- Classic sedenion/pathion zero divisor pair: (e_3 + e_10) * (e_6 - e_15) = 0
  let zdA : Array Int := Array.ofFn (n := 32) fun i =>
    if i.val == 3 || i.val == 10 then 256 else 0
  let zdB : Array Int := Array.ofFn (n := 32) fun i =>
    if i.val == 6 then 256 else if i.val == 15 then -256 else 0
  -- High-lane pathion zero-divisor lift: (e_19 + e_26) * (e_22 - e_31)
  let zdC : Array Int := Array.ofFn (n := 32) fun i =>
    if i.val == 19 || i.val == 26 then 256 else 0
  let zdD : Array Int := Array.ofFn (n := 32) fun i =>
    if i.val == 22 then 256 else if i.val == 31 then -256 else 0

  let boundaryPairs : List (String × Array Int × Array Int) := [
    ("zero_zero", zero, zero),
    ("one_one", one, one),
    ("one_allmax", one, allMax),
    ("allmin_one", allMin, one),
    ("allmax_allmax", allMax, allMax),
    ("allmin_allmin", allMin, allMin),
    ("allmax_allmin", allMax, allMin),
    ("alt_maxmin", altMaxMin, altMinMax),
    ("allone_allone", allOne, allOne),
    ("allone_allnegone", allOne, allNegOne),
    ("zd_sedenion", zdA, zdB),
    ("zd_pathion_hi", zdC, zdD)
  ]
  for (name, a, b) in boundaryPairs do
    vecs := vecs.push (mkPathionVector s!"bd_sat_{name}" "pathion_boundary" false a b)
    vecs := vecs.push (mkPathionVector s!"bd_wrap_{name}" "pathion_boundary" true a b)

  -- 3. 96 seeded SplitMix64 saturating fuzz vectors (48 small Q8.8 + 48 full i16)
  let mut rng : Rng := { state := 0x20261225A3B4C5D6 }
  for idx in [:96] do
    let full := idx ≥ 48
    let (a, rng1) := rng.nextPathion full
    let (b, rng2) := rng1.nextPathion full
    rng := rng2
    vecs := vecs.push (mkPathionVector s!"fuzz_sat_{idx}" "pathion_fuzz_sat" false a b)

  -- 4. 96 seeded SplitMix64 wrapping fuzz vectors (48 small Q8.8 + 48 full i16)
  for idx in [:96] do
    let full := idx ≥ 48
    let (a, rng1) := rng.nextPathion full
    let (b, rng2) := rng1.nextPathion full
    rng := rng2
    vecs := vecs.push (mkPathionVector s!"fuzz_wrap_{idx}" "pathion_fuzz_wrap" true a b)

  return vecs

def buildMorseVectors : Array MorseVector := Id.run do
  let mut vecs : Array MorseVector := Array.mkEmpty 40
  let structured : List (String × Int × Int × Int × Int) := [
    ("glint_pos_exact_return", 100, 500, 100, 5),
    ("glint_neg_exact_return", 100, -300, 100, 5),
    ("glint_pos_near_return", 100, 500, 103, 5),
    ("glint_neg_near_return", 100, -300, 97, 5),
    ("glint_overshoot_neg", 100, 500, 80, 5),
    ("glint_overshoot_pos", 100, -300, 120, 5),
    ("glint_closer_baseline", 100, 500, 200, 5),
    ("step_pos_plateau", 100, 500, 500, 5),
    ("step_neg_plateau", 100, -300, -300, 5),
    ("step_pos_near_plateau", 100, 500, 496, 5),
    ("step_neg_near_plateau", 100, -300, -296, 5),
    ("step_pos_monotone_ramp", 100, 500, 750, 5),
    ("step_neg_monotone_ramp", 100, -300, -600, 5),
    ("step_pos_closer_step", 100, 500, 400, 5),
    ("step_neg_closer_step", 100, -300, -200, 5),
    ("flat_zero_delta", 100, 100, 100, 5),
    ("equal_mid_midpoint", 0, 100, 50, 1),
    ("large_int_glint", -100000, 250000, -100000, 10),
    ("large_int_step", -100000, 250000, 250000, 10),
    ("boundary_eps_exact", 0, 100, 5, 5)
  ]
  for (name, vp, vc, vn, eps) in structured do
    vecs := vecs.push (mkMorseVector s!"morse_{name}" vp vc vn eps 100)

  let mut rng : Rng := { state := 0x0000CAFEBABE2026 }
  for idx in [:20] do
    let (vp, r1) := rng.nextSmallI16
    let (vc, r2) := r1.nextSmallI16
    let (vn, r3) := r2.nextSmallI16
    rng := r3
    vecs := vecs.push (mkMorseVector s!"morse_fuzz_{idx}" vp vc vn 4 100)

  return vecs

private def jsonIntArray (xs : Array Int) : String :=
  "[" ++ String.intercalate "," (xs.toList.map toString) ++ "]"

private def serializePathionVector (v : PathionVector) : String :=
  "{" ++
    "\"id\":\"" ++ v.id ++ "\"," ++
    "\"category\":\"" ++ v.category ++ "\"," ++
    "\"mode\":" ++ toString v.mode ++ "," ++
    "\"a\":" ++ jsonIntArray v.a ++ "," ++
    "\"b\":" ++ jsonIntArray v.b ++ "," ++
    "\"expected_acc\":" ++ jsonIntArray v.expectedAcc ++ "," ++
    "\"expected_out\":" ++ jsonIntArray v.expectedOut ++ "," ++
    "\"expected_conj_a\":" ++ jsonIntArray v.expectedConjA ++
  "}"

private def serializeMorseVector (v : MorseVector) : String :=
  "{" ++
    "\"id\":\"" ++ v.id ++ "\"," ++
    "\"v_prev\":" ++ toString v.vPrev ++ "," ++
    "\"v_curr\":" ++ toString v.vCurr ++ "," ++
    "\"v_next\":" ++ toString v.vNext ++ "," ++
    "\"i_morse\":" ++ toString v.iMorse ++ "," ++
    "\"is_strict_extremum\":" ++ (if v.isStrictExtremum then "true" else "false") ++ "," ++
    "\"eps\":" ++ toString v.eps ++ "," ++
    "\"thresh_sq\":" ++ toString v.threshSq ++ "," ++
    "\"expected_verdict\":" ++ toString v.expectedVerdict ++
  "}"

def renderJson : String :=
  let pVecs := buildPathionVectors
  let mVecs := buildMorseVectors
  let totalCount := pVecs.size + mVecs.size
  let pJson := String.intercalate ",\n" (pVecs.toList.map serializePathionVector)
  let mJson := String.intercalate ",\n" (mVecs.toList.map serializeMorseVector)
  "{\n" ++
  "  \"schema_version\": \"1.0.0\",\n" ++
  "  \"lean_toolchain\": \"leanprover/lean4:v4.36.0\",\n" ++
  "  \"total_vectors\": " ++ toString totalCount ++ ",\n" ++
  "  \"arenas\": {\n" ++
  "    \"triad_universal_arena_bytes\": " ++ toString triadArenaExactBytes ++ ",\n" ++
  "    \"triad_universal_arena_partitions\": 24,\n" ++
  "    \"tracker_state_arena_bytes\": " ++ toString trackerArenaExactBytes ++ ",\n" ++
  "    \"tracker_state_arena_fields\": 15,\n" ++
  "    \"lob_state_arena_bytes\": " ++ toString lobArenaExactBytes ++ ",\n" ++
  "    \"lob_state_arena_regions\": 24\n" ++
  "  },\n" ++
  "  \"pathion_vectors\": [\n" ++
  pJson ++ "\n" ++
  "  ],\n" ++
  "  \"morse_vectors\": [\n" ++
  mJson ++ "\n" ++
  "  ]\n" ++
  "}\n"

end TriadFixedPoint.Export

def main (args : List String) : IO Unit := do
  let outPath := args.head?.getD "../results/triad_golden_vectors.json"
  let content := TriadFixedPoint.Export.renderJson
  IO.FS.writeFile outPath content
  let pCount := TriadFixedPoint.Export.buildPathionVectors.size
  let mCount := TriadFixedPoint.Export.buildMorseVectors.size
  IO.println s!"Exported {pCount + mCount} deterministic golden vectors ({pCount} pathion + {mCount} morse) to {outPath}"
