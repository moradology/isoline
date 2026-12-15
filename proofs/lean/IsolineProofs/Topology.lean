import Std

namespace IsolineProofs.Topology

inductive Edge where
  | top | right | bottom | left
  deriving DecidableEq

open Edge

structure Cell (α : Type) where
  tl : α
  tr : α
  br : α
  bl : α

/-- Clockwise order in the grid's downward-positive row coordinates. -/
def side {α : Type} (c : Cell α) : Edge → α × α
  | top => (c.tl, c.tr)
  | right => (c.tr, c.br)
  | bottom => (c.br, c.bl)
  | left => (c.bl, c.tl)

/-- src/contours.rs, mask bits 8, 4, 2, 1. The determinant result is an input. -/
def level_segments (tl tr br bl : Bool) (saddleConnected : Bool) : List (Edge × Edge) :=
  match tl, tr, br, bl with
  | false, false, false, true  => [(left, bottom)] -- 1
  | true,  true,  true,  false => [(bottom, left)] -- 14
  | false, false, true,  false => [(bottom, right)] -- 2
  | true,  true,  false, true  => [(right, bottom)] -- 13
  | false, false, true,  true  => [(left, right)] -- 3
  | true,  true,  false, false => [(right, left)] -- 12
  | false, true,  false, false => [(right, top)] -- 4
  | true,  false, true,  true  => [(top, right)] -- 11
  | false, true,  true,  false => [(bottom, top)] -- 6
  | true,  false, false, true  => [(top, bottom)] -- 9
  | false, true,  true,  true  => [(left, top)] -- 7
  | true,  false, false, false => [(top, left)] -- 8
  | false, true,  false, true  => -- 5
    if saddleConnected then [(right, top), (left, bottom)]
    else [(left, top), (right, bottom)]
  | true,  false, true,  false => -- 10
    if saddleConnected then [(top, right), (bottom, left)]
    else [(top, left), (bottom, right)]
  | _, _, _, _ => []

def segments (c : Cell Bool) (s : Bool) := level_segments c.tl c.tr c.br c.bl s

def endpoints (ss : List (Edge × Edge)) := ss.flatMap fun p => [p.1, p.2]

/-- Pin each branch as well as distinguishing the two choices for each mask. -/
theorem saddle_pairings :
    let m5 := level_segments false true false true
    let m10 := level_segments true false true false
    m5 true = [(right, top), (left, bottom)] ∧
    m5 false = [(left, top), (right, bottom)] ∧
    m5 true ≠ m5 false ∧
    m10 true = [(top, right), (bottom, left)] ∧
    m10 false = [(top, left), (bottom, right)] ∧
    m10 true ≠ m10 false := by
  decide

theorem distinct_endpoints (a b c d s : Bool) :
    (∀ p ∈ level_segments a b c d s, p.1 ≠ p.2) ∧
    (endpoints (level_segments a b c d s)).Nodup := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases s <;> decide

def incidence (c : Cell Bool) (s : Bool) (e : Edge) : Nat :=
  (endpoints (segments c s)).count e

/-- A start contributes +1 and an end contributes -1. -/
def flow (c : Cell Bool) (s : Bool) (e : Edge) : Int :=
  let ss := segments c s
  ((ss.map Prod.fst).count e : Int) - ((ss.map Prod.snd).count e : Int)

def direction (a b : Bool) : Int := (a.toNat : Int) - (b.toNat : Int)

set_option maxHeartbeats 1000000 in
theorem edge_counts (c : Cell Bool) (s : Bool) (e : Edge) :
    incidence c s e = (if (side c e).1 ≠ (side c e).2 then 1 else 0) ∧
    flow c s e = direction (side c e).1 (side c e).2 := by
  obtain ⟨a, b, f, d⟩ := c
  cases a <;> cases b <;> cases f <;> cases d <;> cases s <;> cases e <;> decide

theorem exact_crossing (c : Cell Bool) (s : Bool) (e : Edge) :
    e ∈ endpoints (segments c s) ↔ (side c e).1 ≠ (side c e).2 := by
  rw [← List.count_pos_iff]
  change 0 < incidence c s e ↔ _
  rw [(edge_counts c s e).1]
  split <;> simp_all

/-- The two incidence counts agree, and the combined degree is exactly two at a crossing. -/
def sharedDegree (x y : Nat) (a b : Bool) : Prop :=
  (0 < x ↔ 0 < y) ∧ x + y = (if a ≠ b then 2 else 0)

theorem horizontal_degree (a b l r c d s t : Bool) :
    sharedDegree (incidence ⟨a,b,r,l⟩ s bottom) (incidence ⟨l,r,c,d⟩ t top) l r := by
  unfold sharedDegree
  rw [(edge_counts _ _ bottom).1, (edge_counts _ _ top).1]
  simp only [side]
  cases l <;> cases r <;> simp

theorem vertical_degree (a u v b c d s t : Bool) :
    sharedDegree (incidence ⟨a,u,v,b⟩ s right) (incidence ⟨u,c,d,v⟩ t left) u v := by
  unfold sharedDegree
  rw [(edge_counts _ _ right).1, (edge_counts _ _ left).1]
  simp only [side]
  cases u <;> cases v <;> simp

inductive BandClass where
  | below | inside | above
  deriving DecidableEq

open BandClass

def geLo (x : BandClass) : Bool := decide (x ≠ below)
def geHi (x : BandClass) : Bool := decide (x = above)

def mask (c : Cell BandClass) (f : BandClass → Bool) : Cell Bool :=
  ⟨f c.tl, f c.tr, f c.br, f c.bl⟩

/-- Endpoints on an oriented side, before snapping threshold hits to corners. -/
inductive Point where
  | startCorner | endCorner | lo | hi
  deriving DecidableEq

open Point

abbrev Span := Option (Point × Point)

/-- src/isobands.rs boundary_sides, indexed by clockwise corner classes. -/
def perimeter : BandClass → BandClass → Span
  | inside, inside => some (startCorner, endCorner)
  | below, inside => some (lo, endCorner)
  | inside, below => some (startCorner, lo)
  | inside, above => some (startCorner, hi)
  | above, inside => some (hi, endCorner)
  | below, above => some (lo, hi)
  | above, below => some (hi, lo)
  | _, _ => none

def oppositePoint : Point → Point
  | startCorner => endCorner
  | endCorner => startCorner
  | lo => lo
  | hi => hi

def reverseSpan (p : Span) : Span :=
  p.map fun q => (oppositePoint q.2, oppositePoint q.1)

structure Signature where
  low : Int
  high : Int
  grid : Span
  deriving DecidableEq

def signature (c : Cell BandClass) (e : Edge) (sl sh border : Bool) : Signature :=
  let p := side c e
  ⟨flow (mask c geLo) sl e, -(flow (mask c geHi) sh e),
   if border then perimeter p.1 p.2 else none⟩

/-- Clip the start and end independently to the band. An edge crossing both
    thresholds has a span between them but touches neither grid corner. -/
def expectedSpan (a b : BandClass) : Span :=
  if a = b ∧ a ≠ inside then none
  else
    let entryPoint := match a with
      | below => lo
      | inside => startCorner
      | above => hi
    let exitPoint := match b with
      | below => lo
      | inside => endCorner
      | above => hi
    some (entryPoint, exitPoint)

/-- Independent side specification. The high contour runs backwards. -/
def expected (a b : BandClass) (border : Bool) : Signature :=
  ⟨direction (geLo a) (geLo b), direction (geHi b) (geHi a),
   if border then expectedSpan a b else none⟩

def spanFlow (span : Span) (p : Point) : Int :=
  match span with
  | none => 0
  | some (a, b) => (if a = p then 1 else 0) - (if b = p then 1 else 0)

/-- Only inside corners contribute grid endpoints, with clockwise orientation. -/
theorem perimeter_corners (a b : BandClass) :
    spanFlow (perimeter a b) startCorner = (if a = inside then 1 else 0) ∧
    spanFlow (perimeter a b) endCorner = (if b = inside then -1 else 0) := by
  cases a <;> cases b <;> decide

/-- A clipped perimeter segment continues each contour that meets the border. -/
theorem border_balance (a b : BandClass) :
    (expected a b true).low + spanFlow (perimeter a b) lo = 0 ∧
    (expected a b true).high + spanFlow (perimeter a b) hi = 0 := by
  cases a <;> cases b <;> decide

set_option maxHeartbeats 2000000 in
theorem band_cases (c : Cell BandClass) (e : Edge) (sl sh border : Bool) :
    signature c e sl sh border = expected (side c e).1 (side c e).2 border := by
  unfold signature
  rw [(edge_counts (mask c geLo) sl e).2, (edge_counts (mask c geHi) sh e).2]
  obtain ⟨a, b, f, d⟩ := c
  cases a <;> cases b <;> cases f <;> cases d <;> cases e <;> cases border <;> decide

/-- State the four clockwise border spans directly in terms of the corners. -/
theorem perimeter_cases (c : Cell BandClass) (sl sh : Bool) :
    (signature c top sl sh true).grid = expectedSpan c.tl c.tr ∧
    (signature c right sl sh true).grid = expectedSpan c.tr c.br ∧
    (signature c bottom sl sh true).grid = expectedSpan c.br c.bl ∧
    (signature c left sl sh true).grid = expectedSpan c.bl c.tl := by
  rw [band_cases, band_cases, band_cases, band_cases]
  exact ⟨rfl, rfl, rfl, rfl⟩

def opposite (x : Signature) : Signature := ⟨-x.low, -x.high, reverseSpan x.grid⟩

theorem reverse_side (a b : BandClass) (border : Bool) :
    expected a b border = opposite (expected b a border) := by
  cases a <;> cases b <;> cases border <;> decide

/-- With border=false both perimeter spans are absent. With true we also check
    the two candidate spans would cancel, including their clipped endpoints. -/
theorem horizontal_band (a b l r c d : BandClass) (sl sh tl th border : Bool) :
    signature ⟨a,b,r,l⟩ bottom sl sh border =
      opposite (signature ⟨l,r,c,d⟩ top tl th border) := by
  rw [band_cases, band_cases]
  exact reverse_side r l border

theorem vertical_band (a u v b c d : BandClass) (sl sh tl th border : Bool) :
    signature ⟨a,u,v,b⟩ right sl sh border =
      opposite (signature ⟨u,c,d,v⟩ left tl th border) := by
  rw [band_cases, band_cases]
  exact reverse_side u v border

end IsolineProofs.Topology
