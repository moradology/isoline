import Lean
import IsolineProofs

open Lean

run_cmd
  let proofModule := `IsolineProofs.Topology
  let env ← getEnv
  let some idx := env.getModuleIdx? proofModule | throwError "Missing proof module {proofModule}"
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut named : Nat := 0
  let mut checked : Nat := 0
  let mut seen := #[]
  for (name, decl) in env.constants.toList do
    unless env.getModuleIdxFor? name == some idx do continue
    match decl with
    | .axiomInfo _ => throwError "Custom axiom declaration {name}"
    | .thmInfo _ | .defnInfo _ | .opaqueInfo _ => pure ()
    | _ => continue
    let deps ← collectAxioms name
    for ax in deps do
      unless allowed.contains ax do throwError "{name} depends on forbidden axiom {ax}"
      unless seen.contains ax do seen := seen.push ax
    checked := checked + 1
    if let .thmInfo _ := decl then
      let userName := privateToUserName name
      if userName.getPrefix == proofModule then
        named := named + 1
        logInfo m!"{userName}: {deps}"
  if named != 13 then
    throwError "Expected 13 named topology theorems, found {named}"
  logInfo m!"Checked {checked} declarations including {named} named theorems."
  logInfo m!"Axiom dependencies: {seen.qsort Name.lt}"
