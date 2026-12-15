import Lean
import IsolineProofs.Topology

open Lean

-- Select by defining module so private and generated declarations are audited too.
run_cmd do
  let env ← getEnv
  let target := `IsolineProofs.Topology
  let some idx := env.getModuleIdx? target
    | throwError "missing module {target}"
  let some data := env.header.moduleData[idx.toNat]?
    | throwError "missing module data for {target}"
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut count := 0
  for decl in data.constants do
    if let .axiomInfo _ := decl then
      throwError "custom axiom {decl.name}"
    for ax in ← collectAxioms decl.name do
      unless allowed.contains ax do
        throwError "{decl.name} depends on disallowed axiom {ax}"
    if let .thmInfo _ := decl then
      if decl.name.getPrefix == target then
        count := count + 1
  if count == 0 then
    throwError "no named theorems found in {target}"
  logInfo m!"Audited {data.constants.size} declarations in {target} ({count} named theorems)"
