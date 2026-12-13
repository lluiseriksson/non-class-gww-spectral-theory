import Lake
open Lake DSL

package «non_class_gww_spectral» where
  moreLeanArgs := #["-DwarningAsError=true"]

@[default_target]
lean_lib «NonClassGWWSpectral» where

lean_lib «AuditAxioms» where
