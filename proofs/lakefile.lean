import Lake
open Lake DSL

package «KorringaProofs» where
  version := v!"0.5.0"

@[default_target]
lean_lib «KorringaProofs» where
  roots := #[`KorringaProofs]
