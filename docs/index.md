# korringa v0.5.0

**Unified symmetry-native C++20/CUDA multiple-scattering spectroscopy platform** bundling **Taris v0.2.0** (relativistic Dirac–Slater SCF, MPSE/ELF optical self-energy, TPP-2M IMFP, `O(N)` cell-list Mattheiss) with **korringa** (exact `P̃`/`J_ℓ` reciprocity, `Block_PCOCR_pair2/4`, `StarRoot(Shell-1)` symmetric `LDLᵀ`, `±R` half-storage, Damped-Helmholtz FMM, and Lean 4 formal proofs).

- **License:** GPL-3.0-or-later (unified with bundled `Taris v0.2.0`)
- **Zero-friction pipeline:** `ASE Atoms` → bundled `Taris` (RAM) → `korringa` (RAM/VRAM) → `HDF5 / NOMAD / ML / 5-Card KorringaReport`
- **Full 19-solver roster:** Preserves every solver (`Auto`, `SingleScattering`, `DenseLU`, `DenseLU_FP16`, `FGMRES_P3_Ord2`, `FGMRES_P2_Core`, `CBS`, `EdgeDP`, `SymLDL`, `COCG`, `BiCGSTAB_Tree`, `FGMRES_Tree`, `FGMRES_PMultigrid`, `OutwardSweep`, `FGMRES_Sweep`, `RenormSeries_Omega`, `EdgeDP_DAG`, `Block_PCOCR`, `Block_PCOCR_StarTree`).

## Quick Start

```python
from korringa.workflow import Sample, Probe, Engine, Capture, build_report

sample = Sample(structure=atoms, emitter_indices=[0], temperature_k=300.0)
probe = Probe(spectroscopy="PED", energies_ev=[500.0], core_level="2p")
engine = Engine(accuracy=1e-3, method="Auto", potential_backend="taris")
capture = Capture(hdf5="cu_ped.h5", descriptors=True)
```

## Documentation Generation

- **C++20 / CUDA / C ABI:** `doxygen Doxyfile`
- **Python / MathJax Site:** `mkdocs serve` (or `mkdocs build`)
- **Formal Proofs:** `cd proofs && lake build` (Lean 4.37.0, 0 `sorry`, 0 custom axioms)
