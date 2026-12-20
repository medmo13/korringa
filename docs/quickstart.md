# Quickstart

## 1. Python Quickstart: Polar Scan, Config Schema & Export

Build a `Cu(111)` cluster with `cu_111`, run an automatic `polar_scan`, inspect `StageTimings` and `ErrorCertificate` telemetry, and export a compressed `"korringa.result/v1"` `.npz` archive:

```python
import numpy as np
import korringa as kp

cluster = kp.cu_111(radius=5.0, emitter_depth_layers=2, l_max=6, core_level="3p")
res = kp.polar_scan(
    cluster,
    ke_eV=150.0,
    theta_deg=np.linspace(0.0, 70.0, 36),
    phi_deg=0.0,
    solver_config=kp.SolverConfig(method="auto"),
)
print(res.method_used, res.device_used, res.precision_used, f"{res.total_ms:.2f} ms")
print("Error bound:", res.certificate.total_estimated_bound)

# Compressed export ("korringa.result/v1", loadable with allow_pickle=False)
res.to_npz("/tmp/cu111_polar.npz")
```

## 2. Schema-Validated `KorringaConfig` & `run_config`

```python
from pathlib import Path
import korringa as kp
from korringa.cli import run_config

cfg = kp.KorringaConfig.for_ped(
    l_max=6,
    method="auto",
    cluster={"builder": "cu_111", "radius": 5.0, "emitter_depth_layers": 1, "core_level": "3p"},
    scan={"type": "polar", "energy_eV": 150.0, "theta_min_deg": 0.0, "theta_max_deg": 70.0, "theta_step_deg": 2.0, "phi_deg": 0.0},
)
cfg.metadata["workdir"] = Path("/tmp/korringa_run")  # Path values serialize cleanly
cfg.to_json("/tmp/cu111_config.json")

res = run_config(cfg)
print(res.intensity.shape, res.chi.min(), res.chi.max())
```

## 3. Adjoint Position Gradients (`compute_adjoint_gradients`)

Compute exact implicit-differentiation atomic-position gradients $\partial \mathcal{L} / \partial \mathbf{R}_a$. Set `tol <= 1e-8` so forward and adjoint linear solves stay below finite-difference verification noise:

```python
import korringa as kp

cluster = kp.cu_111(radius=4.5, emitter_depth_layers=1, l_max=5, core_level="3p")
grad = kp.compute_adjoint_gradients(
    cluster,
    energies_eV=150.0,
    theta_deg=[0.0, 30.0],
    phi_deg=[0.0, 0.0],
    solver_config=kp.SolverConfig(method="dense_lu", tol=1e-9),
)
print("grad_R shape:", grad["grad_R"].shape, "loss:", grad["loss"])
```

## 4. Fixed-`z_surf` Optical Slab Convergence (`check_slab_convergence`)

Sweep `(radius_A, depth_A, l_max)` while holding the surface plane `z_surf_A` strictly invariant and evaluating the pole-free Pendry $R_P$ factor against the finest reference step:

```python
import korringa as kp

conv = kp.check_slab_convergence(
    "cu_111",
    radii_A=(4.5, 6.0),
    depths_A=(4.0, 5.5),
    l_max_values=(5, 6),
    ke_eV=200.0,
    tol_rp=0.05,
)
print(conv.summary())
```

## 5. Command-Line Interface (`korringa`)

```bash
korringa version
korringa info --json
korringa template -o config.json
korringa run config.json -o result.npz
```

Override backend, formulation, propagator, or solver directly from the CLI:

```bash
korringa run config.json --device cpu --formulation reciprocity --propagator shell_gemm --method fgmres_p3_ord2
```
