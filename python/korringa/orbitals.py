"""Coherent multi-center LCAO / Wannier initial-state helpers for orbital tomography.

Supports coherent initial photoemission states |psi_i> = sum_t c_t |atom_t, n_t, l_t, m_t>
capturing Cohen-Fano two-center interference and molecular orbital angular distributions.

References:
  - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966) [two-center photoionization interference]
  - P. Puschnig et al., Science 326, 702 (2009) [photoemission orbital tomography]
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


def _parse_core_shell(core_level: str) -> Tuple[int, int]:
    import re

    m = re.match(r"^\s*(\d+)\s*([spdfgSPDFG])", str(core_level))
    if not m:
        raise ValueError(f"Cannot parse core_level {core_level!r}")
    n = int(m.group(1))
    l = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}[m.group(2).lower()]
    if n <= l:
        raise ValueError(f"Invalid core level {core_level!r}")
    return n, l


@dataclass
class OrbitalTerm:
    """Single atomic orbital basis contribution in a coherent LCAO/Wannier initial state."""

    atom_index: int
    n_core: int = 1
    l_core: int = 0
    m_core: int = 0
    coeff: complex = 1.0 + 0.0j
    include_all_m: bool = False

    def to_c_dict(self) -> Dict[str, Any]:
        """Serialize to korringa::OrbitalTerm C-API dictionary."""
        return {
            "atom_index": int(self.atom_index),
            "n_core": int(self.n_core),
            "l_core": int(self.l_core),
            "m_core": int(self.m_core),
            "coeff": complex(self.coeff),
            "include_all_m": bool(self.include_all_m),
        }


@dataclass
class MolecularOrbital:
    """Coherent multi-center LCAO / Wannier initial state for Cohen-Fano / orbital tomography."""

    terms: List[OrbitalTerm] = field(default_factory=list)
    name: str = "MO"
    screening: str = "neutral"

    @property
    def n_core(self) -> int:
        return max(self.terms, key=lambda t: (t.l_core, t.n_core)).n_core if self.terms else 1

    @property
    def l_core(self) -> int:
        return max((t.l_core for t in self.terms), default=0)

    def normalize(self) -> "MolecularOrbital":
        """Normalize LCAO coefficients so sum |c_t|^2 == 1."""
        norm2 = sum(abs(t.coeff) ** 2 for t in self.terms)
        if norm2 <= 1e-30:
            raise ValueError("MolecularOrbital has zero norm")
        inv = 1.0 / math.sqrt(norm2)
        return MolecularOrbital(
            terms=[
                OrbitalTerm(
                    atom_index=t.atom_index,
                    n_core=t.n_core,
                    l_core=t.l_core,
                    m_core=t.m_core,
                    coeff=t.coeff * inv,
                    include_all_m=t.include_all_m,
                )
                for t in self.terms
            ],
            name=self.name,
            screening=self.screening,
        )

    @classmethod
    def from_lcao(
        cls,
        atom_indices: Sequence[int],
        coeffs: Sequence[complex],
        core_level: str = "1s",
        m_core: int = 0,
        include_all_m: bool = False,
        name: str = "LCAO",
        screening: str = "neutral",
        normalize: bool = True,
    ) -> "MolecularOrbital":
        """Build a MolecularOrbital from atom indices and complex LCAO weights."""
        if len(atom_indices) != len(coeffs) or not atom_indices:
            raise ValueError("atom_indices and coeffs must be non-empty sequences of equal length")
        n_c, l_c = _parse_core_shell(core_level)
        if not include_all_m and abs(int(m_core)) > l_c:
            raise ValueError(f"m_core={m_core} out of range for l_core={l_c}")
        terms = [
            OrbitalTerm(
                atom_index=int(idx),
                n_core=n_c,
                l_core=l_c,
                m_core=int(m_core),
                coeff=complex(c),
                include_all_m=bool(include_all_m),
            )
            for idx, c in zip(atom_indices, coeffs)
        ]
        mo = cls(terms=terms, name=name, screening=screening)
        return mo.normalize() if normalize else mo

    @classmethod
    def sigma_dimer(
        cls,
        atom_a: int = 0,
        atom_b: int = 1,
        bonding: bool = True,
        core_level: str = "1s",
        screening: str = "neutral",
    ) -> "MolecularOrbital":
        """Construct symmetric bonding (sigma_g) or antisymmetric antibonding (sigma_u) dimer state."""
        sign = 1.0 if bonding else -1.0
        inv_rt2 = 1.0 / math.sqrt(2.0)
        return cls.from_lcao(
            [atom_a, atom_b],
            [inv_rt2, sign * inv_rt2],
            core_level=core_level,
            m_core=0,
            include_all_m=False,
            name="sigma_g" if bonding else "sigma_u",
            screening=screening,
            normalize=False,
        )

    @classmethod
    def pi_orbital(
        cls,
        atom_indices: Sequence[int],
        coeffs: Optional[Sequence[complex]] = None,
        core_level: str = "2p",
        axis: str = "z",
        name: str = "pi",
        screening: str = "neutral",
    ) -> "MolecularOrbital":
        """Construct a pi-symmetry molecular orbital from real Cartesian p_x, p_y, or p_z orbitals."""
        n_c, l_c = _parse_core_shell(core_level)
        if l_c != 1:
            raise ValueError(f"pi_orbital requires a p-shell core_level, got {core_level!r}")
        w = (
            np.ones(len(atom_indices), dtype=np.complex128)
            if coeffs is None
            else np.asarray(coeffs, dtype=np.complex128)
        )
        w = w / np.linalg.norm(w)
        ax = axis.lower().strip()
        terms: List[OrbitalTerm] = []
        inv_rt2 = 1.0 / math.sqrt(2.0)
        for idx, c in zip(atom_indices, w):
            if ax == "z":
                terms.append(OrbitalTerm(int(idx), n_c, 1, 0, complex(c), False))
            elif ax == "x":
                # p_x = (Y_{1,-1} - Y_{1,+1}) / sqrt(2)
                terms.append(OrbitalTerm(int(idx), n_c, 1, -1, complex(c) * inv_rt2, False))
                terms.append(OrbitalTerm(int(idx), n_c, 1, +1, -complex(c) * inv_rt2, False))
            elif ax == "y":
                # p_y = i * (Y_{1,-1} + Y_{1,+1}) / sqrt(2)
                terms.append(OrbitalTerm(int(idx), n_c, 1, -1, 1.0j * complex(c) * inv_rt2, False))
                terms.append(OrbitalTerm(int(idx), n_c, 1, +1, 1.0j * complex(c) * inv_rt2, False))
            else:
                raise ValueError(f"Unknown p-orbital axis {axis!r}; expected 'x', 'y', or 'z'")
        return cls(terms=terms, name=name, screening=screening)

    def to_c_dict(self, screening: Optional[str] = None) -> Dict[str, Any]:
        """Serialize to korringa::InitialStateSpec C-API dictionary."""
        return {
            "n_core": int(self.n_core),
            "l_core": int(self.l_core),
            "j_core": 0.0,
            "screening": str(self.screening if screening is None else screening),
            "coherent_terms": [t.to_c_dict() for t in self.terms],
        }


__all__ = ["OrbitalTerm", "MolecularOrbital"]
