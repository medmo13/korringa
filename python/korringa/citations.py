"""Runtime 256-bit citation bitset and BibTeX exporter for ``korringa``.

Mirrors the C ABI ``korringa_citation_set_t`` / ``korringa_citations_bibtex``
contract with pure-Python stdlib support so citation export works everywhere
(including ``numpy``-only installs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

# Bit index -> (tag, BibTeX entry)
_CITATIONS: tuple[tuple[str, str], ...] = (
    (
        "korringa1947",
        "@article{Korringa1947,\n  author={Korringa, J.},\n  title={On the calculation of the energy of a Bloch wave in a metal},\n  journal={Physica},\n  volume={13},\n  pages={392--400},\n  year={1947}\n}",
    ),
    (
        "kohn1954",
        '@article{KohnRostoker1954,\n  author={Kohn, W. and Rostoker, N.},\n  title={Solution of the Schr\\"{o}dinger equation in periodic lattices with an application to metallic lithium},\n  journal={Phys. Rev.},\n  volume={94},\n  pages={1111--1120},\n  year={1954}\n}',
    ),
    (
        "pendry1976",
        "@article{Pendry1976,\n  author={Pendry, J. B.},\n  title={Theory of photoemission},\n  journal={Surf. Sci.},\n  volume={57},\n  pages={679--705},\n  year={1976}\n}",
    ),
    (
        "barton1985",
        "@article{BartonShirley1985,\n  author={Barton, J. J. and Shirley, D. A.},\n  title={Curved-wavefront corrections for photoelectron scattering},\n  journal={Phys. Rev. B},\n  volume={32},\n  pages={1892--1905},\n  year={1985}\n}",
    ),
    (
        "rehr1990",
        "@article{RehrAlbers1990,\n  author={Rehr, J. J. and Albers, R. C.},\n  title={Scattering-matrix formulation of curved-wave multiple-scattering theory},\n  journal={Phys. Rev. B},\n  volume={41},\n  pages={8139--8149},\n  year={1990}\n}",
    ),
    (
        "brouder1988",
        "@article{Brouder1988,\n  author={Brouder, C.},\n  title={Thermal effects in X-ray absorption spectroscopy},\n  journal={J. Phys. C},\n  volume={21},\n  pages={5075--5086},\n  year={1988}\n}",
    ),
    (
        "saad1993",
        "@article{Saad1993,\n  author={Saad, Y.},\n  title={A flexible inner-outer preconditioned GMRES algorithm},\n  journal={SIAM J. Sci. Comput.},\n  volume={14},\n  pages={461--469},\n  year={1993}\n}",
    ),
    (
        "greengard2002",
        "@article{GreengardHuang2002,\n  author={Greengard, L. and Huang, J.},\n  title={A new version of the fast multipole method for screened Coulomb interactions in three dimensions},\n  journal={J. Comput. Phys.},\n  volume={180},\n  pages={642--658},\n  year={2002}\n}",
    ),
    (
        "sogabe2007",
        "@article{SogabeZhang2007,\n  author={Sogabe, T. and Zhang, S.-L.},\n  title={A COCR method for solving complex symmetric linear systems},\n  journal={J. Comput. Appl. Math.},\n  volume={199},\n  pages={297--306},\n  year={2007}\n}",
    ),
    (
        "osnabrugge2016",
        "@article{Osnabrugge2016,\n  author={Osnabrugge, G. and Leedumrongwatthanakun, S. and Vellekoop, I. M.},\n  title={A convergent Born series for solving the inhomogeneous Helmholtz equation},\n  journal={J. Comput. Phys.},\n  volume={322},\n  pages={113--124},\n  year={2016}\n}",
    ),
    (
        "pendry1980",
        "@article{Pendry1980,\n  author={Pendry, J. B.},\n  title={Reliability factors for LEED calculations},\n  journal={J. Phys. C},\n  volume={13},\n  pages={937--944},\n  year={1980}\n}",
    ),
    (
        "hedin1971",
        "@article{HedinLundqvist1971,\n  author={Hedin, L. and Lundqvist, B. I.},\n  title={Explicit local exchange-correlation potentials},\n  journal={J. Phys. C},\n  volume={4},\n  pages={2064--2083},\n  year={1971}\n}",
    ),
    (
        "tanuma1994",
        "@article{Tanuma1994,\n  author={Tanuma, S. and Powell, C. J. and Penn, D. R.},\n  title={Calculations of electron inelastic mean free paths. V},\n  journal={Surf. Interface Anal.},\n  volume={21},\n  pages={165--176},\n  year={1994}\n}",
    ),
    (
        "risbo1996",
        "@article{Risbo1996,\n  author={Risbo, T.},\n  title={Fourier transform summation of Legendre series and D-functions},\n  journal={J. Geodesy},\n  volume={70},\n  pages={383--396},\n  year={1996}\n}",
    ),
    (
        "vandervorst1990",
        "@article{VanDerVorst1990,\n  author={van der Vorst, H. A. and Melissen, J. B. M.},\n  title={A Petrov-Galerkin type method for solving $Ax=b$, where $A$ is symmetric complex},\n  journal={IEEE Trans. Magn.},\n  volume={26},\n  pages={706--708},\n  year={1990}\n}",
    ),
    (
        "vandervorst1992",
        "@article{VanDerVorst1992,\n  author={van der Vorst, H. A.},\n  title={Bi-CGSTAB: A fast and smoothly converging variant of Bi-CG for the solution of nonsymmetric linear systems},\n  journal={SIAM J. Sci. Stat. Comput.},\n  volume={13},\n  pages={631--644},\n  year={1992}\n}",
    ),
    (
        "seahdench1979",
        "@article{SeahDench1979,\n  author={Seah, M. P. and Dench, W. A.},\n  title={Quantitative electron spectroscopy of surfaces: A standard data base for electron inelastic mean free paths in solids},\n  journal={Surf. Interface Anal.},\n  volume={1},\n  pages={2--11},\n  year={1979}\n}",
    ),
    (
        "dirachara1967",
        "@article{Hara1967,\n  author={Hara, S.},\n  title={The scattering of slow electrons by hydrogen molecules},\n  journal={J. Phys. Soc. Jpn.},\n  volume={22},\n  pages={710--718},\n  year={1967}\n}",
    ),
    (
        "wiscombe1980",
        "@article{Wiscombe1980,\n  author={Wiscombe, W. J.},\n  title={Improved Mie scattering algorithms},\n  journal={Appl. Opt.},\n  volume={19},\n  pages={1505--1509},\n  year={1980}\n}",
    ),
    (
        "berrut2004",
        "@article{BerrutTrefethen2004,\n  author={Berrut, J.-P. and Trefethen, L. N.},\n  title={Barycentric Lagrange interpolation},\n  journal={SIAM Rev.},\n  volume={46},\n  pages={501--517},\n  year={2004}\n}",
    ),
    (
        "todorovic2019",
        "@article{Todorovic2019BOSS,\n  author={Todorovi\\'{c}, M. and Gutmann, M. U. and Corander, J. and Rinke, P.},\n  title={Bayesian inference of atomistic structure in functional materials},\n  journal={npj Comput. Mater.},\n  volume={5},\n  pages={35},\n  year={2019},\n  doi={10.1038/s41524-019-0175-2}\n}",
    ),
)

_TAG_TO_BIT: dict[str, int] = {tag: idx for idx, (tag, _) in enumerate(_CITATIONS)}


@dataclass
class CitationSet:
    """256-bit runtime citation selector matching ``korringa_citation_set_t``."""

    bits: list[int]

    def __init__(self, tags: Iterable[str] = ("korringa1947", "kohn1954", "pendry1976")) -> None:
        self.bits = [0, 0, 0, 0]
        for t in tags:
            self.add(t)

    def add(self, tag: str) -> None:
        idx = _TAG_TO_BIT.get(str(tag).strip().lower())
        if idx is not None:
            self.bits[idx // 64] |= 1 << (idx % 64)

    def to_bibtex(self) -> str:
        entries = []
        for idx, (_, bib) in enumerate(_CITATIONS):
            if self.bits[idx // 64] & (1 << (idx % 64)):
                entries.append(bib)
        return "\n\n".join(entries) + ("\n" if entries else "")


def get_bibtex(
    methods: Sequence[str] | None = None,
    *,
    include_fmm: bool = False,
    include_thermal: bool = True,
    include_boss: bool = False,
    xc_model: str = "hedin_lundqvist_complex",
    imfp_model: str = "tpp2m",
) -> str:
    """Return canonical BibTeX entries for the active solver/propagator/physics stack."""
    c = CitationSet(["korringa1947", "kohn1954", "pendry1976", "barton1985", "risbo1996", "wiscombe1980"])
    xc_low = str(xc_model).lower()
    if "hedin" in xc_low or xc_low.startswith("hl"):
        c.add("hedin1971")
    elif "dirac" in xc_low or "hara" in xc_low:
        c.add("dirachara1967")
    imfp_low = str(imfp_model).lower()
    if "seah" in imfp_low:
        c.add("seahdench1979")
    elif "hedin" in imfp_low:
        c.add("hedin1971")
    else:
        c.add("tanuma1994")
    if include_thermal:
        c.add("brouder1988")
    if include_fmm:
        c.add("greengard2002")
    if include_boss:
        c.add("todorovic2019")
    for m in methods or ():
        low = str(m).lower()
        if "boss" in low:
            c.add("todorovic2019")
        if "fgmres" in low or "gmres" in low:
            c.add("saad1993")
        if "pcocr" in low or "cocr" in low:
            c.add("sogabe2007")
        if "cocg" in low:
            c.add("vandervorst1990")
        if "bicgstab" in low:
            c.add("vandervorst1992")
        if "cbs" in low:
            c.add("osnabrugge2016")
        if "fmm" in low:
            c.add("greengard2002")
        if "edgedp" in low or "rehr" in low:
            c.add("rehr1990")
        if "pendry" in low:
            c.add("pendry1980")
    return c.to_bibtex()


__all__ = ["CitationSet", "get_bibtex"]
