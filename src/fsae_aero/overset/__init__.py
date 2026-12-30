"""Overset (Chimera) grid assembly, conservative coupling, and differentiable adjoint."""

from .assembly import (
    ACTIVE,
    HOLE,
    RECEPTOR,
    OversetAssembly,
    OversetZone,
    assemble_overset,
    cutcell_mesh_to_overset_zone,
)
from .coupled_solver import OversetCoupledACSolver, overset_steady_solve
from .fr_overset import (
    HighOrderOversetFRCoupler,
    SlidingWheelFRCoupler,
    make_curved_hex_collar_mesh,
)
from .interpolation import (
    OversetWeights,
    apply_fringe_flux_correction,
    build_interpolation_operator,
)

__all__ = [
    "HOLE",
    "ACTIVE",
    "RECEPTOR",
    "OversetZone",
    "OversetAssembly",
    "assemble_overset",
    "cutcell_mesh_to_overset_zone",
    "OversetWeights",
    "build_interpolation_operator",
    "apply_fringe_flux_correction",
    "OversetCoupledACSolver",
    "overset_steady_solve",
    "HighOrderOversetFRCoupler",
    "SlidingWheelFRCoupler",
    "make_curved_hex_collar_mesh",
]
