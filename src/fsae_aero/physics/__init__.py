"""IntellAero FSAE physics solvers (high-order AC-FR, h/p-AMR, smooth SDF adjoint)."""

from .fr_adjoint import FRDiscreteAdjoint, FRLinearization, fr_steady_solve
from .hp_ac_fr_solver import HPACFRConfig, HPAdaptationReport, HPAdaptiveACFRSolver

__all__ = [
    "FRDiscreteAdjoint",
    "FRLinearization",
    "HPACFRConfig",
    "HPAdaptationReport",
    "HPAdaptiveACFRSolver",
    "fr_steady_solve",
]
