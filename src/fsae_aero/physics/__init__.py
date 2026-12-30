"""IntellAero FSAE physics solvers (high-order AC-FR, h/p-AMR, smooth SDF adjoint)."""

from .fr_adjoint import FRDiscreteAdjoint, FRLinearization, fr_steady_solve
from .hp_ac_fr_solver import (
    HPACFRConfig,
    HPAdaptationReport,
    HPAdaptiveACFRSolver,
    SectionSolver,
    ZeroOverheadADSwitch,
    normalize_turb_model,
    section,
)

__all__ = [
    "FRDiscreteAdjoint",
    "FRLinearization",
    "HPACFRConfig",
    "HPAdaptationReport",
    "HPAdaptiveACFRSolver",
    "SectionSolver",
    "ZeroOverheadADSwitch",
    "fr_steady_solve",
    "normalize_turb_model",
    "section",
]
