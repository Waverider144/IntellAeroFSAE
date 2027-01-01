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
from .octree_lts import BucketedOctreeLTS, LTSStats
from .octree_pmg import (
    DualTimeBDF2Report,
    DualTimeBDF2Solver,
    OctreePMGReport,
    OctreePMGSolver,
    rk324_step_octree,
    rkc2_step_octree,
)
from .wafr_mass import WAFRMassOperator, curved_brinkman_weights

__all__ = [
    "BucketedOctreeLTS",
    "DualTimeBDF2Report",
    "DualTimeBDF2Solver",
    "FRDiscreteAdjoint",
    "FRLinearization",
    "HPACFRConfig",
    "HPAdaptationReport",
    "HPAdaptiveACFRSolver",
    "LTSStats",
    "OctreePMGReport",
    "OctreePMGSolver",
    "SectionSolver",
    "WAFRMassOperator",
    "ZeroOverheadADSwitch",
    "curved_brinkman_weights",
    "fr_steady_solve",
    "normalize_turb_model",
    "rk324_step_octree",
    "rkc2_step_octree",
    "section",
]
