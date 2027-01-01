"""Independent shape maps and constrained aerostructural optimization."""

from .adjoint_time import (
    IFTAdjointResult,
    IFTAdjointSolver,
    RevolveCheckpointer,
    RevolveStats,
)
from .fsi_adjoint import (
    CoupledFSIAdjoint,
    FRCoupledFSIAdjoint,
    FRRigidAeroAdjoint,
    RigidAeroAdjoint,
)
from .driver import FSAEAeroStructOptimizer, FSAEConstraintSet
from .guardrails import (
    GeometricGuardrailSet,
    KeepOutEnvelopeConstraint,
    PreflightAuditReport,
    TrustRegionDecision,
    TrustRegionStepGuard,
    add_le_te_twist_lock,
    evaluate_curvature_limit,
    evaluate_separation_sensor,
    evaluate_slot_proximity,
    evaluate_thickness_and_le_radius,
    ks_max,
    ks_min,
    preflight_optimization_audit,
)
from .parameterization import (
    CamberThicknessCST,
    CompositeAeroStructParam,
    CSTAirfoil,
    FFDCage,
    MultiElementWingParam,
)
from .sobolev_smoother import (
    build_surface_laplacian,
    class_a_g1_blend_mask,
    project_sensitivity_to_modes,
    sobolev_smooth_class_a,
    sobolev_smooth_gradient,
)

__all__ = [
    "CamberThicknessCST",
    "CoupledFSIAdjoint",
    "FRCoupledFSIAdjoint",
    "FRRigidAeroAdjoint",
    "GeometricGuardrailSet",
    "IFTAdjointResult",
    "IFTAdjointSolver",
    "KeepOutEnvelopeConstraint",
    "PreflightAuditReport",
    "RevolveCheckpointer",
    "RevolveStats",
    "RigidAeroAdjoint",
    "TrustRegionDecision",
    "TrustRegionStepGuard",
    "CompositeAeroStructParam",
    "CSTAirfoil",
    "FFDCage",
    "FSAEAeroStructOptimizer",
    "FSAEConstraintSet",
    "MultiElementWingParam",
    "add_le_te_twist_lock",
    "build_surface_laplacian",
    "class_a_g1_blend_mask",
    "evaluate_curvature_limit",
    "evaluate_separation_sensor",
    "evaluate_slot_proximity",
    "evaluate_thickness_and_le_radius",
    "ks_max",
    "ks_min",
    "preflight_optimization_audit",
    "project_sensitivity_to_modes",
    "sobolev_smooth_class_a",
    "sobolev_smooth_gradient",
]
