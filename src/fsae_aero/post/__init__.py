"""Automotive OEM & Formula Student CFD post-processing suite (Phases 1-3)."""

from .adv_vortex import compute_velocity_gradient, extract_liutex_core_points, identify_vortices
from .delta_report import generate_ab_delta_report
from .modal_aero import curle_acoustic_power, exact_dmd, snapshot_pod, surface_pressure_psd
from .suite import run_postprocessing_suite
from .trad_post import (
    component_force_breakdown,
    cumulative_force_development,
    surface_oilflow_separation,
    total_pressure_coefficient,
    wake_slice_cpt,
    yplus_quality_report,
)
from .vd_bridge import (
    AeroMapTable,
    build_aeromap_table,
    compute_cooling_pareto,
    compute_vd_sensitivities,
    export_adams_aer,
    export_carmaker,
    export_simulink_mat,
    export_vd_bundle,
    export_vigrade_aer,
)
from .wake_drag import (
    ab_drag_delta,
    cogotti_micro_drag_plane,
    nearfield_drag_buildup,
    onorato_wake_decomposition,
    volumetric_exergy_destruction,
)

__all__ = [
    "AeroMapTable",
    "ab_drag_delta",
    "build_aeromap_table",
    "cogotti_micro_drag_plane",
    "component_force_breakdown",
    "compute_cooling_pareto",
    "compute_vd_sensitivities",
    "compute_velocity_gradient",
    "cumulative_force_development",
    "curle_acoustic_power",
    "exact_dmd",
    "export_adams_aer",
    "export_carmaker",
    "export_simulink_mat",
    "export_vd_bundle",
    "export_vigrade_aer",
    "extract_liutex_core_points",
    "generate_ab_delta_report",
    "identify_vortices",
    "nearfield_drag_buildup",
    "onorato_wake_decomposition",
    "run_postprocessing_suite",
    "snapshot_pod",
    "surface_oilflow_separation",
    "surface_pressure_psd",
    "total_pressure_coefficient",
    "volumetric_exergy_destruction",
    "wake_slice_cpt",
    "yplus_quality_report",
]
