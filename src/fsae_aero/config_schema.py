"""Single source of truth for IntellAero-FSAE case configuration, validation, and UI metadata.

Note: This module intentionally has NO imports from ``cli`` or ``gui`` so that both
CLI and GUI (Web Studio / Qt Desktop) share one schema without import cycles.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import yaml

from .budget import positive
from .resources import resolve_resource

TURB_MODEL_OPTIONS: tuple[str, ...] = (
    "none",
    "wale",
    "mixing_length",
    "sa",
    "sst",
    "sst_2003",
    "sst_1994",
    "sst_wf",
    "sst_ddes",
    "sst_iddes",
)

GROUND_BC_OPTIONS: tuple[str, ...] = ("moving_wall", "stationary_wall", "slip")
TIME_SCHEME_OPTIONS: tuple[str, ...] = ("ssprk3", "rk324", "rkc2")
ADJOINT_MODE_OPTIONS: tuple[str, ...] = ("discrete", "ift", "revolve")
OPT_RECIPE_OPTIONS: tuple[str, ...] = ("fsae_downforce", "oem_drag", "custom")
OPT_STRATEGY_OPTIONS: tuple[str, ...] = ("adjoint_sqp", "adjoint_ego", "sensitivity_map_only")
WAD_MODE_OPTIONS: tuple[str, ...] = ("off", "oem_3pt", "sae_j1252_6pt")

_TWO_EQ_SST_MODELS: tuple[str, ...] = (
    "sst",
    "sst_2003",
    "sst_1994",
    "sst_wf",
    "sst_ddes",
    "sst_iddes",
)


def validate_finite_float(
    name: str,
    value: Any,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    positive_only: bool = False,
) -> float:
    """Parse ``value`` as a strictly finite float and enforce optional range bounds."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric float, got bool {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive_only and val <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def normalize_turb_model_name(name: str | None) -> str:
    """Validate and normalize a turbulence model name."""
    norm = str(name or "none").strip().lower()
    if norm not in TURB_MODEL_OPTIONS:
        raise ValueError(f"Unsupported turb_model={name!r}; expected one of {TURB_MODEL_OPTIONS}")
    return norm


def validate_capability_matrix(
    *,
    backend: str = "native_cpu",
    p_init: int = 2,
    p_min: int | None = None,
    turb_model: str = "none",
    time_scheme: str = "ssprk3",
    lts_enabled: bool = False,
    dual_time_enabled: bool = False,
    pmg_enabled: bool = False,
) -> dict[str, Any]:
    """Validate solver feature combinations and derive consistent capability settings."""
    be = str(backend).strip().lower()
    if be not in ("native_cpu", "cuda", "numpy"):
        raise ValueError(f"Unsupported backend={backend!r}")

    p = int(p_init)
    if p < 2 or p > 4:
        raise ValueError(f"FR polynomial order fr_order must be in 2..4, got {p}")

    turb = normalize_turb_model_name(turb_model)
    n_var = 6 if turb in _TWO_EQ_SST_MODELS else 4

    if be == "cuda":
        if p < 3 or (p_min is not None and int(p_min) < 3):
            raise ValueError(f"GPU octree FR strictly requires p >= 3 (got p_init={p}, p_min={p_min})")
        if n_var != 4:
            raise ValueError(
                f"GPU octree FR currently supports n_var=4 models (none/wale/mixing_length); got turb_model={turb!r} (n_var={n_var})"
            )

    ts = str(time_scheme).strip().lower()
    if ts not in TIME_SCHEME_OPTIONS:
        raise ValueError(f"Unsupported time_scheme={time_scheme!r}; expected one of {TIME_SCHEME_OPTIONS}")

    if lts_enabled and dual_time_enabled:
        raise ValueError("Explicit BucketedOctreeLTS and DualTimeBDF2 cannot be active simultaneously")
    if lts_enabled and pmg_enabled:
        raise ValueError("Explicit BucketedOctreeLTS and OctreePMGSolver cannot be active simultaneously")

    return {
        "backend": be,
        "p_init": p,
        "p_min": 3 if be == "cuda" else (2 if p_min is None else int(p_min)),
        "turb_model": turb,
        "n_var": n_var,
        "time_scheme": ts,
    }


def _check_fields(data: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    if not isinstance(data, dict) or not set(required) <= data.keys() <= set(required) | set(optional):
        raise ValueError(f"Expected fields {required}, optional {optional}")


def case_config(path: str | Any, diff: str | None = None) -> dict[str, Any]:
    """Load and validate an IntellAero-FSAE case YAML configuration."""
    with resolve_resource(path).open() as stream:
        cfg = yaml.safe_load(stream)

    _check_fields(
        cfg,
        (
            "name",
            "mesh",
            "speed",
            "ground_speed",
            "rho",
            "mu",
            "wheelbase",
            "steps",
            "wheel_omega",
            "wall_law",
            "radiator",
            "differentiation",
        ),
        (
            "fsi",
            "optimization",
            "wheels",
            "porous_cores",
            "fan_disks",
            "mesh_mode",
            "fr_order",
            "fr_init_level",
            "turb_model",
            "residual_interval",
            "ground_bc",
            "moving_ground",
            "wheelbase_m",
            "cornering",
            "wheel_cfg",
            "cooling_cfg",
            "cad_opt",
            "time_integration",
            "multigrid",
            "dual_time",
            "lts",
            "mass_operator",
            "adjoint",
            "preview_mode",
            "tolerance",
            "cfl",
            "nu",
            "zeta",
            "adapt_hp",
        ),
    )
    if "turb_model" in cfg:
        cfg["turb_model"] = normalize_turb_model_name(cfg["turb_model"])
    if "mesh_mode" in cfg and cfg["mesh_mode"] not in ("fr_hp", "fr_overset"):
        raise ValueError("mesh_mode must be fr_hp or fr_overset")
    if "fr_order" in cfg:
        p_ord = positive(cfg["fr_order"], "fr_order", True)
        if not 2 <= p_ord <= 4:
            raise ValueError("fr_order must be in 2..4")
    if "ground_bc" in cfg and str(cfg["ground_bc"]) not in GROUND_BC_OPTIONS:
        raise ValueError(f"ground_bc must be one of {GROUND_BC_OPTIONS}")
    if "residual_interval" in cfg:
        ri = cfg["residual_interval"]
        if ri != "auto":
            positive(ri, "residual_interval", True)

    if "wheels" in cfg:
        from .physics.rotating_wheel import WheelSpec

        if not isinstance(cfg["wheels"], list):
            raise ValueError("wheels must be a list of wheel definitions")
        for idx, item in enumerate(cfg["wheels"]):
            if not isinstance(item, dict):
                raise ValueError(f"wheels[{idx}] must be a mapping")
            if "origin" in item and "center" not in item:
                orig = item["origin"]
                if (
                    not isinstance(orig, (list, tuple))
                    or len(orig) != 3
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in orig)
                ):
                    raise ValueError(f"wheels[{idx}].origin must be 3 finite numbers")
            else:
                WheelSpec(**item)

    if "porous_cores" in cfg:
        from .physics.porous_cooling import PorousCoreSpec

        if not isinstance(cfg["porous_cores"], list):
            raise ValueError("porous_cores must be a list")
        for idx, item in enumerate(cfg["porous_cores"]):
            if not isinstance(item, dict):
                raise ValueError(f"porous_cores[{idx}] must be a mapping")
            spec = PorousCoreSpec(**item)
            if not spec.name or len(spec.center) != 3 or len(spec.size) != 3:
                raise ValueError(f"porous_cores[{idx}] invalid name/center/size")
            if any(not math.isfinite(v) or v <= 0 for v in spec.size):
                raise ValueError(f"porous_cores[{idx}].size must be positive")
            if spec.d_n < 0 or spec.f_n < 0 or not 0.0 <= spec.ags_open_fraction <= 1.0:
                raise ValueError(f"porous_cores[{idx}] invalid d_n/f_n or ags_open_fraction")

    if "fan_disks" in cfg:
        from .physics.porous_cooling import FanDiskSpec

        if not isinstance(cfg["fan_disks"], list):
            raise ValueError("fan_disks must be a list")
        for idx, item in enumerate(cfg["fan_disks"]):
            if not isinstance(item, dict):
                raise ValueError(f"fan_disks[{idx}] must be a mapping")
            spec = FanDiskSpec(**item)
            if (
                not spec.name
                or len(spec.center) != 3
                or spec.r_tip <= 0
                or not 0 <= spec.r_hub < spec.r_tip
                or spec.thickness <= 0
                or spec.rpm < 0
            ):
                raise ValueError(f"fan_disks[{idx}] invalid fan geometry or rpm")

    if "fsi" in cfg:
        opts = cfg["fsi"]
        _check_fields(
            opts,
            (),
            (
                "enabled",
                "structure",
                "clearance",
                "incidence_deg",
                "level",
                "max_outer",
                "relaxation",
                "support_radius",
                "fluid_tol",
                "displacement_tol",
            ),
        )
        if type(opts.get("enabled", True)) is not bool:
            raise ValueError("fsi.enabled must be boolean")
        for key in (
            "clearance",
            "max_outer",
            "support_radius",
            "relaxation",
            "fluid_tol",
            "displacement_tol",
            "level",
        ):
            if key in opts:
                positive(opts[key], key, key in ("level", "max_outer"))
        if not 2 <= opts.get("level", 5) <= 19 or opts.get("relaxation", 0.85) > 1:
            raise ValueError("Invalid octree level or relaxation")
        _check_fields(
            opts.get("structure", {}),
            (),
            (
                "span",
                "chord",
                "thickness",
                "nx",
                "ny",
                "nz",
                "E0",
                "nu",
                "penal",
                "rho_elem",
                "sigma_allow",
            ),
        )

    if "optimization" in cfg:
        opt = cfg["optimization"]
        _check_fields(opt, ("demo", "method", "maxiter", "rear_area"))
        if opt["demo"] not in ("2d", "3d") or opt["method"] not in ("SLSQP", "L-BFGS-B"):
            raise ValueError("invalid optimization demo or method")
        positive(opt["rear_area"], "rear_area")
        positive(opt["maxiter"], "maxiter", True)
        if not {"span"} <= cfg.get("fsi", {}).get("structure", {}).keys() or "level" not in cfg["fsi"]:
            raise ValueError("optimization requires fsi.level and structure.span")

    if not isinstance(cfg["name"], str) or not cfg["name"]:
        raise ValueError("Invalid case name")
    _check_fields(cfg["mesh"], ("p", "level"), ("n_cells", "dofs"))
    _check_fields(cfg["radiator"], ("D", "F"), ("center", "size", "min", "max"))
    for key in ("speed", "rho", "mu", "wheelbase"):
        positive(cfg[key], key)
    rad_coeffs = [cfg["radiator"]["D"], cfg["radiator"]["F"]]
    for value in (cfg["wheel_omega"], cfg["ground_speed"], *rad_coeffs):
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("Expected finite speeds and porous coefficients")
    if min(rad_coeffs) < 0 or cfg["wall_law"] not in ("spalding", "reichardt"):
        raise ValueError("Invalid porous coefficient or wall law")

    ad = cfg["differentiation"]
    _check_fields(ad, ("enabled", "mode"))
    if type(ad["enabled"]) is not bool or ad["mode"] != ("adjoint" if ad["enabled"] else "none"):
        raise ValueError("Inconsistent differentiation settings")
    if diff:
        cfg["differentiation"] = dict(
            enabled=diff == "adjoint",
            mode="adjoint" if diff == "adjoint" else "none",
        )
    return cfg


def resolve_effective_config(
    cfg: dict[str, Any],
    *,
    cli_overrides: dict[str, Any] | None = None,
    backend: str = "native_cpu",
) -> dict[str, Any]:
    """Merge ``CLI overrides (non-None) > case YAML > Schema defaults`` and validate capability matrix."""
    out = deepcopy(cfg)
    ov = cli_overrides or {}
    if ov.get("mesh_mode") is not None:
        out["mesh_mode"] = str(ov["mesh_mode"])
    else:
        out.setdefault("mesh_mode", "fr_hp")

    if ov.get("fr_order") is not None:
        out["fr_order"] = int(ov["fr_order"])
    else:
        out.setdefault("fr_order", 2)

    if ov.get("turb_model") is not None:
        out["turb_model"] = normalize_turb_model_name(ov["turb_model"])
    else:
        out["turb_model"] = normalize_turb_model_name(out.get("turb_model", "none"))

    if ov.get("ground_bc") is not None:
        out["ground_bc"] = str(ov["ground_bc"])

    if ov.get("residual_interval") is not None:
        out["residual_interval"] = ov["residual_interval"]
    else:
        out.setdefault("residual_interval", "auto")

    ti = out.setdefault("time_integration", {})
    if ov.get("time_scheme") is not None:
        ti["scheme"] = str(ov["time_scheme"])
    else:
        ti.setdefault("scheme", "ssprk3")
    if ov.get("rkc_stages") is not None:
        ti["rkc_stages"] = int(ov["rkc_stages"])
    else:
        ti.setdefault("rkc_stages", 6)

    pmg = out.setdefault("multigrid", {})
    if ov.get("pmg") is not None:
        pmg["enabled"] = bool(ov["pmg"])
    else:
        pmg.setdefault("enabled", False)

    dt_cfg = out.setdefault("dual_time", {})
    if ov.get("dual_time_dt") is not None:
        dt_cfg["enabled"] = True
        dt_cfg["dt_phys"] = validate_finite_float("dual_time_dt", ov["dual_time_dt"], positive_only=True)
    else:
        dt_cfg.setdefault("enabled", False)

    lts_cfg = out.setdefault("lts", {})
    if ov.get("lts_order") is not None:
        lts_cfg["enabled"] = True
        lts_cfg["order"] = int(ov["lts_order"])
    else:
        lts_cfg.setdefault("enabled", False)
    if ov.get("lts_rebucket_interval") is not None:
        lts_cfg["rebucket_interval"] = int(ov["lts_rebucket_interval"])
    if ov.get("lts_flow_aware") is not None:
        lts_cfg["flow_aware"] = bool(ov["lts_flow_aware"])

    wafr_cfg = out.setdefault("mass_operator", {})
    if ov.get("wafr") is not None:
        wafr_cfg["type"] = "wafr" if ov["wafr"] else "standard"
    else:
        wafr_cfg.setdefault("type", "standard")

    adj_cfg = out.setdefault("adjoint", {})
    if ov.get("adjoint_mode") is not None:
        adj_cfg["method"] = str(ov["adjoint_mode"])
    else:
        adj_cfg.setdefault("method", "discrete")
    if ov.get("revolve_slots") is not None:
        adj_cfg["checkpoints"] = int(ov["revolve_slots"])

    caps = validate_capability_matrix(
        backend=backend,
        p_init=int(out["fr_order"]),
        turb_model=out["turb_model"],
        time_scheme=ti["scheme"],
        lts_enabled=bool(lts_cfg.get("enabled", False)),
        dual_time_enabled=bool(dt_cfg.get("enabled", False)),
        pmg_enabled=bool(pmg.get("enabled", False)),
    )
    out["_resolved"] = caps
    return out


def export_ui_property_schema(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Unified property descriptor shared across Web Studio and Qt Desktop."""
    fsi = cfg.get("fsi", {})
    opt = cfg.get("optimization", {})
    rad = cfg.get("radiator", {})
    diff = cfg.get("differentiation", {})
    cad_opt = cfg.get("cad_opt", {})
    wheel_cfg = cfg.get("wheel_cfg", {})
    cooling_cfg = cfg.get("cooling_cfg", {})
    speed_val = float(cfg.get("speed", 25.0))
    turb_val = normalize_turb_model_name(cfg.get("turb_model", "none"))
    g_speed = float(cfg.get("ground_speed", speed_val))
    ground_bc_default = str(
        cfg.get("ground_bc", "moving_wall" if g_speed != 0.0 else "slip")
    )
    ti_cfg = cfg.get("time_integration", {})
    pmg_cfg = cfg.get("multigrid", {})
    dt_cfg = cfg.get("dual_time", {})
    lts_cfg = cfg.get("lts", {})
    mass_cfg = cfg.get("mass_operator", {})
    adj_cfg = cfg.get("adjoint", {})
    return {
        "import_cad": [
            {
                "key": "clearance",
                "label": "Front Ride Height",
                "unit": "m",
                "type": "number",
                "min": 0.001,
                "max": 2.0,
                "step": 0.002,
                "value": float(fsi.get("clearance", 0.027)),
            },
        ],
        "cutcell_mesh": [
            {
                "key": "mesh_mode",
                "label": "Discretization Mode",
                "unit": "mode",
                "type": "select",
                "options": ["fr_hp", "fr_overset"],
                "value": str(cfg.get("mesh_mode", "fr_hp")),
            },
            {
                "key": "fr_order",
                "label": "FR Polynomial Order",
                "unit": "p",
                "type": "int",
                "min": 2,
                "max": 4,
                "value": int(cfg.get("fr_order", 2)),
            },
            {
                "key": "level",
                "label": "Octree Refinement Level",
                "unit": "lvl",
                "type": "int",
                "min": 2,
                "max": 6,
                "value": int(fsi.get("level", 4)),
            },
        ],
        "physics_fsi": [
            {
                "key": "speed",
                "label": "Freestream & Ground Speed",
                "unit": "m/s",
                "type": "number",
                "min": 0.01,
                "max": 200.0,
                "step": 1.0,
                "value": speed_val,
            },
            {
                "key": "ground_bc",
                "label": "Ground Boundary Condition",
                "unit": "bc",
                "type": "select",
                "options": list(GROUND_BC_OPTIONS),
                "value": ground_bc_default,
            },
            {
                "key": "turb_model",
                "label": "Turbulence Model",
                "unit": "model",
                "type": "select",
                "options": list(TURB_MODEL_OPTIONS),
                "value": turb_val,
            },
            {
                "key": "E0",
                "label": "Effective CFRP Modulus",
                "unit": "Pa",
                "type": "number",
                "min": 1e3,
                "max": 1e13,
                "step": 500000.0,
                "value": float(fsi.get("structure", {}).get("E0", 12500000.0)),
            },
            {
                "key": "wheel_model",
                "label": "Wheel Rotation Model",
                "unit": "mode",
                "type": "select",
                "options": ["off", "rwbc", "mrf", "wm_ibm", "rotor_disk"],
                "value": str(wheel_cfg.get("model", "rwbc")),
            },
            {
                "key": "wheel_radius",
                "label": "Wheel Outer Radius",
                "unit": "m",
                "type": "number",
                "min": 0.02,
                "max": 2.0,
                "step": 0.005,
                "value": float(wheel_cfg.get("radius", 0.228)),
            },
            {
                "key": "wheel_width",
                "label": "Wheel Tire Width",
                "unit": "m",
                "type": "number",
                "min": 0.01,
                "max": 2.0,
                "step": 0.005,
                "value": float(wheel_cfg.get("width", 0.185)),
            },
            {
                "key": "ags_opening",
                "label": "AGS Shutter Opening",
                "unit": "0-1",
                "type": "number",
                "min": 0.0,
                "max": 1.0,
                "step": 0.1,
                "value": float(cooling_cfg.get("ags_opening", 1.0)),
            },
            {
                "key": "fan_rpm",
                "label": "Cooling Fan Speed",
                "unit": "rpm",
                "type": "number",
                "min": 0.0,
                "max": 30000.0,
                "step": 200.0,
                "value": float(cooling_cfg.get("fan_rpm", 3200.0)),
            },
            {
                "key": "radiator_D",
                "label": "Radiator Darcy D",
                "unit": "1/m2",
                "type": "number",
                "min": 0.0,
                "max": 1e9,
                "step": 5000.0,
                "value": float(rad.get("D", 100000.0)),
            },
            {
                "key": "radiator_F",
                "label": "Radiator Forchheimer F",
                "unit": "1/m",
                "type": "number",
                "min": 0.0,
                "max": 1e6,
                "step": 1.0,
                "value": float(rad.get("F", 10.0)),
            },
        ],
        "solve": [
            {
                "key": "diff_mode",
                "label": "Differentiation Switch",
                "unit": "mode",
                "type": "select",
                "options": ["off", "adjoint"],
                "value": "adjoint" if diff.get("enabled") else "off",
            },
            {
                "key": "time_scheme",
                "label": "Time Integration Scheme",
                "unit": "scheme",
                "type": "select",
                "options": list(TIME_SCHEME_OPTIONS),
                "value": str(ti_cfg.get("scheme", "ssprk3")),
            },
            {
                "key": "rkc_stages",
                "label": "RKC2 Chebyshev Stages",
                "unit": "stages",
                "type": "int",
                "min": 2,
                "max": 20,
                "value": int(ti_cfg.get("rkc_stages", 6)),
            },
            {
                "key": "pmg_enabled",
                "label": "FAS p-Multigrid",
                "unit": "mode",
                "type": "select",
                "options": ["off", "on"],
                "value": "on" if pmg_cfg.get("enabled") else "off",
            },
            {
                "key": "dual_time_dt",
                "label": "BDF2 Dual-Time Step (0=off)",
                "unit": "s",
                "type": "number",
                "min": 0.0,
                "max": 10.0,
                "step": 0.005,
                "value": float(dt_cfg.get("dt_phys", 0.0)) if dt_cfg.get("enabled") else 0.0,
            },
            {
                "key": "lts_enabled",
                "label": "Bucketed Octree LTS",
                "unit": "mode",
                "type": "select",
                "options": ["off", "on"],
                "value": "on" if lts_cfg.get("enabled") else "off",
            },
            {
                "key": "lts_order",
                "label": "LTS RK Order",
                "unit": "order",
                "type": "select",
                "options": ["2", "3"],
                "value": str(int(lts_cfg.get("order", 2))),
            },
            {
                "key": "lts_rebucket_interval",
                "label": "LTS Rebucket Interval",
                "unit": "steps",
                "type": "int",
                "min": 0,
                "max": 500,
                "value": int(lts_cfg.get("rebucket_interval", 0) or 0),
            },
            {
                "key": "lts_flow_aware",
                "label": "LTS Flow-Aware Rebucket",
                "unit": "mode",
                "type": "select",
                "options": ["off", "on"],
                "value": "on" if lts_cfg.get("flow_aware") else "off",
            },
            {
                "key": "wafr_enabled",
                "label": "WAFR Matrix-Free Mass",
                "unit": "mode",
                "type": "select",
                "options": ["off", "on"],
                "value": "on" if str(mass_cfg.get("type", "standard")) == "wafr" else "off",
            },
            {
                "key": "max_steps",
                "label": "Max Solver Steps",
                "unit": "steps",
                "type": "int",
                "min": 1,
                "max": 50000,
                "value": int(cfg.get("steps", 60)),
            },
            {
                "key": "residual_interval",
                "label": "Residual Check Interval",
                "unit": "steps",
                "type": "select",
                "options": ["auto", "1", "5", "10", "20"],
                "value": str(cfg.get("residual_interval", "auto")),
            },
        ],
        "aeromap_tolerance": [
            {
                "key": "diff_mode",
                "label": "Adjoint Tolerance Mode",
                "unit": "mode",
                "type": "select",
                "options": ["off", "adjoint"],
                "value": "adjoint" if diff.get("enabled") else "off",
            },
        ],
        "fsi_ad_optimize": [
            {
                "key": "diff_mode",
                "label": "AD Mode (--diff)",
                "unit": "mode",
                "type": "select",
                "options": ["off", "adjoint"],
                "value": "adjoint" if diff.get("enabled") else "off",
            },
            {
                "key": "adjoint_mode",
                "label": "Adjoint Method",
                "unit": "mode",
                "type": "select",
                "options": list(ADJOINT_MODE_OPTIONS),
                "value": str(adj_cfg.get("method", "discrete")),
            },
            {
                "key": "revolve_slots",
                "label": "Revolve Checkpoint Slots",
                "unit": "slots",
                "type": "int",
                "min": 1,
                "max": 256,
                "value": int(adj_cfg.get("checkpoints", 8)),
            },
            {
                "key": "cad_region",
                "label": "CAD Target Region",
                "unit": "box",
                "type": "select",
                "options": ["front_wing", "rear_wing", "diffuser", "sidepod", "all"],
                "value": str(cad_opt.get("region", "front_wing")),
            },
            {
                "key": "cad_opt_mode",
                "label": "CAD Param Mode",
                "unit": "type",
                "type": "select",
                "options": ["ffd", "rigid_rig"],
                "value": str(cad_opt.get("mode", "ffd")),
            },
            {
                "key": "linear_solver",
                "label": "Adjoint Linear Solver",
                "unit": "solver",
                "type": "select",
                "options": ["auto", "direct", "gmres", "bicgstab"],
                "value": str(cad_opt.get("linear_solver", "auto")),
            },
            {
                "key": "maxiter",
                "label": "Optimizer Max Iterations",
                "unit": "iter",
                "type": "int",
                "min": 1,
                "max": 50,
                "value": int(opt.get("maxiter", 4)),
            },
            {
                "key": "opt_recipe",
                "label": "Optimization Recipe",
                "unit": "recipe",
                "type": "select",
                "options": list(OPT_RECIPE_OPTIONS),
                "value": str(cad_opt.get("recipe", "fsae_downforce")),
            },
            {
                "key": "opt_strategy",
                "label": "Optimization Strategy",
                "unit": "strategy",
                "type": "select",
                "options": list(OPT_STRATEGY_OPTIONS),
                "value": str(cad_opt.get("strategy", "adjoint_sqp")),
            },
            {
                "key": "wad_mode",
                "label": "WAD Multi-Yaw Mode",
                "unit": "wad",
                "type": "select",
                "options": list(WAD_MODE_OPTIONS),
                "value": str(cad_opt.get("wad_mode", "off")),
            },
            {
                "key": "max_step_mm",
                "label": "Trust-Region Max Step",
                "unit": "mm",
                "type": "number",
                "min": 0.1,
                "max": 50.0,
                "step": 0.5,
                "value": float(cad_opt.get("max_step_mm", 5.0)),
            },
        ],
        "report": [
            {
                "key": "speed",
                "label": "Reference Speed",
                "unit": "m/s",
                "type": "number",
                "min": 0.01,
                "max": 200.0,
                "step": 1.0,
                "value": speed_val,
            },
        ],
    }
