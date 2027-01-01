"""Unified factory translating high-level case config & UI specs into validated HPACFRConfig."""

from __future__ import annotations

from typing import Any

from ..config_schema import validate_capability_matrix
from .hp_ac_fr_solver import HPACFRConfig


def resolve_ground_bc(
    cfg: dict[str, Any],
    *,
    base_bc_types: tuple[str, str, str, str, str, str] = ("inlet", "outlet", "slip", "slip", "slip", "slip"),
    speed: float = 0.0,
) -> tuple[tuple[str, str, str, str, str, str], float, str]:
    """Resolve z-min ground boundary condition & speed without silently dropping moving ground."""
    ground_bc = cfg.get("ground_bc")
    moving_flag = cfg.get("moving_ground")
    g_speed_raw = float(cfg.get("ground_speed", speed))
    if ground_bc is not None:
        gb = str(ground_bc).strip().lower()
    elif moving_flag is True:
        gb = "moving_wall"
    elif moving_flag is False:
        gb = "slip"
    elif g_speed_raw != 0.0:
        gb = "moving_wall"
    else:
        gb = "slip"

    bc_list = list(base_bc_types)
    if gb == "moving_wall":
        bc_list[4] = "wall"
        g_speed = g_speed_raw
    elif gb == "stationary_wall":
        bc_list[4] = "wall"
        g_speed = 0.0
    elif gb == "slip":
        bc_list[4] = "slip"
        g_speed = 0.0
    else:
        raise ValueError(f"Unsupported ground_bc={gb!r}; expected moving_wall, stationary_wall, or slip")
    return tuple(bc_list), g_speed, gb


def convert_wheels_cfg(cfg: dict[str, Any], *, speed: float = 0.0) -> tuple[dict[str, Any], ...]:
    """Convert ``wheels`` list (WheelSpec or dict) and optional ``wheel_cfg`` into FR wheel dicts."""
    out: list[dict[str, Any]] = []
    wheel_cfg = cfg.get("wheel_cfg") or {}
    if str(wheel_cfg.get("model", "rwbc")).strip().lower() == "off" and "wheels" not in cfg:
        return ()

    for item in cfg.get("wheels", ()) or ():
        if not isinstance(item, dict):
            continue
        origin = item.get("origin", item.get("center"))
        if origin is None:
            continue
        radius = float(item.get("radius", wheel_cfg.get("radius", 0.3185)))
        width = float(item.get("width", wheel_cfg.get("width", 0.226)))
        if "omega" in item:
            om = float(item["omega"])
        elif "rpm" in item:
            om = float(item["rpm"]) * (2.0 * 3.141592653589793 / 60.0)
        else:
            om = float(cfg.get("wheel_omega", speed / max(radius, 1e-6)))
        out.append({"origin": tuple(float(v) for v in origin), "radius": radius, "width": width, "omega": om})

    if not out and "wheel_cfg" in cfg and "origin" in wheel_cfg and str(wheel_cfg.get("model", "rwbc")).lower() != "off":
        radius = float(wheel_cfg.get("radius", 0.228))
        width = float(wheel_cfg.get("width", 0.185))
        om = float(wheel_cfg.get("omega", cfg.get("wheel_omega", speed / max(radius, 1e-6))))
        out.append({"origin": tuple(float(v) for v in wheel_cfg["origin"]), "radius": radius, "width": width, "omega": om})
    return tuple(out)


def convert_radiators_cfg(cfg: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Convert ``porous_cores`` list and optional boxed ``radiator`` dict into FR radiator zones."""
    out: list[dict[str, Any]] = []
    cooling_cfg = cfg.get("cooling_cfg") or {}
    ags_open = max(float(cooling_cfg.get("ags_opening", 1.0)), 1e-3)

    for core in cfg.get("porous_cores", ()) or ():
        if not isinstance(core, dict):
            continue
        center = tuple(float(v) for v in core["center"])
        size = tuple(float(v) for v in core["size"])
        bmin = tuple(c - 0.5 * s for c, s in zip(center, size))
        bmax = tuple(c + 0.5 * s for c, s in zip(center, size))
        local_ags = max(float(core.get("ags_open_fraction", ags_open)), 1e-3)
        scale = 1.0 / (local_ags * local_ags)
        d_n = float(core.get("d_n", 0.0)) * scale
        f_n = float(core.get("f_n", 0.0)) * scale
        d_t = float(core.get("d_t", d_n))
        f_t = float(core.get("f_t", f_n))
        norm = str(core.get("normal_axis", "x")).strip().lower()
        if norm == "y":
            D = (d_t, d_n, d_t)
            F = (f_t, f_n, f_t)
        elif norm == "z":
            D = (d_t, d_t, d_n)
            F = (f_t, f_t, f_n)
        else:
            D = (d_n, d_t, d_t)
            F = (f_n, f_t, f_t)
        out.append({"min": bmin, "max": bmax, "D": D, "F": F})

    rad = cfg.get("radiator")
    if isinstance(rad, dict) and (rad.get("D", 0.0) > 0.0 or rad.get("F", 0.0) > 0.0):
        scale = 1.0 / (ags_open * ags_open)
        D_s = float(rad.get("D", 0.0)) * scale
        F_s = float(rad.get("F", 0.0)) * scale
        if "min" in rad and "max" in rad:
            out.append({"min": tuple(rad["min"]), "max": tuple(rad["max"]), "D": (D_s, D_s, D_s), "F": (F_s, F_s, F_s)})
        elif "center" in rad and "size" in rad:
            c = tuple(float(v) for v in rad["center"])
            sz = tuple(float(v) for v in rad["size"])
            out.append(
                {
                    "min": tuple(ci - 0.5 * si for ci, si in zip(c, sz)),
                    "max": tuple(ci + 0.5 * si for ci, si in zip(c, sz)),
                    "D": (D_s, D_s, D_s),
                    "F": (F_s, F_s, F_s),
                }
            )
    return tuple(out)


def build_fr_config(
    cfg: dict[str, Any],
    *,
    domain_origin: tuple[float, float, float],
    domain_size: tuple[float, float, float],
    init_level: int = 1,
    max_level: int = 3,
    backend: str = "native_cpu",
    base_bc_types: tuple[str, str, str, str, str, str] = ("inlet", "outlet", "slip", "slip", "slip", "slip"),
    p_init: int | None = None,
    ref_area: float = 1.0,
    ibm_eta: float | None = None,
    ibm_eps: float | None = None,
    local_timestep: bool = True,
) -> tuple[HPACFRConfig, dict[str, Any]]:
    """Construct validated ``HPACFRConfig`` from unified case config."""
    speed = max(float(cfg.get("speed", 25.0)), 1e-6)
    rho = float(cfg.get("rho", 1.225))
    nu_raw = float(cfg.get("nu", float(cfg.get("mu", 1.8e-5)) / rho))
    length = min(float(v) for v in domain_size)
    h_min = length / float(1 << max(int(max_level), 1))
    p_eff = max(2, int(cfg.get("fr_order", 2) if p_init is None else p_init))
    turb_model = str(cfg.get("turb_model", "none"))
    ti = cfg.get("time_integration") or {}
    caps = validate_capability_matrix(
        backend=backend,
        p_init=p_eff,
        turb_model=turb_model,
        time_scheme=str(ti.get("scheme", "ssprk3")),
        lts_enabled=bool((cfg.get("lts") or {}).get("enabled", False)),
        dual_time_enabled=bool((cfg.get("dual_time") or {}).get("enabled", False)),
        pmg_enabled=bool((cfg.get("multigrid") or {}).get("enabled", False)),
    )

    bc_types, g_speed, gb_name = resolve_ground_bc(cfg, base_bc_types=base_bc_types, speed=speed)
    wheels = convert_wheels_cfg(cfg, speed=speed)
    radiators = convert_radiators_cfg(cfg)
    cornering = cfg.get("cornering")

    fr_cfg = HPACFRConfig(
        p_init=caps["p_init"],
        p_min=caps["p_min"],
        p_max=max(caps["p_init"], 4),
        node_type="gauss",
        flux_type="bassi_exact",
        init_level=int(init_level),
        max_level=int(max_level),
        nu=max(nu_raw, 0.01 * speed * h_min),
        rho=rho,
        zeta=float(cfg.get("zeta", max(4.0, 0.1 * speed * speed))),
        u_ref=speed,
        ref_area=float(ref_area),
        bc_types=bc_types,
        inlet_vel=(speed, 0.0, 0.0),
        domain_origin=domain_origin,
        domain_size=domain_size,
        ibm_eta=float(0.02 * h_min / speed if ibm_eta is None else ibm_eta),
        ibm_eps=float(0.65 * h_min if ibm_eps is None else ibm_eps),
        ground_speed=g_speed,
        wheels=wheels,
        radiators=radiators,
        cornering=cornering,
        turb_model=caps["turb_model"],
        n_var=caps["n_var"],
        local_timestep=bool(local_timestep),
        backend=caps["backend"],
    )
    meta = {
        "ground_bc": gb_name,
        "ground_speed": g_speed,
        "n_wheels": len(wheels),
        "n_radiators": len(radiators),
        "turb_model": caps["turb_model"],
        "n_var": caps["n_var"],
        "backend": caps["backend"],
    }
    return fr_cfg, meta
