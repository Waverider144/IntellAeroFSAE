"""SI section loads with positive drag along x and lift along y."""

from pathlib import Path
import numpy as np
from .. import compat


def integrate(surface, labels, radiator, reaction, cfg):
    def measure(kind, mask):
        obj = compat.EngineeringObject(Path("."), dict(type=kind))
        face = {k: v[mask, None] for k, v in surface.items()}
        ctx = compat.FunctionObjectContext(
            0, 0.0, 0.0, {}, 0.0, None, None, surfaces={"wing": [face]}
        )
        obj.on_step(ctx)
        return obj.latest

    parts = {}
    for i in range(1, 4):
        loads = measure("forces", labels == i)
        parts[f"wing_{i}"] = [loads["force_" + axis] for axis in "xyz"]
    parts["radiator"] = reaction.tolist()
    drag, lift, _ = np.sum(list(parts.values()), axis=0)
    # Vertical load centroid at the axle plane, excluding the drag couple.
    fy = (
        surface["pressure"] * surface["n"][:, 1] - surface["traction"][:, 1]
    ) * surface["area"]
    if abs(lift) < 1e-12 or abs(drag) < 1e-12:
        raise ValueError("Undefined aerodynamic balance or L/D")
    cop = (fy @ surface["x"][:, 0] + reaction[1] * 0.95) / lift
    q = 0.5 * cfg["rho"] * cfg["speed"] ** 2
    flow = compat.surface_values(
        "surfaceFieldValue", dict(operation="massFlowRate"), radiator
    )
    return {
        "CL*A": lift / q,
        "CD*A": drag / q,
        "L/D": -lift / drag,
        "CoP_x": cop,
        "%Front": 100 * (1 - cop / cfg["wheelbase"]),
        "component_forces": parts,
        "y+": measure("yplus", slice(None)),
        "mdot_rad": flow["massFlowRate"],
    }
