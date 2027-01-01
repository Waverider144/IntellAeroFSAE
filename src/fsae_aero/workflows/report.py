"""Portable engineering reports, VTU export and optional ParaView screenshots."""

from base64 import b64encode
from collections.abc import Mapping
from html import escape
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings
from xml.etree import ElementTree as ET

import numpy as np


def write_vtu(
    path, vertices, cells, point_data=None, cell_data=None, *, hex_order="tensor"
):
    """Write triangles, quads or hexes. HexMesh uses tensor order, or pass 'vtk'."""
    vertices = np.asarray(vertices, dtype=float)
    cells = np.asarray(cells)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite xyz vertices")
    if (
        cells.ndim != 2
        or cells.shape[1] not in (3, 4, 8)
        or cells.dtype.kind not in "iu"
        or not len(cells)
        or cells.min() < 0
        or cells.max() >= len(vertices)
    ):
        raise ValueError("Invalid triangle, quad or hex connectivity")
    count, width = cells.shape
    if hex_order not in ("tensor", "vtk"):
        raise ValueError("Unknown hex ordering")
    if width == 8 and hex_order == "tensor":
        cells = cells[:, [0, 4, 6, 2, 1, 5, 7, 3]]
    root = ET.Element(
        "VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian"
    )
    piece = ET.SubElement(
        ET.SubElement(root, "UnstructuredGrid"),
        "Piece",
        NumberOfPoints=str(len(vertices)),
        NumberOfCells=str(count),
    )

    def array(parent, name, values, components=1, dtype="Float64"):
        node = ET.SubElement(
            parent,
            "DataArray",
            type=dtype,
            Name=name,
            NumberOfComponents=str(components),
            format="ascii",
        )
        node.text = " ".join(map(str, values.ravel()))

    for tag, fields, size in (
        ("PointData", point_data, len(vertices)),
        ("CellData", cell_data, count),
    ):
        parent = ET.SubElement(piece, tag)
        for name, field in (fields or {}).items():
            values = np.asarray(field, dtype=float)
            if values.ndim not in (1, 2) or len(values) != size or not values.size:
                raise ValueError(f"Invalid {tag} shape for {name}")
            array(parent, name, values, values.size // size)
    array(ET.SubElement(piece, "Points"), "Points", vertices, 3)
    topology = ET.SubElement(piece, "Cells")
    array(topology, "connectivity", cells, dtype="Int64")
    array(topology, "offsets", width * np.arange(1, count + 1), dtype="Int64")
    array(topology, "types", np.full(count, {3: 5, 4: 9, 8: 12}[width]), dtype="UInt8")
    path = Path(path)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _render_view(source, output, field, mode):
    """Run inside pvpython. The flow direction is x."""
    from paraview import simple as pv

    data = pv.XMLUnstructuredGridReader(FileName=[source])
    data.UpdatePipeline()
    if field not in data.PointData.keys():
        if field not in data.CellData.keys():
            raise ValueError(f"Field {field} is absent")
        data = pv.CellDatatoPointData(Input=data)
        data.UpdatePipeline()
    x0, x1, y0, y1, z0, z1 = data.GetDataInformation().GetBounds()
    center = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    plot = data
    if mode == "Cpt":
        plot = pv.Slice(Input=data)
        plot.SliceType = "Plane"
        plot.SliceType.Origin = [x0 + 0.8 * (x1 - x0), *center[1:]]
        plot.SliceType.Normal = [1, 0, 0]
    elif mode == "streamlines":
        plot = pv.StreamTracer(Input=data, SeedType="Line")
        plot.Vectors = ["POINTS", field]
        x = x0 + 0.05 * (x1 - x0)
        plot.SeedType.Point1 = [x, y0, center[2]]
        plot.SeedType.Point2 = [x, y1, center[2]]
        plot.SeedType.Resolution = 40
        plot.MaximumStreamlineLength = 2 * (x1 - x0)
    plot.UpdatePipeline()
    if not plot.GetDataInformation().GetNumberOfPoints():
        raise ValueError("Empty view")
    view = pv.CreateRenderView()
    view.ViewSize = [1280, 800]
    display = pv.Show(plot, view)
    pv.ColorBy(display, ("POINTS", field))
    display.RescaleTransferFunctionToDataRange(True, False)
    display.SetScalarBarVisibility(view, True)
    view.CameraFocalPoint = center
    view.CameraPosition = np.add(
        center, [1, 0, 0] if mode == "Cpt" else [1, -2, 2]
    ).tolist()
    view.CameraViewUp = [0, 0, 1]
    view.ResetCamera()
    pv.SaveScreenshot(output, view)


def _format(value):
    if value is None:
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


_LABELS = {
    "ride_height_front": "Front height (m)",
    "ride_height_rear": "Rear height (m)",
    "pitch_deg": "Pitch (°)",
    "yaw_deg": "Yaw (°)",
    "speed": "Speed (m/s)",
    "wall_sec": "Wall time (s)",
    "warm_from": "Warm start row",
    "CL*A": "CL*A (m²)",
    "CD*A": "CD*A (m²)",
    "CoP_x": "CoP_x (m)",
    "dCLA_dhf": "Front height slope (m²/m)",
    "dCLA_dpitch": "Pitch slope (m²/°)",
    "mdot_rad": "Radiator mass flow (kg/s)",
    "delta_z": "Vertical deflection, delta_z (m)",
    "compliance": "Compliance (J)",
    "sigma_max": "Peak von Mises stress (Pa)",
    "pnorm_mises": "Von Mises p-norm (Pa)",
    "SF": "Safety factor",
    "limit": "Limit (m)",
    "passed": "Passed",
    "pad_200N": "200 N pad (150 × 150 mm)",
    "point_50N": "50 N point load",
}


def _summary(values, prefix=""):
    for key, value in values.items():
        key = _LABELS.get(key, key)
        if isinstance(value, Mapping):
            yield from _summary(value, prefix + key + " / ")
        elif np.isscalar(value) or value is None:
            yield (prefix + key, value)


class ReportGenerator:
    """Generate matching Markdown and standalone HTML from SI solver outputs."""

    def __init__(self, output_dir, title="Aerodynamics and wing structure"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.title = title

    write_vtu = staticmethod(write_vtu)

    def render(self, vtu, mode="Cp", *, field=None, pvpython="pvpython", timeout=60):
        """Return a PNG path, or retain the VTU alone if rendering is unavailable."""
        fields = {"Cp": "Cp", "Cpt": "Cpt", "streamlines": "U", "displacement": "u_s"}
        if mode not in fields:
            raise ValueError(f"Expected a view from {tuple(fields)}")
        source = Path(vtu).resolve(strict=True)
        executable = shutil.which(pvpython)
        if not executable:
            return None
        # Keep rendering isolated from the solver and its Python installation.
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        if env.get("CUDA_VISIBLE_DEVICES") == "":
            env.update(LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe")
        output = self.output_dir / f"{source.stem}-{mode}.png"
        with tempfile.TemporaryDirectory(dir=self.output_dir) as tmp:
            png = Path(tmp).resolve() / "view.png"
            try:
                subprocess.run(
                    [
                        executable,
                        "--force-offscreen-rendering",
                        str(Path(__file__).resolve()),
                        str(source),
                        str(png),
                        field or fields[mode],
                        mode,
                    ],
                    cwd=tmp,
                    env=env,
                    timeout=timeout,
                    check=True,
                    capture_output=True,
                )
                png.replace(output)
            except (OSError, subprocess.SubprocessError) as exc:
                warnings.warn(
                    f"Skipping {mode} image, VTU retained. {exc}", RuntimeWarning
                )
                return None
        return output

    def generate(
        self,
        kpis,
        *,
        aeromap=None,
        fsi=None,
        scrutineering=None,
        audit_gate=None,
        figures=None,
    ):
        """Write report.md and report.html. figures maps captions to rendered PNGs."""

        def md(value):
            return escape(_format(value)).replace("|", "&#124;").replace("\n", " ")

        markdown = ["# " + md(self.title)]
        html = [
            '<!doctype html><html lang="en"><meta charset="utf-8">',
            f"<title>{escape(self.title)}</title>",
            """<style>
                body{max-width:74rem;margin:3rem auto;padding:0 2rem;color:#172e44;
                font:16px/1.5 system-ui,sans-serif}h2{margin-top:2rem;color:#14655f}
                section{overflow:auto}table{border-collapse:collapse;width:100%}
                th,td{text-align:right;padding:.45rem .8rem;white-space:nowrap}
                th:first-child,td:first-child{text-align:left}th{background:#173952;color:white}
                tr:nth-child(even){background:#eef5f6}td{font-variant-numeric:tabular-nums}
                img{max-width:100%}</style>""",
            f"<body><h1>{escape(self.title)}</h1>",
        ]

        def table(title, headers, rows):
            rows = list(rows)
            if not rows:
                return
            markdown.extend(["", "## " + title, ""])
            html.append(f"<section><h2>{title}</h2><table>")
            for index, row in enumerate([headers, *rows]):
                tag = "th" if index == 0 else "td"
                html.append(
                    "<tr>"
                    + "".join(f"<{tag}>{escape(_format(v))}</{tag}>" for v in row)
                    + "</tr>"
                )
                markdown.append("| " + " | ".join(map(md, row)) + " |")
                if index == 0:
                    markdown.append("|" + "---|" * len(headers))
            html.append("</table></section>")

        aero = dict(kpis)
        embedded_audit = aero.pop("audit_gate", None)
        gate_data = audit_gate if audit_gate is not None else embedded_audit
        forces = aero.pop("component_forces", {})
        yplus = aero.pop("y+", {})
        table("Aerodynamics", ("Metric", "Value"), _summary(aero))
        table(
            "Component forces",
            ("Component", "Fx (N)", "Fy (N)", "Fz (N)"),
            ((k, *v) for k, v in forces.items()),
        )
        table("Wall resolution", ("y+ statistic", "Value"), _summary(yplus))
        if aeromap:
            keys = list(aeromap[0])
            table(
                "Aero map",
                ["Row", *(_LABELS.get(k, k) for k in keys)],
                ([i, *(r.get(k) for k in keys)] for i, r in enumerate(aeromap)),
            )
        table(
            "Wing response",
            ("Metric", "Value"),
            _summary(fsi or {}),
        )
        table(
            "Scrutineering",
            ("Check", "Result"),
            _summary(scrutineering or {}),
        )
        if gate_data:
            cf = gate_data.get("cross_fidelity") or {}
            od = gate_data.get("off_design") or {}
            mc = gate_data.get("manufacturing_cliff") or {}
            gate_rows = [
                ("Overall Verdict", gate_data.get("verdict", "PASS")),
                ("Cross-Fidelity Retention", cf.get("retention")),
                ("Cross-Fidelity Status", cf.get("status")),
                ("Off-Design Worst Regression", od.get("worst_regression_frac")),
                ("Off-Design Status", od.get("status")),
                ("Manufacturing Cliff (1sigma / Net Gain)", mc.get("sigma_to_gain")),
                ("Manufacturing Cliff Status", mc.get("status")),
                ("Audit Reasons", "; ".join(gate_data.get("reasons") or [])),
            ]
            table("Post-Optimization Audit Gate", ("Check", "Result"), gate_rows)
        for label, path in (figures or {}).items():
            if path is None:
                continue
            path = Path(path)
            data = b64encode(path.read_bytes()).decode("ascii")
            html.append(
                f'<figure><img alt="{escape(label)}" src="data:image/png;base64,{data}">'
                f"<figcaption>{escape(label)}</figcaption></figure>"
            )
            markdown.append(
                f"\n![{md(label)}](<{os.path.relpath(path,self.output_dir)}>)"
            )
        html.append("</body></html>")
        paths = self.output_dir / "report.md", self.output_dir / "report.html"
        for path, lines in zip(paths, (markdown, html)):
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return paths


if __name__ == "__main__":
    _render_view(*sys.argv[1:])
