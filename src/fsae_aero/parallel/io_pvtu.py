"""Distributed VTK XML (.vtu per rank + .pvtu master) writer for octree subdomains."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from ..workflows.report import write_vtu
from .comm import get_mpi_comm

_HEX_SIGNS = np.array(
    [
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, 0.5, 0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, -0.5],
        [0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)


def write_distributed_pvtu(
    output_dir: str | Path,
    stem: str,
    centers_owned: np.ndarray,
    dx_owned: np.ndarray,
    cell_data: dict[str, np.ndarray] | None = None,
    comm: Any = None,
) -> Path:
    """Write per-rank <stem>_rank<r>.vtu pieces and rank-0 <stem>.pvtu master index."""
    comm_obj = get_mpi_comm() if comm is None else comm
    rank = int(comm_obj.Get_rank())
    size = int(comm_obj.Get_size())

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    centers = np.asarray(centers_owned, dtype=np.float64)
    dx = np.asarray(dx_owned, dtype=np.float64)
    n_cells = int(len(centers))

    field_specs: list[tuple[str, int]] = []
    clean_data: dict[str, np.ndarray] = {}
    for name, arr in (cell_data or {}).items():
        val = np.asarray(arr, dtype=np.float64)
        n_comp = 1 if val.ndim == 1 else int(val.shape[1])
        field_specs.append((str(name), n_comp))
        clean_data[str(name)] = val

    piece_name = f"{stem}_rank{rank}.vtu"
    if n_cells > 0:
        verts = (centers[:, None, :] + dx[:, None, None] * _HEX_SIGNS[None, :, :]).reshape(-1, 3)
        cells = np.arange(n_cells * 8, dtype=np.int64).reshape(n_cells, 8)
        write_vtu(out_dir / piece_name, verts, cells, cell_data=clean_data, hex_order="tensor")

    has_piece = (rank, n_cells > 0, piece_name, field_specs)
    if size > 1:
        all_info = comm_obj.gather(has_piece, root=0)
    else:
        all_info = [has_piece]

    pvtu_path = out_dir / f"{stem}.pvtu"
    if rank == 0 and all_info is not None:
        root = ET.Element(
            "VTKFile", type="PUnstructuredGrid", version="0.1", byte_order="LittleEndian"
        )
        grid = ET.SubElement(root, "PUnstructuredGrid", GhostLevel="0")
        ET.SubElement(grid, "PPointData")
        pcell = ET.SubElement(grid, "PCellData")
        ref_specs: list[tuple[str, int]] = []
        for _, ok, _, specs in all_info:
            if ok and specs:
                ref_specs = specs
                break
        for fname, ncomp in ref_specs:
            ET.SubElement(
                pcell,
                "PDataArray",
                type="Float64",
                Name=fname,
                NumberOfComponents=str(ncomp),
            )
        ppoints = ET.SubElement(grid, "PPoints")
        ET.SubElement(ppoints, "PDataArray", type="Float64", NumberOfComponents="3")
        for _, ok, fname_piece, _ in sorted(all_info, key=lambda x: x[0]):
            if ok:
                ET.SubElement(grid, "Piece", Source=fname_piece)
        ET.ElementTree(root).write(pvtu_path, encoding="utf-8", xml_declaration=True)

    if size > 1:
        comm_obj.Barrier()
    return pvtu_path
