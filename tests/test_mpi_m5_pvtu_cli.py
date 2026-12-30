"""M5 tests: distributed .pvtu/.vtu output and CLI --mpi execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


def test_mpirun_2_pvtu_and_cli_mpi(tmp_path: Path) -> None:
    """Verify write_distributed_pvtu and `fsae_aero.cli solve --mesh-mode fr_hp --fr-order 2 --mpi` under mpirun -np 2."""
    mpirun = shutil.which("mpirun")
    assert mpirun is not None
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"

    # 1. Test write_distributed_pvtu under mpirun -np 2
    pvtu_dir = tmp_path / "pvtu_out"
    script = tmp_path / "mpi_m5_pvtu.py"
    script.write_text(
        f"""
import numpy as np
from mpi4py import MPI
from fsae_aero.parallel import write_distributed_pvtu

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
centers = np.array([[float(rank), 0.1, 0.2], [float(rank) + 0.5, 0.1, 0.2]], dtype=float)
dx = np.full(2, 0.25, dtype=float)
data = {{
    "pressure": np.array([1.0 + rank, 2.0 + rank], dtype=float),
    "velocity": np.array([[20.0, 0.0, 0.0], [19.5, 0.1, -0.1]], dtype=float),
}}
p = write_distributed_pvtu({repr(str(pvtu_dir))}, "field", centers, dx, data, comm=comm)
assert str(p).endswith("field.pvtu")
""",
        encoding="utf-8",
    )
    subprocess.run([mpirun, "-np", "2", sys.executable, str(script)], env=env, check=True)

    pvtu = pvtu_dir / "field.pvtu"
    assert pvtu.is_file()
    root = ET.parse(pvtu).getroot()
    assert root.tag == "VTKFile"
    assert root.attrib["type"] == "PUnstructuredGrid"
    pieces = [el.attrib["Source"] for el in root.findall(".//Piece")]
    assert pieces == ["field_rank0.vtu", "field_rank1.vtu"]
    for src in pieces:
        vtu_file = pvtu_dir / src
        assert vtu_file.is_file()
        vtu_root = ET.parse(vtu_file).getroot()
        assert vtu_root.attrib["type"] == "UnstructuredGrid"

    # 2. Test CLI `solve --mesh-mode fr_hp --fr-order 2 --mpi --json` under mpirun -np 2
    cli_out = tmp_path / "cli_pvtu"
    proc = subprocess.run(
        [
            mpirun,
            "-np",
            "2",
            sys.executable,
            "-m",
            "fsae_aero.cli",
            "solve",
            "presets/fsae_pipeline.yaml",
            "--mesh-mode",
            "fr_hp",
            "--fr-order",
            "2",
            "--mpi",
            "--output",
            str(cli_out),
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["ok"] is True
    assert report["data"]["mpi_size"] == 2
    assert report["data"]["mesh_mode"] == "fr_hp"
    assert report["data"]["p_order"] == 2
    assert len(report["data"]["forces"]) == 3
    assert (cli_out / "solution_fr_hp.pvtu").is_file()
    assert (cli_out / "solution_fr_hp_rank0.vtu").is_file()
    assert (cli_out / "solution_fr_hp_rank1.vtu").is_file()
