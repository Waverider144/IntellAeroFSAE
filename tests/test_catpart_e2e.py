"""Unit and E2E tests for CATIA V5 (.CATPart/.cgr) ingestion and CAD pipeline wiring."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import threading
from urllib.request import Request, urlopen

import numpy as np

from fsae_aero import cli
from fsae_aero.geometry import ingest
from fsae_aero.gui.server import create_server
from fsae_aero.workflows.pipeline import EngineeringPipeline


def _encode_cgr_varint(n: int) -> bytes:
    if n < 255:
        return bytes([n])
    return b"\xff" + struct.pack("<I", n)


def _encode_uint24_be(idx: int) -> bytes:
    return bytes([(idx >> 16) & 0xFF, (idx >> 8) & 0xFF, idx & 0xFF])


def _make_synthetic_catpart(path: Path) -> Path:
    """Create a minimal valid V5_CFV2 binary .CATPart representing a closed box."""
    # Closed unit box (8 vertices -> 12 triangles via ind + strip + fan)
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    # Mix all 2-bit codes: 0->3 floats, 3->2 floats (reuse X), 2->1 float (reuse X,Y), 1->0 floats
    codes = [0, 0, 3, 2, 0, 0, 3, 1]
    pts[2, 0] = pts[1, 0]
    pts[3, 0] = pts[2, 0]
    pts[3, 1] = pts[2, 1]
    pts[6, 0] = pts[5, 0]
    pts[7] = pts[6]  # replaced z test with 0
    # Use valid non-collapsed 8th vertex via code=3
    codes[7] = 3
    pts[7] = np.array([1.0, 0.0, 1.0], dtype=np.float32)

    # Actually let's use exact coordinates for a clean closed cube:
    # Make vertices strictly in order where reuse matches!
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # v0: code 0 (3)
            [1.0, 0.0, 0.0],  # v1: code 0 (3)
            [1.0, 1.0, 0.0],  # v2: code 3 (Y,Z; X=1)
            [1.0, 1.0, 1.0],  # v3: code 2 (Z; X=1, Y=1)
            [0.0, 1.0, 0.0],  # v4: code 0 (3)
            [0.0, 1.0, 1.0],  # v5: code 2 (Z; X=0, Y=1)
            [0.0, 0.0, 1.0],  # v6: code 3 (Y,Z; X=0)
            [1.0, 0.0, 1.0],  # v7: code 0 (3)
        ],
        dtype=np.float32,
    )
    codes = [0, 0, 3, 2, 0, 2, 3, 0]
    packed_codes = bytearray((len(codes) + 3) // 4)
    for i, c in enumerate(codes):
        packed_codes[i // 4] |= (c & 3) << (2 * (i % 4))

    float_list: list[float] = []
    for c, (x, y, z) in zip(codes, verts):
        if c == 0:
            float_list.extend([x, y, z])
        elif c == 3:
            float_list.extend([y, z])
        elif c == 2:
            float_list.append(z)
    float_bytes = struct.pack(f"<{len(float_list)}f", *float_list)

    # 3 faces covering all 6 faces (12 triangles) of the box:
    # Face 0: 4 independent triangles (bottom & top): (0,2,1),(0,4,2) + (6,7,3),(6,3,5)
    f0_idx = [0, 2, 1, 0, 4, 2, 6, 7, 3, 6, 3, 5]
    face0 = (
        bytes([0x01, 0x41])  # ind triangles, uint24 BE indices
        + _encode_cgr_varint(4)
        + _encode_cgr_varint(len(f0_idx))
        + b"".join(_encode_uint24_be(i) for i in f0_idx)
    )
    # Face 1: 1 triangle strip (front + right sides): [0, 1, 6, 7, 2, 3] -> 4 tris
    f1_idx = [0, 1, 6, 7, 2, 3]
    face1 = (
        bytes([0x01, 0x42])  # strip, uint24 BE
        + _encode_cgr_varint(1)
        + _encode_cgr_varint(len(f1_idx))
        + _encode_cgr_varint(len(f1_idx))
        + b"".join(_encode_uint24_be(i) for i in f1_idx)
    )
    # Face 2: 2 triangle fans (back + left, uint16 BE indices):
    f2_fan0 = [4, 5, 3, 2]  # back: (4,5,3), (4,3,2)
    f2_fan1 = [0, 6, 5, 4]  # left: (0,6,5), (0,5,4)
    face2 = (
        bytes([0x01, 0x04])  # fan, uint16 BE
        + _encode_cgr_varint(2)
        + _encode_cgr_varint(len(f2_fan0) + len(f2_fan1))
        + _encode_cgr_varint(len(f2_fan0))
        + _encode_cgr_varint(len(f2_fan1))
        + b"".join(struct.pack(">H", i) for i in f2_fan0 + f2_fan1)
    )

    mds = bytearray()
    mds.extend(b"\x00" * 16)
    mds.extend(b"\x04\xfd\xff" + b"\x00" * 16)
    mds.extend(b"\xff\xff\x02\x00\x01")
    mds.extend(_encode_cgr_varint(len(verts)))
    mds.extend(_encode_cgr_varint(len(verts)))
    mds.extend(b"\x00\x00\x00\x00")
    mds.extend(packed_codes)
    mds.extend(_encode_cgr_varint(len(float_list)))
    mds.extend(float_bytes)
    # Empty normal table (4 int16) + face header
    mds.extend(_encode_cgr_varint(4) + b"\x00" * 8)
    mds.extend(b"\x00\x04\x02\x0a")
    mds.extend(_encode_cgr_varint(3))
    mds.extend(face0 + face1 + face2)

    stream_off = 0x40
    nested_payload = b"V5_CFV2\x00" + b"\x00" * (stream_off - 8) + bytes(mds)
    dir_entry = (
        "MainDataStream\x00\x00".encode("utf-16le")
        + b"\x00" * 16
        + struct.pack(">IIII", 2, stream_off, len(mds), len(mds))
    )
    nested_dir = b"CATIA_V5 CB0001\x00" + dir_entry
    rel_dir_off = len(nested_payload)
    nested = bytearray(nested_payload + nested_dir)
    struct.pack_into(">II", nested, 8, rel_dir_off, len(nested_dir))

    outer_prefix = b"V5_CFV2\x00" + struct.pack(">II", 0, 0) + b"OUTER_HDR"
    outer = outer_prefix + bytes(nested)
    path.write_bytes(outer)
    return path


def test_catpart_ingest_strips_fans_and_decimate(tmp_path: Path) -> None:
    cat = _make_synthetic_catpart(tmp_path / "box.CATPart")
    surf = ingest.load(cat, units="m", ride_height=0.05)
    assert len(surf.triangles) == 12
    assert np.isclose(surf.triangles[:, :, 2].min(), 0.05)
    assert np.isclose(surf.triangles[:, :, 2].max(), 1.05)

    # Verify decimation caps dense triangle soups while preserving bounds
    rng = np.random.default_rng(7)
    dense = np.repeat(surf.triangles, 10, axis=0) + rng.normal(0.0, 0.002, (120, 3, 3))
    dec = ingest.decimate_triangles(dense, 24)
    assert 0 < len(dec) <= 24


def test_catpart_pipeline_server_and_cli_e2e(tmp_path: Path) -> None:
    cat = _make_synthetic_catpart(tmp_path / "car_box.CATPart")
    cfg = cli.case_config("presets/fsae_pipeline.yaml", "off")
    pipe = EngineeringPipeline(
        cfg,
        backend="native_cpu",
        output_dir=tmp_path / "pipe_out",
        cad_path=cat,
    )
    assert pipe.stages["import_cad"].status == "converged"
    snap = pipe.run(from_stage="cutcell_mesh", to_stage="report")
    stages = {s["stage_id"]: s for s in snap["stages"]}
    assert stages["cutcell_mesh"]["summary"]["balanced_2to1"] is True
    assert stages["cutcell_mesh"]["summary"]["closure_max_abs"] <= 1e-12
    assert np.isfinite(snap["kpis"]["CL*A"])
    assert Path(snap["report_files"]["markdown"]).is_file()
    assert Path(snap["report_files"]["vtu"]).is_file()

    # Live HTTP server /api/pipeline/import + /api/pipeline/run E2E
    server = create_server("127.0.0.1", 0, preset_path="presets/fsae_pipeline.yaml")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/pipeline/import",
            data=json.dumps({"path": str(cat)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            imported = json.loads(resp.read().decode("utf-8"))
        assert imported["ok"] is True
        assert imported["pipeline"]["mesh"]["n_triangles"] == 12

        run_req = Request(
            f"http://127.0.0.1:{port}/api/pipeline/run",
            data=json.dumps({"from_stage": "cutcell_mesh", "to_stage": "solve"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(run_req, timeout=30) as resp:
            solved = json.loads(resp.read().decode("utf-8"))
        assert solved["ok"] is True
        assert len(solved["pipeline"]["residual_history"]) > 0
    finally:
        server.shutdown()
        server.server_close()

    # CLI E2E with --cad
    rc = cli.main(
        [
            "pipeline",
            "--cad",
            str(cat),
            "--diff",
            "off",
            "--output",
            str(tmp_path / "cli_out"),
            "--json",
        ]
    )
    assert rc == 0
