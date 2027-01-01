"""Tests for machine-readable repository DAG freshness and P1/P2 security guards."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import threading

from fsae_aero.gui.server import create_server


def test_repo_dag_is_current_and_complete():
    root = Path(__file__).resolve().parents[1]
    dag_path = root / "docs" / "repo_dag.json"
    assert dag_path.is_file()
    assert (root / "AGENTS.md").is_file()
    assert (root / "docs" / "AUDIT_REPORT.md").is_file()

    dag = json.loads(dag_path.read_text(encoding="utf-8"))
    assert dag["schema_version"] == "intellaero-fsae.repo-dag/1"
    assert dag["meta"]["cycle_count"] == 0, f"Import cycles must be 0, got {dag['cycles']}"
    assert dag["cycles"] == []
    recorded_paths = {m["path"] for m in dag["modules"]}
    actual_paths = {
        p.relative_to(root).as_posix() for p in (root / "src" / "fsae_aero").rglob("*.py")
    }
    assert recorded_paths == actual_paths
    assert all(m["docstring"] for m in dag["modules"]), "All Python modules should have docstrings"
    assert "blind-probe" in dag["cli_commands"]
    assert "/api/hardware" in dag["gui_endpoints"]["GET"]
    assert "/api/post/delta" in dag["gui_endpoints"]["POST"]
    assert "fsae_porous_implicit_cuda_dev" in dag["native_symbols"]["native/fsae_cutcell_srd.h"]
    assert "native/fsae_octree_fr.h" in dag["native_symbols"]

    cuda_py = (root / "src" / "fsae_aero" / "physics" / "octree_fr_cuda.py").read_text(encoding="utf-8")
    bound_syms = set(re.findall(r"lib\.(fsae_octree_fr_\w+|fsae_wafr_\w+)", cuda_py))
    header_syms = set(dag["native_symbols"]["native/fsae_octree_fr.h"])
    assert bound_syms, "Expected octree FR CUDA ctypes bindings"
    assert bound_syms <= header_syms, f"Missing header ABI symbols in DAG: {sorted(bound_syms - header_syms)}"


def test_studio_server_blocks_cross_origin_and_non_loopback_host():
    root = Path(__file__).resolve().parents[1]
    js = (root / "src" / "fsae_aero" / "gui" / "static" / "app.js").read_text(encoding="utf-8")
    assert "function escapeHtml(" in js

    server = create_server("127.0.0.1", 0, preset_path="presets/fsae_pipeline.yaml")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Cross-origin POST must be rejected with 403 Forbidden
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/pipeline/reset",
            body=b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        resp_csrf = conn.getresponse()
        assert resp_csrf.status == 403
        conn.close()

        # DNS-rebinding non-loopback Host header on GET must be rejected with 403 Forbidden
        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn2.putrequest("GET", "/api/catalog", skip_host=True)
        conn2.putheader("Host", "evil.example:8765")
        conn2.endheaders()
        resp_dns = conn2.getresponse()
        assert resp_dns.status == 403
        conn2.close()

        # Same-origin loopback POST must succeed
        conn3 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn3.request(
            "POST",
            "/api/pipeline/reset",
            body=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://localhost:{port}",
            },
        )
        resp_ok = conn3.getresponse()
        assert resp_ok.status == 200
        conn3.close()
    finally:
        server.shutdown()
        server.server_close()
