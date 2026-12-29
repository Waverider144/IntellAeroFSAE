"""Tests for Windows .exe packaging resources, frozen-app paths, specs, and CI workflow."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import yaml

from fsae_aero import cli, resources
from fsae_aero.workflows import showcase

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_resource_and_output_resolution(monkeypatch, tmp_path: Path) -> None:
    preset_sub = tmp_path / "presets"
    preset_sub.mkdir()
    preset_file = preset_sub / "fsae_pipeline.yaml"
    preset_file.write_text((REPO_ROOT / "presets" / "fsae_pipeline.yaml").read_text(), encoding="utf-8")

    sc_sub = tmp_path / "benchmarks" / "scorecards"
    sc_sub.mkdir(parents=True)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.chdir(tmp_path.parent)

    assert resources.bundle_root() == tmp_path
    assert resources.resolve_resource("presets/fsae_pipeline.yaml") == preset_file
    assert resources.default_user_output_dir() == Path.home() / "IntellAero-FSAE-Runs"
    assert showcase._repo_root() == tmp_path

    cfg = cli.case_config("presets/fsae_pipeline.yaml", "off")
    assert cfg["name"]


def test_windows_packaging_files_and_workflow_valid() -> None:
    win_dir = REPO_ROOT / "packaging" / "windows"
    launcher_src = (win_dir / "launcher.py").read_text(encoding="utf-8")
    spec_src = (win_dir / "IntellAeroFSAE.spec").read_text(encoding="utf-8")
    iss_src = (win_dir / "IntellAeroFSAE.iss").read_text(encoding="utf-8")
    ps1_src = (win_dir / "build_windows_installer.ps1").read_text(encoding="utf-8")

    ast.parse(launcher_src)
    ast.parse(spec_src)

    # Verify frozen GUI spec excludes heavy unused Qt modules & includes presets/scorecards
    assert "PySide6.QtWebEngineWidgets" in spec_src
    assert 'find_spec("intellfoam")' in spec_src
    assert '"presets"' in spec_src
    assert '"benchmarks/scorecards"' in spec_src

    # Verify Inno Setup x64 & per-user non-admin defaults
    assert "ArchitecturesAllowed=x64compatible" in iss_src
    assert "PrivilegesRequired=lowest" in iss_src
    assert "IntellAero-FSAE-Setup-" in iss_src
    assert "ISCC" in ps1_src

    # Verify launcher parser flags
    sys.path.insert(0, str(win_dir))
    try:
        import launcher  # type: ignore[import-not-found]

        args = launcher.build_parser().parse_args(["--case", "presets/fsae_pipeline.yaml", "--backend", "native_cpu"])
        assert args.case == "presets/fsae_pipeline.yaml"
        assert args.backend == "native_cpu"
    finally:
        sys.path.remove(str(win_dir))

    wf_path = REPO_ROOT / ".github" / "workflows" / "build-windows-exe.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert wf["jobs"]["build-windows-exe"]["runs-on"] == "windows-latest"
