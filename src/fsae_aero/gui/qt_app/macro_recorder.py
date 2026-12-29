"""Reproducible Python / CLI macro recorder for Qt Studio actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MacroRecorder:
    """Record interactive GUI workflow steps and export a standalone Python script."""

    preset_path: str = "presets/fsae_pipeline.yaml"
    backend: str = "native_cpu"
    steps: list[str] = field(default_factory=list)

    def record_cad_import(self, path: str | Path) -> None:
        self.steps.append(f"pipe.load_cad({str(path)!r})")

    def record_param(self, stage_id: str, key: str, value: Any) -> None:
        self.steps.append(f"pipe.update_param({stage_id!r}, {key!r}, {value!r})")

    def record_init(self) -> None:
        self.steps.append("pipe.initialize_solution()")

    def record_clear(self) -> None:
        self.steps.append("pipe.clear_solution()")

    def record_run(self, from_stage: str | None = None, to_stage: str | None = None) -> None:
        self.steps.append(f"pipe.run(from_stage={from_stage!r}, to_stage={to_stage!r})")

    def record_dynamic(self, maneuver: str = "all") -> None:
        self.steps.append(f"pipe.run_dynamic(maneuver={maneuver!r})")

    def record_post(self, vd_format: str = "all") -> None:
        self.steps.append(f"pipe.run_postprocessing(post_mode='all', vd_format={vd_format!r})")

    def to_python_script(self) -> str:
        body = "\n".join(f"    {line}" for line in self.steps) or "    pipe.run()"
        return (
            '"""Auto-generated reproducible IntellAero-FSAE Studio macro."""\n\n'
            "from fsae_aero import cli\n"
            "from fsae_aero.workflows.pipeline import EngineeringPipeline\n\n\n"
            "def main() -> None:\n"
            f"    cfg = cli.case_config({self.preset_path!r}, 'adjoint')\n"
            f"    pipe = EngineeringPipeline(cfg, backend={self.backend!r})\n"
            f"{body}\n\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
