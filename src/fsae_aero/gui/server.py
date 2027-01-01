"""Local HTTP server for the IntellAero-FSAE Studio workstation."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from typing import Any
from urllib.parse import unquote, urlparse, urlsplit
import webbrowser

from ..config_schema import case_config
from ..workflows.pipeline import EngineeringPipeline
from ..workflows.showcase import load_showcase_case, load_showcase_catalog

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StudioAppState:
    """Thread-safe pipeline and showcase state backing the HTTP API."""

    def __init__(
        self,
        preset_path: Path | str = "presets/fsae_pipeline.yaml",
        *,
        backend: str = "native_cpu",
        output_dir: Path | str = "build/studio_pipeline",
        cad_path: Path | str | None = None,
    ) -> None:
        self.preset_path = Path(preset_path)
        self.backend = backend
        self.output_dir = Path(output_dir)
        self.cad_path: Path | None = Path(cad_path) if cad_path is not None else None
        self.lock = threading.Lock()
        self.running = False
        self.pipeline = self._new_pipeline()

    def _new_pipeline(self) -> EngineeringPipeline:
        cfg = case_config(self.preset_path, "adjoint")
        return EngineeringPipeline(
            cfg,
            backend=self.backend,
            output_dir=self.output_dir,
            cad_path=self.cad_path,
        )

    def import_cad(self, path: str | Path) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot import CAD while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            snap = pipe.load_cad(path)
            with self.lock:
                self.cad_path = pipe.cad_path
            return snap
        finally:
            with self.lock:
                self.running = False

    def reset_pipeline(self) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot reset while a pipeline run is active")
            self.cad_path = None
            self.pipeline = self._new_pipeline()
            return self.pipeline.snapshot()

    def clear_solution(self) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot clear while a pipeline run is active")
            return self.pipeline.clear_solution()

    def initialize_solution(self) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot initialize while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            return pipe.initialize_solution()
        finally:
            with self.lock:
                self.running = False

    def update_param(self, stage_id: str, key: str, value: Any) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot edit parameters while solver is running")
            return self.pipeline.update_param(stage_id, key, value)

    def run_pipeline(
        self, *, from_stage: str | None = None, to_stage: str | None = None
    ) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("A pipeline execution is already in progress")
            self.running = True
            pipe = self.pipeline
        try:
            snap = pipe.run(from_stage=from_stage, to_stage=to_stage)
            return snap
        finally:
            with self.lock:
                self.running = False

    def run_dynamic(self, maneuver: str = "all") -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot run dynamic suite while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            return pipe.run_dynamic(maneuver=maneuver)
        finally:
            with self.lock:
                self.running = False

    def run_postprocessing(
        self, *, post_mode: str = "all", vd_format: str = "all"
    ) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot run post-processing while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            return pipe.run_postprocessing(post_mode=post_mode, vd_format=vd_format)
        finally:
            with self.lock:
                self.running = False

    def pipeline_snapshot(self) -> dict[str, Any]:
        with self.lock:
            snap = self.pipeline.snapshot()
            snap["running"] = self.running
            return snap

    def hardware_profile(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.pipeline._blind_hardware)

    def run_delta_analysis(
        self, *, variant_scale: float = 0.94, sobolev_radius: float = 0.08
    ) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot run A/B delta while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            return pipe.run_delta_analysis(
                variant_scale=variant_scale, sobolev_radius=sobolev_radius
            )
        finally:
            with self.lock:
                self.running = False

    def run_coastdown_validation(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot run coastdown while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            return pipe.run_coastdown_validation(body)
        finally:
            with self.lock:
                self.running = False

    def run_energy_lts(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise RuntimeError("Cannot run energy LTS while a pipeline run is active")
            self.running = True
            pipe = self.pipeline
        try:
            return pipe.run_energy_lts(body)
        finally:
            with self.lock:
                self.running = False


class StudioServer(ThreadingHTTPServer):
    """HTTP server holding shared StudioAppState."""

    daemon_threads = True

    def __init__(
        self, server_address: tuple[str, int], RequestHandlerClass: Any, app: StudioAppState
    ) -> None:
        self.app = app
        super().__init__(server_address, RequestHandlerClass)


class StudioHandler(BaseHTTPRequestHandler):
    """REST JSON and static asset request handler."""

    server: StudioServer

    @staticmethod
    def _is_loopback_host(host_header: str | None) -> bool:
        if not host_header:
            return True
        parsed = urlsplit(f"//{host_header.strip()}")
        return parsed.hostname in ("127.0.0.1", "localhost", "::1")

    @staticmethod
    def _is_allowed_origin(origin_header: str | None) -> bool:
        if not origin_header:
            return True
        parsed = urlsplit(origin_header.strip())
        return parsed.scheme in ("http", "https") and parsed.hostname in (
            "127.0.0.1",
            "localhost",
            "::1",
        )

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, rel_path: str) -> None:
        target = (STATIC_DIR / rel_path.lstrip("/")).resolve()
        if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_048_576:
            raise ValueError("Invalid JSON request size")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_loopback_host(self.headers.get("Host")):
            self._send_json(
                {"ok": False, "error": "Forbidden non-loopback Host header"},
                HTTPStatus.FORBIDDEN,
            )
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in ("/", "/index.html"):
            self._send_static("index.html")
            return
        if path.startswith("/static/"):
            self._send_static(path[len("/static/") :])
            return
        if path == "/api/catalog":
            self._send_json(
                {
                    "ok": True,
                    "cases": load_showcase_catalog(),
                    "pipeline": self.server.app.pipeline_snapshot(),
                }
            )
            return
        if path.startswith("/api/case/"):
            case_id = path[len("/api/case/") :]
            try:
                self._send_json({"ok": True, "case": load_showcase_case(case_id)})
            except KeyError as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        if path == "/api/pipeline":
            self._send_json({"ok": True, "pipeline": self.server.app.pipeline_snapshot()})
            return
        if path == "/api/hardware":
            self._send_json({"ok": True, "hardware": self.server.app.hardware_profile()})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if not self._is_loopback_host(self.headers.get("Host")) or not self._is_allowed_origin(
            self.headers.get("Origin")
        ):
            self._send_json(
                {"ok": False, "error": "Forbidden Host or cross-origin request"},
                HTTPStatus.FORBIDDEN,
            )
            return
        path = urlparse(self.path).path
        try:
            if path == "/api/pipeline/import":
                body = self._read_json()
                snap = self.server.app.import_cad(str(body["path"]))
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/param":
                body = self._read_json()
                snap = self.server.app.update_param(
                    str(body["stage_id"]), str(body["key"]), body["value"]
                )
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/run":
                body = self._read_json() if int(self.headers.get("Content-Length", "0")) else {}
                snap = self.server.app.run_pipeline(
                    from_stage=body.get("from_stage"),
                    to_stage=body.get("to_stage"),
                )
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/reset":
                snap = self.server.app.reset_pipeline()
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/clear":
                snap = self.server.app.clear_solution()
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/init":
                snap = self.server.app.initialize_solution()
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/dynamic":
                body = self._read_json() if int(self.headers.get("Content-Length", "0")) else {}
                snap = self.server.app.run_dynamic(str(body.get("maneuver", "all")))
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/pipeline/post":
                body = self._read_json() if int(self.headers.get("Content-Length", "0")) else {}
                snap = self.server.app.run_postprocessing(
                    post_mode=str(body.get("post_mode", "all")),
                    vd_format=str(body.get("vd_format", "all")),
                )
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/post/delta":
                body = self._read_json() if int(self.headers.get("Content-Length", "0")) else {}
                snap = self.server.app.run_delta_analysis(
                    variant_scale=float(body.get("variant_scale", 0.94)),
                    sobolev_radius=float(body.get("sobolev_radius", 0.08)),
                )
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/post/coastdown":
                body = self._read_json() if int(self.headers.get("Content-Length", "0")) else {}
                snap = self.server.app.run_coastdown_validation(body)
                self._send_json({"ok": True, "pipeline": snap})
                return
            if path == "/api/post/energy-lts":
                body = self._read_json() if int(self.headers.get("Content-Length", "0")) else {}
                snap = self.server.app.run_energy_lts(body)
                self._send_json({"ok": True, "pipeline": snap})
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError, RuntimeError, TypeError, OSError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    preset_path: Path | str = "presets/fsae_pipeline.yaml",
    backend: str = "native_cpu",
    cad_path: Path | str | None = None,
) -> StudioServer:
    """Create a configured StudioServer instance without blocking."""
    app = StudioAppState(preset_path=preset_path, backend=backend, cad_path=cad_path)
    return StudioServer((host, int(port)), StudioHandler, app)


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    preset_path: Path | str = "presets/fsae_pipeline.yaml",
    backend: str = "native_cpu",
    open_browser: bool = True,
    cad_path: Path | str | None = None,
) -> None:
    """Serve IntellAero-FSAE Studio until interrupted."""
    server = create_server(
        host,
        port,
        preset_path=preset_path,
        backend=backend,
        cad_path=cad_path,
    )
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/"
    print(f"IntellAero-FSAE Studio listening on {url}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
