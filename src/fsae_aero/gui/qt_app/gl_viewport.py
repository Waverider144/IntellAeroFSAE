"""Modern OpenGL 3.3 Core Profile 3D CFD/CAD viewport for Qt 6."""

from __future__ import annotations

import ctypes
from typing import Any, Sequence

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMatrix4x4, QPainter, QPen, QVector3D
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
from PySide6.QtOpenGLWidgets import QOpenGLWidget

_SURF_VERT = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in float aScalar;
layout (location = 3) in vec3 aBary;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uClipEnabled;
uniform vec3 uClipNormal;
uniform float uClipOffset;

out vec3 vNormal;
out float vScalar;
out vec3 vBary;
out vec3 vWorldPos;

void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vNormal = mat3(uModel) * aNormal;
    vScalar = aScalar;
    vBary = aBary;
    gl_ClipDistance[0] = (uClipEnabled > 0.5) ? (dot(aPos, uClipNormal) - uClipOffset) : 1.0;
    gl_Position = uProj * uView * wp;
}
"""

_SURF_FRAG = """
#version 330 core
in vec3 vNormal;
in float vScalar;
in vec3 vBary;
in vec3 vWorldPos;

uniform float uMinVal;
uniform float uMaxVal;
uniform int uColormap;
uniform float uShowScalar;
uniform float uWireframe;
uniform float uWireframeOnly;
uniform float uDarkBg;

out vec4 FragColor;

vec3 colormapCp(float t) {
    float u = clamp(t, 0.0, 1.0);
    if (u < 0.5) {
        float s = u * 2.0;
        return mix(vec3(0.118, 0.353, 0.843), vec3(0.961, 0.961, 0.980), s);
    }
    float s = (u - 0.5) * 2.0;
    return mix(vec3(0.961, 0.961, 0.980), vec3(0.882, 0.275, 0.176), s);
}

vec3 colormapRainbow(float t) {
    float u = clamp(t, 0.0, 1.0) * 4.0;
    vec3 c0 = vec3(0.098, 0.255, 0.784);
    vec3 c1 = vec3(0.059, 0.725, 0.882);
    vec3 c2 = vec3(0.137, 0.765, 0.294);
    vec3 c3 = vec3(0.961, 0.824, 0.118);
    vec3 c4 = vec3(0.863, 0.157, 0.137);
    if (u < 1.0) return mix(c0, c1, u);
    if (u < 2.0) return mix(c1, c2, u - 1.0);
    if (u < 3.0) return mix(c2, c3, u - 2.0);
    return mix(c3, c4, u - 3.0);
}

vec3 colormapZone(float t) {
    float u = clamp(t, 0.0, 1.0);
    if (u > 0.75) return vec3(0.851, 0.220, 0.161);
    if (u > 0.25) return vec3(0.902, 0.659, 0.090);
    return vec3(0.165, 0.561, 0.361);
}

void main() {
    float denom = max(uMaxVal - uMinVal, 1e-6);
    float t = (vScalar - uMinVal) / denom;
    vec3 baseCol;
    if (uColormap == 2) baseCol = colormapZone(t);
    else if (uColormap == 0) baseCol = colormapCp(t);
    else baseCol = colormapRainbow(t);

    if (uShowScalar < 0.5) {
        baseCol = vec3(0.72, 0.77, 0.84);
    }

    vec3 n = normalize(vNormal);
    vec3 l1 = normalize(vec3(0.35, -0.65, 0.67));
    vec3 l2 = normalize(vec3(-0.45, 0.40, 0.55));
    float shade = 0.50 + 0.38 * abs(dot(n, l1)) + 0.12 * abs(dot(n, l2));
    vec3 shaded = baseCol * shade;

    vec3 d = fwidth(vBary);
    vec3 a3 = smoothstep(vec3(0.0), d * 1.15, vBary);
    float edgeFactor = min(min(a3.x, a3.y), a3.z);

    if (uWireframeOnly > 0.5 && edgeFactor > 0.90) {
        discard;
    }
    vec3 wireCol = (uDarkBg > 0.5) ? vec3(0.88, 0.92, 0.97) : vec3(0.09, 0.13, 0.20);
    if (uWireframe > 0.5 || uWireframeOnly > 0.5) {
        shaded = mix(wireCol, shaded, edgeFactor);
    }
    FragColor = vec4(shaded, 1.0);
}
"""

_PTS_VERT = """
#version 330 core
layout (location = 0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointSize;
void main() {
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
    gl_PointSize = uPointSize;
}
"""

_PTS_FRAG = """
#version 330 core
uniform vec3 uColor;
out vec4 FragColor;
void main() {
    vec2 c = gl_PointCoord - vec2(0.5);
    if (dot(c, c) > 0.25) discard;
    FragColor = vec4(uColor, 1.0);
}
"""


class GLCFDViewport(QOpenGLWidget):
    """Hardware-accelerated OpenGL 3.3 Core viewport for meshes, scalar fields, slices, and overlays."""

    partPicked = Signal(str)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._surf_prog: QOpenGLShaderProgram | None = None
        self._pts_prog: QOpenGLShaderProgram | None = None
        self._vao: int = 0
        self._vbo: int = 0
        self._pts_vao: int = 0
        self._pts_vbo: int = 0
        self._vertex_count: int = 0
        self._pts_count: int = 0
        self._pending_vbo_data: np.ndarray | None = None
        self._pending_pts_data: np.ndarray | None = None
        self._gl_ready: bool = False
        self._last_gl_error: int = 0

        # Mesh / scalar metadata
        self._mesh_payload: dict[str, Any] | None = None
        self._active_field: str = "Cp"
        self._min_val: float = -1.0
        self._max_val: float = 1.0
        self._center: np.ndarray = np.zeros(3, dtype=np.float32)
        self._radius: float = 1.0
        self._tri_centers: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._tri_tags: list[str] = []

        # Display flags
        self.show_scalar: bool = True
        self.wireframe: bool = False
        self.wireframe_only: bool = False
        self.dark_bg: bool = False
        self.clip_enabled: bool = False
        self.clip_axis: int = 0  # 0=X, 1=Y, 2=Z
        self.clip_fraction: float = 0.5
        self.scene_caption: str = ""
        self.empty_message: str = ""
        self._pts_color: tuple[float, float, float] = (0.95, 0.25, 0.75)

        # Camera state
        self._yaw: float = -0.62
        self._pitch: float = 0.42
        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._last_pos = QPointF()
        self._drag_mode: str | None = None
        self._press_pos = QPointF()

    # ------------------------------------------------------------------
    # Public Data & State API
    # ------------------------------------------------------------------

    def set_mesh_payload(
        self,
        payload: dict[str, Any] | None,
        *,
        field_name: str | None = None,
        tags: Sequence[str] | None = None,
        caption: str = "",
    ) -> None:
        """Upload a mesh dict {vertices, triangles, fields} to GPU VBO."""
        self._mesh_payload = payload
        self.scene_caption = caption
        if not payload or not payload.get("triangles"):
            self._vertex_count = 0
            self._tri_centers = np.empty((0, 3), dtype=np.float32)
            self._tri_tags = []
            self._pending_vbo_data = None
            self.update()
            return

        verts = np.asarray(payload["vertices"], dtype=np.float32)
        tris = np.asarray(payload["triangles"], dtype=np.int64)
        fields = payload.get("fields") or {}
        if field_name and field_name in fields:
            self._active_field = field_name
        elif self._active_field not in fields:
            self._active_field = next(iter(fields), "Cp")

        tri_v = verts[tris]  # (N, 3, 3)
        n_tri = len(tri_v)
        self._tri_centers = tri_v.mean(axis=1)
        self._tri_tags = list(tags) if tags is not None else ["surface"] * n_tri

        lo = verts.min(axis=0)
        hi = verts.max(axis=0)
        self._center = 0.5 * (lo + hi)
        self._radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 1e-4)

        e1 = tri_v[:, 1] - tri_v[:, 0]
        e2 = tri_v[:, 2] - tri_v[:, 0]
        fnorm = np.cross(e1, e2)
        nlen = np.maximum(np.linalg.norm(fnorm, axis=1, keepdims=True), 1e-12)
        fnorm = (fnorm / nlen).astype(np.float32)
        v_norm = np.repeat(fnorm[:, None, :], 3, axis=1)

        raw_scalar = fields.get(self._active_field)
        if raw_scalar is not None and len(raw_scalar) == n_tri:
            sc_tri = np.asarray(raw_scalar, dtype=np.float32)
        else:
            sc_tri = np.zeros(n_tri, dtype=np.float32)
        self._update_scalar_range(sc_tri)
        v_scalar = np.repeat(sc_tri[:, None, None], 3, axis=1)

        bary_template = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        v_bary = np.broadcast_to(bary_template[None, :, :], (n_tri, 3, 3))

        interleaved = np.concatenate(
            [tri_v, v_norm, v_scalar, v_bary], axis=2
        ).reshape(-1, 10)
        self._pending_vbo_data = np.ascontiguousarray(interleaved, dtype=np.float32)
        self._vertex_count = int(self._pending_vbo_data.shape[0])
        if self._gl_ready:
            self.makeCurrent()
            self._upload_pending_vbo()
            self.doneCurrent()
        self.update()

    def set_scalar_field(self, field_name: str) -> None:
        """Switch active scalar field and refresh VBO cleanly."""
        self._active_field = field_name
        if self._mesh_payload is not None:
            self.set_mesh_payload(
                self._mesh_payload,
                field_name=field_name,
                tags=self._tri_tags,
                caption=self.scene_caption,
            )

    def set_overlay_points(
        self,
        points_xyz: np.ndarray | Sequence[Sequence[float]] | None,
        color: tuple[float, float, float] = (0.95, 0.20, 0.72),
    ) -> None:
        """Set optional 3D overlay point cloud (e.g. Liutex vortex cores)."""
        self._pts_color = color
        if points_xyz is None or len(points_xyz) == 0:
            self._pts_count = 0
            self._pending_pts_data = None
        else:
            arr = np.ascontiguousarray(np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3))
            self._pending_pts_data = arr
            self._pts_count = int(len(arr))
        if self._gl_ready:
            self.makeCurrent()
            self._upload_pending_pts()
            self.doneCurrent()
        self.update()

    def set_camera_preset(self, mode: str) -> None:
        """Set standard CAE camera views ('iso', 'x', 'y', 'z')."""
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._zoom = 1.0
        if mode == "x":
            self._yaw, self._pitch = 0.0, 0.0
        elif mode == "y":
            self._yaw, self._pitch = float(np.pi / 2.0), 0.0
        elif mode == "z":
            self._yaw, self._pitch = 0.0, float(np.pi / 2.0)
        else:
            self._yaw, self._pitch = -0.62, 0.42
        self.update()

    def set_clip_plane(self, enabled: bool, axis: int = 0, fraction: float = 0.5) -> None:
        """Toggle real-time X/Y/Z GL clip plane at normalized bounding fraction."""
        self.clip_enabled = bool(enabled)
        self.clip_axis = int(axis) % 3
        self.clip_fraction = float(np.clip(fraction, 0.0, 1.0))
        self.update()

    def last_gl_error(self) -> int:
        """Return latest GL error code captured after rendering."""
        return int(self._last_gl_error)

    @staticmethod
    def _set_uniform_float(prog: QOpenGLShaderProgram, name: str, value: float) -> None:
        loc = prog.uniformLocation(name)
        if loc >= 0:
            GL.glUniform1f(loc, float(value))

    @staticmethod
    def _set_uniform_int(prog: QOpenGLShaderProgram, name: str, value: int) -> None:
        loc = prog.uniformLocation(name)
        if loc >= 0:
            GL.glUniform1i(loc, int(value))

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _update_scalar_range(self, sc: np.ndarray) -> None:
        if self._active_field.startswith("Zone"):
            self._min_val, self._max_val = 0.0, 2.0
            return
        if len(sc) == 0:
            self._min_val, self._max_val = -1.0, 1.0
            return
        lo = float(np.nanmin(sc))
        hi = float(np.nanmax(sc))
        if not np.isfinite(lo) or not np.isfinite(hi):
            lo, hi = -1.0, 1.0
        if abs(hi - lo) < 1e-6:
            lo -= 0.5
            hi += 0.5
        self._min_val, self._max_val = lo, hi

    def _matrices(self) -> tuple[QMatrix4x4, QMatrix4x4, QMatrix4x4]:
        aspect = max(self.width(), 1) / max(self.height(), 1)
        proj = QMatrix4x4()
        span = 1.35 * self._radius / max(self._zoom, 0.15)
        proj.ortho(-span * aspect, span * aspect, -span, span, -20.0 * self._radius, 20.0 * self._radius)

        view = QMatrix4x4()
        view.translate(self._pan_x, self._pan_y, -3.5 * self._radius)
        # Apply pitch around screen X, yaw around model Z so world +Z stays screen-up (+Y)
        view.rotate(float(np.rad2deg(self._pitch - 0.5 * np.pi)), 1.0, 0.0, 0.0)
        view.rotate(float(np.rad2deg(self._yaw)), 0.0, 0.0, 1.0)
        view.translate(-float(self._center[0]), -float(self._center[1]), -float(self._center[2]))

        model = QMatrix4x4()
        return model, view, proj

    def _upload_pending_vbo(self) -> None:
        if self._pending_vbo_data is None or self._vao == 0:
            return
        GL.glBindVertexArray(self._vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER,
            self._pending_vbo_data.nbytes,
            self._pending_vbo_data,
            GL.GL_STATIC_DRAW,
        )
        stride = 10 * 4
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(24))
        GL.glEnableVertexAttribArray(2)
        GL.glVertexAttribPointer(3, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(28))
        GL.glEnableVertexAttribArray(3)
        GL.glBindVertexArray(0)

    def _upload_pending_pts(self) -> None:
        if self._pending_pts_data is None or self._pts_vao == 0:
            return
        GL.glBindVertexArray(self._pts_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._pts_vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER,
            self._pending_pts_data.nbytes,
            self._pending_pts_data,
            GL.GL_STATIC_DRAW,
        )
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 12, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glBindVertexArray(0)

    # ------------------------------------------------------------------
    # Qt OpenGL Lifecycle
    # ------------------------------------------------------------------

    def initializeGL(self) -> None:  # noqa: N802
        self._surf_prog = QOpenGLShaderProgram(self)
        if not self._surf_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _SURF_VERT):
            raise RuntimeError(f"Vertex shader error: {self._surf_prog.log()}")
        if not self._surf_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _SURF_FRAG):
            raise RuntimeError(f"Fragment shader error: {self._surf_prog.log()}")
        if not self._surf_prog.link():
            raise RuntimeError(f"Shader link error: {self._surf_prog.log()}")

        self._pts_prog = QOpenGLShaderProgram(self)
        if not self._pts_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _PTS_VERT):
            raise RuntimeError(f"Point VS error: {self._pts_prog.log()}")
        if not self._pts_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _PTS_FRAG):
            raise RuntimeError(f"Point FS error: {self._pts_prog.log()}")
        if not self._pts_prog.link():
            raise RuntimeError(f"Point link error: {self._pts_prog.log()}")

        self._vao = int(GL.glGenVertexArrays(1))
        self._vbo = int(GL.glGenBuffers(1))
        self._pts_vao = int(GL.glGenVertexArrays(1))
        self._pts_vbo = int(GL.glGenBuffers(1))
        self._gl_ready = True
        ctx = self.context()
        if ctx is not None:
            ctx.aboutToBeDestroyed.connect(self.cleanup_gl)

        if self._pending_vbo_data is not None:
            self._upload_pending_vbo()
        if self._pending_pts_data is not None:
            self._upload_pending_pts()

    def cleanup_gl(self) -> None:
        """Deterministically release OpenGL VAOs/VBOs/shaders while context is valid."""
        if not self._gl_ready:
            return
        try:
            self.makeCurrent()
        except Exception:
            self._gl_ready = False
            return
        try:
            vbos = [v for v in (self._vbo, self._pts_vbo) if v]
            if vbos:
                GL.glDeleteBuffers(len(vbos), vbos)
            vaos = [v for v in (self._vao, self._pts_vao) if v]
            if vaos:
                GL.glDeleteVertexArrays(len(vaos), vaos)
            self._vbo = 0
            self._pts_vbo = 0
            self._vao = 0
            self._pts_vao = 0
            self._surf_prog = None
            self._pts_prog = None
            self._gl_ready = False
        finally:
            try:
                self.doneCurrent()
            except Exception:
                pass

    def resizeGL(self, w: int, h: int) -> None:  # noqa: N802
        GL.glViewport(0, 0, max(w, 1), max(h, 1))

    def paintGL(self) -> None:  # noqa: N802
        painter = QPainter(self)
        # Draw gradient CAE viewport background first
        w, h = self.width(), self.height()
        if self.dark_bg:
            painter.fillRect(0, 0, w, h, QColor("#121721"))
        else:
            painter.fillRect(0, 0, w, h, QColor("#dce7f5"))

        if self._gl_ready and self._surf_prog is not None and self._vertex_count > 0:
            painter.beginNativePainting()
            try:
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
                if self.clip_enabled:
                    GL.glEnable(GL.GL_CLIP_DISTANCE0)
                else:
                    GL.glDisable(GL.GL_CLIP_DISTANCE0)

                model, view, proj = self._matrices()
                self._surf_prog.bind()
                self._surf_prog.setUniformValue("uModel", model)
                self._surf_prog.setUniformValue("uView", view)
                self._surf_prog.setUniformValue("uProj", proj)

                c_norm = [0.0, 0.0, 0.0]
                c_norm[self.clip_axis] = -1.0
                verts = (
                    np.asarray(self._mesh_payload["vertices"], dtype=np.float32)
                    if self._mesh_payload
                    else np.zeros((1, 3), dtype=np.float32)
                )
                ax_min = float(verts[:, self.clip_axis].min())
                ax_max = float(verts[:, self.clip_axis].max())
                cut_pos = ax_min + self.clip_fraction * (ax_max - ax_min)
                self._set_uniform_float(self._surf_prog, "uClipEnabled", 1.0 if self.clip_enabled else 0.0)
                self._surf_prog.setUniformValue("uClipNormal", QVector3D(*c_norm))
                self._set_uniform_float(self._surf_prog, "uClipOffset", -cut_pos)

                cmap_id = 2 if self._active_field.startswith("Zone") else (0 if self._active_field == "Cp" else 1)
                self._set_uniform_float(self._surf_prog, "uMinVal", float(self._min_val))
                self._set_uniform_float(self._surf_prog, "uMaxVal", float(self._max_val))
                self._set_uniform_int(self._surf_prog, "uColormap", int(cmap_id))
                self._set_uniform_float(self._surf_prog, "uShowScalar", 1.0 if self.show_scalar else 0.0)
                self._set_uniform_float(self._surf_prog, "uWireframe", 1.0 if self.wireframe else 0.0)
                self._set_uniform_float(self._surf_prog, "uWireframeOnly", 1.0 if self.wireframe_only else 0.0)
                self._set_uniform_float(self._surf_prog, "uDarkBg", 1.0 if self.dark_bg else 0.0)

                GL.glBindVertexArray(self._vao)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, self._vertex_count)
                GL.glBindVertexArray(0)
                self._surf_prog.release()

                if self._pts_count > 0 and self._pts_prog is not None:
                    GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
                    self._pts_prog.bind()
                    self._pts_prog.setUniformValue("uModel", model)
                    self._pts_prog.setUniformValue("uView", view)
                    self._pts_prog.setUniformValue("uProj", proj)
                    self._set_uniform_float(self._pts_prog, "uPointSize", 7.0)
                    self._pts_prog.setUniformValue("uColor", QVector3D(*self._pts_color))
                    GL.glBindVertexArray(self._pts_vao)
                    GL.glDrawArrays(GL.GL_POINTS, 0, self._pts_count)
                    GL.glBindVertexArray(0)
                    self._pts_prog.release()
                    GL.glDisable(GL.GL_PROGRAM_POINT_SIZE)

                GL.glDisable(GL.GL_CLIP_DISTANCE0)
                GL.glDisable(GL.GL_DEPTH_TEST)
                self._last_gl_error = int(GL.glGetError())
            finally:
                painter.endNativePainting()

        self._draw_hud(painter, w, h)
        painter.end()

    def _draw_hud(self, painter: QPainter, w: int, h: int) -> None:
        text_col = QColor("#e2e8f0") if self.dark_bg else QColor("#0f172a")
        painter.setPen(text_col)
        painter.setFont(QFont("Sans Serif", 9))

        if self._vertex_count == 0:
            msg = self.empty_message or "Blank workspace ready."
            painter.drawText(24, 48, msg)
        elif self.scene_caption:
            painter.drawText(14, h - 12, self.scene_caption)

        # Orientation triad (bottom-left above caption)
        cx, cy, r = 38.0, float(h - 46), 22.0
        _, view, _ = self._matrices()
        for vec, col, lbl in (
            (QVector3D(1, 0, 0), QColor("#dc2626"), "X"),
            (QVector3D(0, 1, 0), QColor("#16a34a"), "Y"),
            (QVector3D(0, 0, 1), QColor("#2563eb"), "Z"),
        ):
            rv = view.mapVector(vec)
            px = cx + r * rv.x()
            py = cy - r * rv.y()
            painter.setPen(QPen(col, 2))
            painter.drawLine(QPointF(cx, cy), QPointF(px, py))
            painter.setPen(text_col)
            painter.drawText(QPointF(px + 3, py + 3), lbl)

        # Scalar colorbar (bottom-right) when mesh loaded
        if self._vertex_count > 0:
            bw, bh = 210, 12
            bx, by = w - bw - 18, h - 22
            painter.setPen(text_col)
            painter.drawText(bx, by - 32, bw, 14, Qt.AlignCenter, self._active_field)
            painter.drawText(bx, by - 16, 65, 14, Qt.AlignLeft, f"{self._min_val:.3g}")
            painter.drawText(bx + 72, by - 16, 65, 14, Qt.AlignCenter, f"{0.5*(self._min_val+self._max_val):.3g}")
            painter.drawText(bx + 145, by - 16, 65, 14, Qt.AlignRight, f"{self._max_val:.3g}")
            for ix in range(bw):
                u = ix / max(bw - 1, 1)
                c = self._hud_lut_color(u)
                painter.setPen(c)
                painter.drawLine(bx + ix, by, bx + ix, by + bh)
            painter.setPen(QColor("#475569"))
            painter.drawRect(bx, by, bw, bh)

    def _hud_lut_color(self, u: float) -> QColor:
        if self._active_field.startswith("Zone"):
            return QColor("#d93829" if u > 0.75 else "#e6a817" if u > 0.25 else "#2a8f5c")
        if self._active_field == "Cp":
            if u < 0.5:
                s = u * 2.0
                return QColor(int(30 + 215 * s), int(90 + 155 * s), int(215 + 35 * s))
            s = (u - 0.5) * 2.0
            return QColor(int(245 - 20 * s), int(245 - 175 * s), int(250 - 205 * s))
        stops = [(25, 65, 200), (15, 185, 225), (35, 195, 75), (245, 210, 30), (220, 40, 35)]
        p = u * 4.0
        i = min(3, int(p))
        f = p - i
        return QColor(
            int(stops[i][0] + f * (stops[i + 1][0] - stops[i][0])),
            int(stops[i][1] + f * (stops[i + 1][1] - stops[i][1])),
            int(stops[i][2] + f * (stops[i + 1][2] - stops[i][2])),
        )

    # ------------------------------------------------------------------
    # Mouse Orbit / Pan / Zoom & Part Picking
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        self._last_pos = event.position()
        self._press_pos = event.position()
        if event.button() == Qt.LeftButton:
            self._drag_mode = "orbit"
        elif event.button() == Qt.MiddleButton or event.button() == Qt.RightButton:
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        if self._drag_mode == "orbit":
            self._yaw += dx * 0.01
            self._pitch = float(np.clip(self._pitch + dy * 0.01, -1.55, 1.55))
            self.update()
        elif self._drag_mode == "pan":
            scale = 2.5 * self._radius / max(self.height(), 1) / max(self._zoom, 0.15)
            self._pan_x += dx * scale
            self._pan_y -= dy * scale
            self.update()

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and (event.position() - self._press_pos).manhattanLength() < 4.0:
            picked = self.pick_part(event.position().x(), event.position().y())
            if picked:
                self.partPicked.emit(picked)
        self._drag_mode = None

    def wheelEvent(self, event: Any) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        self._zoom = float(np.clip(self._zoom * (1.1 if delta > 0 else 0.9), 0.2, 8.0))
        self.update()

    def pick_part(self, sx: float, sy: float) -> str | None:
        """Pick nearest triangle part tag in screen space via MVP projection."""
        if not len(self._tri_centers) or self.width() <= 0 or self.height() <= 0:
            return None
        model, view, proj = self._matrices()
        mvp = proj * view * model
        w, h = float(self.width()), float(self.height())
        # Project triangle centers cleanly in vectorized form via 4x4 row-major matrix
        mat = np.array(mvp.data(), dtype=np.float32).reshape(4, 4).T
        pts_h = np.column_stack([self._tri_centers, np.ones(len(self._tri_centers), dtype=np.float32)])
        clip = pts_h @ mat.T
        ndc = clip[:, :2] / np.maximum(np.abs(clip[:, 3:4]), 1e-6)
        px = (ndc[:, 0] * 0.5 + 0.5) * w
        py = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h
        d2 = (px - sx) ** 2 + (py - sy) ** 2
        best = int(np.argmin(d2))
        if d2[best] <= 900.0:  # within 30px radius
            return self._tri_tags[best]
        return None
