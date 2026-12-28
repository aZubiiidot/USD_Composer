"""Standalone OpenGL 3D Viewport widget for USD Composer."""

from __future__ import annotations
import logging
import os
import time
from typing import Any, Optional, Set, List, Tuple
import numpy as np
import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL import GL
import shiboken6
from pxr import Usd, UsdGeom, Gf, Sdf

from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QTimer
from PySide6.QtGui import (
    QMouseEvent,
    QWheelEvent,
    QKeyEvent,
    QSurfaceFormat,
    QOpenGLContext,
    QPainter,
    QColor,
    QPen,
    QKeySequence,
    QUndoStack,
)

from usd_composer.core.color_manager import ColorManager
from usd_composer.renderer import UsdStageGLRenderer
from usd_composer.renderer.dirty_tracker import DirtyBits, StageDeltaTracker
from usd_composer.renderer.pathtracer import GPUPathTracer
from usd_composer.ui.viewport.camera_controller import CameraController
from usd_composer.ui.viewport.gizmo import CoordSpace, TransformGizmo, GizmoMode
from usd_composer.ui.viewport.hud_overlays import HudOverlayMixin
from usd_composer.ui.viewport.toolbar_menus import ToolbarMenusMixin
from usd_composer.ui.viewport.gizmo_interaction import GizmoInteractionMixin

_LOGGER = logging.getLogger(__name__)


def _is_gl_debug_enabled() -> bool:
    return os.environ.get("USD_COMPOSER_GL_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


class _Viewport2DOverlayWidget(QWidget):
    """Transparent child 2D overlay widget keeping QPainter off CoreProfile QOpenGLWidget."""

    def __init__(self, parent: QOpenGLWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.NoFocus)

    def paintEvent(self, event):
        vp = self.parentWidget()
        if vp is None or getattr(vp, "_gl_cleaned", False):
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.TextAntialiasing)
            try:
                vp._draw_camera_filmgate(painter)
            except Exception as _exc:
                _LOGGER.debug("Overlay _draw_camera_filmgate failed: %s", _exc)
            try:
                vp._draw_orientation_tripod(painter)
            except Exception as _exc:
                _LOGGER.debug("Overlay _draw_orientation_tripod failed: %s", _exc)
            if getattr(vp, "_is_box_selecting", False):
                box_rect = QRect(vp._box_select_start, vp._box_select_current).normalized()
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(255, 157, 71, 230), 1.0, Qt.DashLine))
                painter.drawRect(box_rect)
        finally:
            painter.end()


class GLViewportWidget(HudOverlayMixin, ToolbarMenusMixin, GizmoInteractionMixin, QOpenGLWidget):
    prim_selected = Signal(str)  # prim_path
    prims_selected = Signal(list)  # all selected prim_paths: List[str]
    prim_transform_interactive = Signal(str, object, object, object)  # prim_path, pos, rot, scale
    prim_transform_committed = Signal(
        (str, object, object, object),
        (str, object, object, object, object, object, object),
    )

    def __init__(self, parent=None):
        gl_format = QSurfaceFormat()
        gl_format.setVersion(4, 5)
        gl_format.setProfile(QSurfaceFormat.CoreProfile)
        gl_format.setDepthBufferSize(24)
        gl_format.setSamples(0)
        if _is_gl_debug_enabled():
            gl_format.setOption(QSurfaceFormat.FormatOption.DebugContext, True)

        super().__init__(parent)
        self.setFormat(gl_format)
        self.setFocusPolicy(Qt.StrongFocus)
        self._gl_debug_callback_ref = None
        self._gl_debug_installed: bool = False

        self.undo_stack: Optional[QUndoStack] = None
        self.color_mgr = ColorManager.get_instance()
        self.stage: Optional[Usd.Stage] = None
        self.camera = CameraController()
        self._camera_user_modified: bool = False
        self.renderer = UsdStageGLRenderer()
        try:
            from usd_composer.core.preferences import PreferencesManager
            _prefs = PreferencesManager.get_instance()
            self.renderer.auto_lod_enabled = bool(_prefs.get("viewport.auto_lod_enabled", True))
            self.renderer.auto_lod_poly_budget = int(_prefs.get("viewport.auto_lod_poly_budget", 8000000) or 8000000)
            self.renderer.auto_lod_instanced_budget = int(_prefs.get("viewport.auto_lod_instanced_budget", 24000000) or 24000000)
            self.renderer.enable_screen_size_culling = bool(_prefs.get("viewport.enable_screen_size_culling", True))
            _fast_mode = str(_prefs.get("viewport.interactive_fast_mode", "Auto") or "Auto")
            if _fast_mode not in ("Off", "Auto", "Always On"):
                _fast_mode = "Auto"
            if not bool(_prefs.get("viewport.enable_interactive_fast", True)) and _fast_mode == "Auto":
                _fast_mode = "Off"
            self.renderer.interactive_fast_mode = _fast_mode
            self.renderer.enable_interactive_fast = (_fast_mode != "Off")
            self.vram_residency_mode = str(_prefs.get("viewport.vram_residency_mode", "exclusive") or "exclusive").strip().lower()
            if self.vram_residency_mode not in ("exclusive", "keep_both"):
                self.vram_residency_mode = "exclusive"
            self.renderer.vram_residency_mode = self.vram_residency_mode
            self.keep_lod_for_rtx: bool = bool(_prefs.get("viewport.keep_lod_for_rtx", False))
            self._rtx_keep_lod_by_guard: bool = False
            _prefs.add_listener(self._on_preferences_changed)
        except Exception:
            self.vram_residency_mode = "exclusive"
            self.keep_lod_for_rtx: bool = False
            self._rtx_keep_lod_by_guard: bool = False
        self._delta_tracker = StageDeltaTracker()
        self.pathtracer = GPUPathTracer()
        self.render_engine: str = "OpenGL"  # "OpenGL" | "RTX"
        self.engine = self.renderer
        self._pt_progressive_timer = QTimer(self)
        self._pt_progressive_timer.setSingleShot(True)
        self._pt_progressive_timer.setInterval(12)
        self._pt_progressive_timer.timeout.connect(self.update)
        self._pt_interactive_idle_timer = QTimer(self)
        self._pt_interactive_idle_timer.setSingleShot(True)
        self._pt_interactive_idle_timer.setInterval(120)
        self._pt_interactive_idle_timer.timeout.connect(self._on_pt_interactive_idle)
        self._mega_rebake_timer = QTimer(self)
        self._mega_rebake_timer.setSingleShot(True)
        self._mega_rebake_timer.timeout.connect(self._on_mega_rebake_timeout)
        self._gl_interactive_timer = QTimer(self)
        self._gl_interactive_timer.setSingleShot(True)
        self._gl_interactive_timer.setInterval(150)
        self._gl_interactive_timer.timeout.connect(self._on_gl_interactive_idle)
        self._gl_convergence_timer = QTimer(self)
        self._gl_convergence_timer.setSingleShot(True)
        self._gl_convergence_timer.setInterval(16)
        self._gl_convergence_timer.timeout.connect(self._on_gl_convergence_tick)
        self._gl_convergence_remaining: int = 0
        self._scene_dirty: bool = True
        self.current_time: float = 0.0
        self._playback_active: bool = False
        self.show_grid: bool = True
        self.show_camera_mask: bool = True
        self.show_safe_frames: bool = False
        self._gizmo_has_dragged: bool = False
        self._locked_cam_drag_start: Optional[tuple] = None

        self.selected_prim_path: Optional[str] = None
        self.selected_prim_paths: Set[str] = set()
        self.selection_kind_mode: str = "Component"

        # Transform Gizmo
        self.gizmo = TransformGizmo()
        self._gizmo_drag_start_pos = Gf.Vec3d(0, 0, 0)
        self._gizmo_drag_start_rot = Gf.Vec3d(0, 0, 0)
        self._gizmo_drag_start_scale = Gf.Vec3d(1, 1, 1)
        self._gizmo_current_pos = Gf.Vec3d(0, 0, 0)
        self._gizmo_current_rot = Gf.Vec3d(0, 0, 0)
        self._gizmo_current_scale = Gf.Vec3d(1, 1, 1)
        self._gizmo_initial_mouse = QPoint()

        self._last_mouse_pos = QPoint()
        self._mouse_pressed_pos = QPoint()
        self._is_navigating = False
        self._is_box_selecting = False
        self._box_select_start = QPoint()
        self._box_select_current = QPoint()
        self._box_initial_selection: Set[str] = set()
        self._zoom_locked_ndc: Optional[Tuple[float, float]] = None

        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(50, 50)
        self._last_ocio_tex_sig = (
            tuple(tuple(sorted(r.items())) for r in (self.color_mgr.file_rules or [])),
            str(self.color_mgr.render_working_space),
        )
        self.color_mgr.add_listener(self._on_ocio_rules_applied)
        self._setup_overlay_ui()
        from usd_composer.renderer.ibl_async import AsyncDomeIblCoordinator
        self.async_dome_ibl: bool = True
        self.async_dome_min_bytes: int = 262_144
        self._ibl_coordinator = AsyncDomeIblCoordinator(self)
        self._hud_2d_overlay = _Viewport2DOverlayWidget(self)
        self._hud_2d_overlay.setGeometry(0, 0, self.width(), self.height())
        self._hud_2d_overlay.lower()
        self._hud_2d_overlay.show()

    def update(self, *args):
        super().update(*args)
        overlay = getattr(self, "_hud_2d_overlay", None)
        if overlay is not None and shiboken6.isValid(overlay) and not getattr(self, "_gl_cleaned", False):
            overlay.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        overlay = getattr(self, "_hud_2d_overlay", None)
        if overlay is not None and shiboken6.isValid(overlay):
            overlay.setGeometry(0, 0, self.width(), self.height())
            overlay.lower()
        self._reposition_bottom_right_bar()
        panel = getattr(self, "_display_settings_panel", None)
        if panel is not None and panel.isVisible() and hasattr(panel, "_fit_to_viewport"):
            panel._fit_to_viewport()

    def _on_preferences_changed(self, key_or_data: Any, value: Any = None):
        if getattr(self, "_gl_cleaned", False):
            return
        if isinstance(key_or_data, dict):
            vp_cfg = key_or_data.get("viewport", {})
            if isinstance(vp_cfg, dict):
                for sub_k in (
                    "auto_lod_enabled",
                    "enable_screen_size_culling",
                    "interactive_fast_mode",
                    "enable_interactive_fast",
                ):
                    if sub_k in vp_cfg:
                        self._on_preferences_changed(f"viewport.{sub_k}", vp_cfg[sub_k])
            return
        key = key_or_data
        if key == "viewport.auto_lod_enabled":
            new_val = bool(value)
            if bool(getattr(self.renderer, "auto_lod_enabled", True)) != new_val:
                self.renderer.auto_lod_enabled = new_val
                if hasattr(self.renderer, "mesh_cache") and isinstance(self.renderer.mesh_cache, dict):
                    self.renderer.mesh_cache.clear()
                if self.stage is not None:
                    ctx = self.context()
                    ctx_valid = bool(ctx is not None and shiboken6.isValid(ctx) and ctx.isValid())
                    made_current = False
                    if ctx_valid:
                        try:
                            self.makeCurrent()
                            made_current = True
                        except Exception:
                            made_current = False
                    try:
                        self.renderer.rebuild_from_stage(self.stage, getattr(self, "current_time", 0.0))
                    finally:
                        if made_current:
                            try:
                                self.doneCurrent()
                            except Exception as _exc:
                                _LOGGER.debug("doneCurrent failed in _on_preferences_changed: %s", _exc)
                panel = getattr(self, "_display_settings_panel", None)
                if panel is not None:
                    panel.sync_from_renderer()
                self._update_hud()
                self.update()
        elif key == "viewport.enable_screen_size_culling":
            new_val = bool(value)
            if bool(getattr(self.renderer, "enable_screen_size_culling", True)) != new_val:
                self.renderer.enable_screen_size_culling = new_val
                self.renderer._last_visible_cache = None
                panel = getattr(self, "_display_settings_panel", None)
                if panel is not None:
                    panel.sync_from_renderer()
                self.update()
        elif key == "viewport.interactive_fast_mode":
            new_mode = str(value or "Auto")
            if new_mode not in ("Off", "Auto", "Always On"):
                new_mode = "Auto"
            if str(getattr(self.renderer, "interactive_fast_mode", "Auto")) != new_mode:
                self.renderer.interactive_fast_mode = new_mode
                self.renderer.enable_interactive_fast = (new_mode != "Off")
                self.renderer._auto_fast_latched = None
                self.renderer._last_visible_cache = None
                panel = getattr(self, "_display_settings_panel", None)
                if panel is not None:
                    panel.sync_from_renderer()
                self.update()
        elif key == "viewport.enable_interactive_fast":
            new_val = bool(value)
            if bool(getattr(self.renderer, "enable_interactive_fast", True)) != new_val:
                self.renderer.enable_interactive_fast = new_val
                if not new_val:
                    self.renderer.interactive_fast_mode = "Off"
                elif str(getattr(self.renderer, "interactive_fast_mode", "Auto")) == "Off":
                    self.renderer.interactive_fast_mode = "Auto"
                self.renderer._auto_fast_latched = None
                self.renderer._last_visible_cache = None
                panel = getattr(self, "_display_settings_panel", None)
                if panel is not None:
                    panel.sync_from_renderer()
                self.update()

    @property
    def show_camera_filmgate(self) -> bool:
        return bool(self.show_camera_mask)

    @show_camera_filmgate.setter
    def show_camera_filmgate(self, value: bool) -> None:
        self.show_camera_mask = bool(value)

    def cleanup_gl(self):
        if getattr(self, "_gl_cleaned", False):
            return
        self._gl_cleaned = True
        self._gl_convergence_remaining = 0
        for t_attr in ("_pt_progressive_timer", "_pt_interactive_idle_timer", "_mega_rebake_timer", "_gl_interactive_timer", "_gl_convergence_timer"):
            t = getattr(self, t_attr, None)
            if t is not None:
                try:
                    t.stop()
                except Exception as _exc:
                    _LOGGER.debug("Timer stop failed in cleanup_gl (%s): %s", t_attr, _exc)
        if hasattr(self, "renderer") and self.renderer is not None:
            self.renderer.interactive_nav = False
        try:
            self.color_mgr.remove_listener(self._on_ocio_rules_applied)
        except Exception as _exc:
            _LOGGER.debug("remove_listener(_on_ocio_rules_applied) failed: %s", _exc)
        try:
            from usd_composer.core.preferences import PreferencesManager
            PreferencesManager.get_instance().remove_listener(self._on_preferences_changed)
        except Exception as _exc:
            _LOGGER.debug("PreferencesManager.remove_listener failed: %s", _exc)
        try:
            self._delta_tracker.detach()
        except Exception as _exc:
            _LOGGER.debug("_delta_tracker.detach failed: %s", _exc)
        try:
            coord = getattr(self, "_ibl_coordinator", None)
            if coord is not None:
                coord.cancel_all()
        except Exception as _exc:
            _LOGGER.debug("IBL coordinator cancel failed: %s", _exc)

        from PySide6.QtGui import QOpenGLContext
        ctx = self.context()
        ctx_valid = bool(ctx is not None and shiboken6.isValid(ctx) and ctx.isValid())
        if ctx is not None and shiboken6.isValid(ctx) and getattr(ctx, "_uc_cleanup_hooked", False):
            try:
                ctx.aboutToBeDestroyed.disconnect(self.cleanup_gl)
            except Exception as _exc:
                _LOGGER.debug("aboutToBeDestroyed.disconnect failed: %s", _exc)
            try:
                ctx._uc_cleanup_hooked = False
            except Exception as _exc:
                _LOGGER.debug("Reset _uc_cleanup_hooked failed: %s", _exc)
        already_current = ctx_valid and (QOpenGLContext.currentContext() is ctx)
        made_current = False
        if ctx_valid and not already_current:
            try:
                self.makeCurrent()
                made_current = True
            except Exception:
                made_current = False
        try:
            self.pathtracer.cleanup()
        except Exception as _exc:
            _LOGGER.warning("pathtracer.cleanup failed in cleanup_gl: %s", _exc)
        try:
            if hasattr(self, "gizmo") and self.gizmo is not None and hasattr(self.gizmo, "dispose_gl"):
                self.gizmo.dispose_gl()
        except Exception as _exc:
            _LOGGER.debug("gizmo.dispose_gl failed in cleanup_gl: %s", _exc)
        try:
            if hasattr(self, "_cleanup_hud_gl"):
                self._cleanup_hud_gl()
        except Exception as _exc:
            _LOGGER.debug("_cleanup_hud_gl failed in cleanup_gl: %s", _exc)
        try:
            from usd_composer.ui.viewport.hud_theme import _GridTextTextureCache
            _GridTextTextureCache.get_instance().clear_context(getattr(self, "_gl_ctx_token", None))
        except Exception as _exc:
            _LOGGER.debug("_GridTextTextureCache.clear_context failed: %s", _exc)
        try:
            if hasattr(self.renderer, "cleanup_gl"):
                self.renderer.cleanup_gl()
            else:
                self.renderer.clear()
        except Exception as _exc:
            _LOGGER.warning("renderer cleanup failed in cleanup_gl: %s", _exc)
        try:
            self._uninstall_gl_debug_callback()
        except Exception as exc:
            _LOGGER.debug("Ignoring GL debug uninstall failure during cleanup_gl: %s", exc)
        try:
            from usd_composer.renderer.textures import TextureManager
            TextureManager.clear_context(getattr(self, "_gl_ctx_token", None))
        except Exception as exc:
            _LOGGER.debug("TextureManager.clear_context failed during cleanup_gl: %s", exc)
        self._gl_ctx_token = None
        if made_current:
            try:
                self.doneCurrent()
            except Exception as exc:
                _LOGGER.debug("doneCurrent failed during cleanup_gl: %s", exc)

    def _install_gl_debug_callback(self) -> bool:
        self._uninstall_gl_debug_callback()
        if not _is_gl_debug_enabled():
            return False
        if not hasattr(GL, "glDebugMessageCallback") or not hasattr(GL, "GLDEBUGPROC"):
            return False
        try:
            def _on_gl_debug(source, gl_type, gl_id, severity, length, message, user_param):
                if isinstance(message, (bytes, bytearray)):
                    msg_txt = message.decode("utf-8", errors="replace")
                elif isinstance(message, int):
                    import ctypes
                    msg_txt = ctypes.string_at(message, max(0, int(length))).decode("utf-8", errors="replace")
                else:
                    msg_txt = str(message)
                msg_txt = msg_txt.rstrip("\x00\r\n")
                sev_high = getattr(GL, "GL_DEBUG_SEVERITY_HIGH", 0x9146)
                sev_med = getattr(GL, "GL_DEBUG_SEVERITY_MEDIUM", 0x9147)
                sev_low = getattr(GL, "GL_DEBUG_SEVERITY_LOW", 0x9148)
                sev_notif = getattr(GL, "GL_DEBUG_SEVERITY_NOTIFICATION", 0x826B)
                if severity == sev_notif:
                    _LOGGER.debug("GL_KHR_debug [id=%s]: %s", gl_id, msg_txt)
                elif severity == sev_high:
                    _LOGGER.error("GL_KHR_debug HIGH [type=0x%X id=%s]: %s", gl_type, gl_id, msg_txt)
                elif severity in (sev_med, sev_low):
                    _LOGGER.warning("GL_KHR_debug [type=0x%X id=%s sev=0x%X]: %s", gl_type, gl_id, severity, msg_txt)
                else:
                    _LOGGER.warning("GL_KHR_debug [id=%s]: %s", gl_id, msg_txt)

            cb_proc = GL.GLDEBUGPROC(_on_gl_debug)
            self._gl_debug_callback_ref = cb_proc
            GL.glEnable(GL.GL_DEBUG_OUTPUT)
            GL.glEnable(GL.GL_DEBUG_OUTPUT_SYNCHRONOUS)
            GL.glDebugMessageCallback(cb_proc, None)
            if hasattr(GL, "glDebugMessageControl") and hasattr(GL, "GL_DEBUG_SEVERITY_NOTIFICATION"):
                GL.glDebugMessageControl(
                    GL.GL_DONT_CARE,
                    GL.GL_DONT_CARE,
                    GL.GL_DEBUG_SEVERITY_NOTIFICATION,
                    0,
                    None,
                    GL.GL_FALSE,
                )
            self._gl_debug_installed = True
            _LOGGER.info("OpenGL GL_KHR_debug callback active (ctx_token=%s)", getattr(self, "_gl_ctx_token", None))
            return True
        except Exception as exc:
            self._gl_debug_callback_ref = None
            self._gl_debug_installed = False
            _LOGGER.warning("Could not install GL_KHR_debug callback: %s", exc)
            return False

    def _uninstall_gl_debug_callback(self) -> None:
        if not getattr(self, "_gl_debug_installed", False) and getattr(self, "_gl_debug_callback_ref", None) is None:
            return
        try:
            if hasattr(GL, "glDebugMessageCallback") and hasattr(GL, "GLDEBUGPROC"):
                GL.glDebugMessageCallback(GL.GLDEBUGPROC(0), None)
            if hasattr(GL, "GL_DEBUG_OUTPUT"):
                GL.glDisable(GL.GL_DEBUG_OUTPUT)
            if hasattr(GL, "GL_DEBUG_OUTPUT_SYNCHRONOUS"):
                GL.glDisable(GL.GL_DEBUG_OUTPUT_SYNCHRONOUS)
        except Exception as exc:
            _LOGGER.debug("Ignoring GL_KHR_debug disable failure: %s", exc)
        finally:
            self._gl_debug_callback_ref = None
            self._gl_debug_installed = False

    def closeEvent(self, event):
        self.cleanup_gl()
        super().closeEvent(event)

    def initializeGL(self):
        self._gl_cleaned = False
        self._scene_dirty = True
        self._grid_cache_key = None
        try:
            from usd_composer.renderer.textures import TextureManager
            self._gl_ctx_token = TextureManager.register_current_context()
        except Exception as exc:
            _LOGGER.debug("register_current_context failed: %s", exc)
            self._gl_ctx_token = None
        self._install_gl_debug_callback()
        if self.stage is not None and hasattr(self, "_delta_tracker"):
            try:
                self._delta_tracker.attach(self.stage)
            except Exception as _exc:
                _LOGGER.debug("_delta_tracker.attach failed in initializeGL: %s", _exc)
        self._sync_or_schedule_dome_ibl()
        try:
            self.color_mgr.remove_listener(self._on_ocio_rules_applied)
            self.color_mgr.add_listener(self._on_ocio_rules_applied)
        except Exception as _exc:
            _LOGGER.debug("color_mgr listener setup failed in initializeGL: %s", _exc)
        try:
            from usd_composer.core.preferences import PreferencesManager
            _prefs = PreferencesManager.get_instance()
            _prefs.remove_listener(self._on_preferences_changed)
            _prefs.add_listener(self._on_preferences_changed)
        except Exception as _exc:
            _LOGGER.debug("PreferencesManager listener setup failed in initializeGL: %s", _exc)
        ctx = self.context()
        if ctx is not None and not getattr(ctx, "_uc_cleanup_hooked", False):
            try:
                ctx._uc_cleanup_hooked = True
                ctx.aboutToBeDestroyed.connect(self.cleanup_gl)
            except Exception as _exc:
                _LOGGER.debug("aboutToBeDestroyed hook failed in initializeGL: %s", _exc)
        try:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        except Exception as _exc:
            _LOGGER.debug("GL state init failed in initializeGL: %s", _exc)

    def resizeGL(self, w: int, h: int):
        dpr = self.devicePixelRatioF()
        try:
            GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))
        except Exception as _exc:
            _LOGGER.debug("resizeGL glViewport failed: %s", _exc)

    def paintGL(self):
        ctx = self.context()
        if ctx is not None and ctx.isValid() and QOpenGLContext.currentContext() is not ctx:
            self.makeCurrent()
        t_frame_start = time.perf_counter()
        if self._scene_dirty:
            self.renderer.rebuild_from_stage(self.stage, self.current_time)
            self._delta_tracker.clear()
            self._update_hud()
            self._scene_dirty = False
        elif self.stage is not None and self._delta_tracker.has_pending():
            bits, _ = self._delta_tracker.consume()
            res = self.renderer.try_incremental_stage_update(self.stage, self.current_time, bits)
            if res == "rebuild_needed":
                self.renderer.rebuild_from_stage(self.stage, self.current_time)
                self.pathtracer.mark_stage_changed(self.renderer)
            elif res == "incremental":
                if bits & (DirtyBits.LIGHT | DirtyBits.XFORM | DirtyBits.POINTS):
                    self.pathtracer.mark_stage_changed(self.renderer)
            self._update_hud()

        dpr = self.devicePixelRatioF()
        width = max(1, int(self.width() * dpr))
        height = max(1, int(self.height() * dpr))
        aspect = float(width) / float(height)
        if self.renderer is not None:
            self.renderer._last_vp_size = (width, height)

        default_fbo = self.defaultFramebufferObject()
        is_rtx_now = (self.render_engine == "RTX")
        draw_mode_now = self.draw_mode_combo.currentText()
        if not is_rtx_now and draw_mode_now != getattr(self.renderer, "_last_draw_mode", None):
            if hasattr(self.renderer, "reset_temporal_history"):
                self.renderer.reset_temporal_history()
            elif hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()
        frame_fbo = default_fbo
        if not is_rtx_now:
            try:
                frame_fbo = self.renderer.begin_msaa_frame(width, height, default_fbo, draw_mode=draw_mode_now)
            except Exception:
                frame_fbo = default_fbo
        try:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, frame_fbo)
            GL.glViewport(0, 0, width, height)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glClearColor(0.14, 0.14, 0.14, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
        except Exception as _exc:
            _LOGGER.debug("paintGL framebuffer clear failed: %s", _exc)

        # Reactive live camera sync: sync parameters from USD camera node on every render
        if self.camera.active_camera_path and self.stage and not (self.camera.lock_to_view and self._is_navigating):
            try:
                cam_prim = self.stage.GetPrimAtPath(Sdf.Path(self.camera.active_camera_path))
                if cam_prim.IsValid() and cam_prim.IsA(UsdGeom.Camera):
                    self.camera.sync_from_usd_camera(cam_prim, self.current_time)
            except Exception as _exc:
                _LOGGER.debug("paintGL camera sync skipped: %s", _exc)

        view_mat = self.camera.get_view_matrix()
        proj_mat = self.camera.get_projection_matrix(aspect)
        eye_pos = self.camera.get_eye_position()

        use_pt_now = (
            self.render_engine == "RTX"
            and not (self._playback_active and int(getattr(self.pathtracer, "_num_tris", 0)) > 100000)
        )
        self._sync_or_schedule_dome_ibl()
        sel_paths = self.selected_prim_paths if self.selected_prim_paths else self.selected_prim_path
        draw_mode_now = self.draw_mode_combo.currentText()

        cam_sig = (
            str(getattr(self.camera, "active_camera_path", "") or ""),
            bool(getattr(self.camera, "is_orthographic", False)),
            int(width),
            int(height),
        )
        if getattr(self, "_last_taa_cam_sig", None) != cam_sig:
            self._last_taa_cam_sig = cam_sig
            if hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()

        taa_active = (
            (not use_pt_now)
            and bool(getattr(self.renderer, "enable_aa", True))
            and str(getattr(self.renderer, "aa_mode", "TAA")) == "TAA"
            and getattr(self.renderer, "quality_preset", "High") != "Draft"
            and draw_mode_now in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface")
        )
        proj_mat_render = proj_mat
        if taa_active and width > 0 and height > 0:
            def _halton(idx: int, base: int) -> float:
                f, r, i = 1.0, 0.0, idx
                while i > 0:
                    f /= float(base)
                    r += f * float(i % base)
                    i //= base
                return r

            j_idx = (int(getattr(self, "_taa_jitter_idx", 0)) % 16) + 1
            self._taa_jitter_idx = j_idx
            jx_ndc = (2.0 * (_halton(j_idx, 2) - 0.5)) / float(width)
            jy_ndc = (2.0 * (_halton(j_idx, 3) - 0.5)) / float(height)
            proj_mat_render = Gf.Matrix4d(proj_mat)
            if abs(float(proj_mat_render[2, 3])) > 1e-5:
                proj_mat_render[2, 0] = float(proj_mat_render[2, 0]) + jx_ndc * float(proj_mat_render[2, 3])
                proj_mat_render[2, 1] = float(proj_mat_render[2, 1]) + jy_ndc * float(proj_mat_render[2, 3])
            else:
                proj_mat_render[3, 0] = float(proj_mat_render[3, 0]) + jx_ndc
                proj_mat_render[3, 1] = float(proj_mat_render[3, 1]) + jy_ndc

        more_samples = False
        bvh_building_now = False
        try:
            self.renderer.active_camera_path = self.camera.active_camera_path
            if use_pt_now:
                pt_proj_mat = proj_mat
                target_base_size = None
                display_rect = None
                pt = self.pathtracer
                has_cam = bool(self.camera.active_camera_path)
                if has_cam:
                    cam_res = getattr(self.camera, "resolution", None)
                    if cam_res and len(cam_res) >= 2 and int(cam_res[0]) > 0 and int(cam_res[1]) > 0:
                        target_base_size = (int(cam_res[0]), int(cam_res[1]))
                    cam_ar = float(getattr(self.camera, "aspect_ratio", aspect) or aspect)
                    g_fit = str(getattr(self.camera, "gate_fit", "best") or "best")
                    gx, gy, gw, gh, _ = self._compute_filmgate_geometry(float(width), float(height), cam_ar, g_fit)
                    # Convert top-left origin to OpenGL bottom-left pixel rect
                    gy_gl = int(round(height - (gy + gh)))
                    display_rect = (int(round(gx)), gy_gl, max(1, int(round(gw))), max(1, int(round(gh))))
                    pt_proj_mat = self.camera.get_projection_matrix(max(0.01, gw / max(1.0, gh)))
                elif getattr(pt, "render_resolution_mode", "viewport") == "fixed":
                    fw = max(16, int(getattr(pt, "fixed_width", 1920)))
                    fh = max(16, int(getattr(pt, "fixed_height", 1080)))
                    target_base_size = (fw, fh)
                    fix_ar = float(fw) / float(fh)
                    g_fit = str(getattr(self.camera, "gate_fit", "best") or "best")
                    gx, gy, gw, gh, _ = self._compute_filmgate_geometry(float(width), float(height), fix_ar, g_fit)
                    gy_gl = int(round(height - (gy + gh)))
                    display_rect = (int(round(gx)), gy_gl, max(1, int(round(gw))), max(1, int(round(gh))))
                    pt_proj_mat = self.camera.get_projection_matrix(max(0.01, gw / max(1.0, gh)))

                more_samples = self.pathtracer.render(
                    gl_renderer=self.renderer,
                    view_mat=view_mat,
                    proj_mat=pt_proj_mat,
                    eye_pos=eye_pos,
                    viewport_width=width,
                    viewport_height=height,
                    target_fbo=frame_fbo,
                    rtx_mode=(self.render_engine == "RTX"),
                    target_base_size=target_base_size,
                    display_rect=display_rect,
                )
                bvh_building_now = bool(self.pathtracer.is_bvh_building())
                if not bvh_building_now:
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(frame_fbo))
                    if display_rect is not None:
                        GL.glViewport(
                            int(display_rect[0]),
                            int(display_rect[1]),
                            max(1, int(display_rect[2])),
                            max(1, int(display_rect[3])),
                        )
                    else:
                        GL.glViewport(0, 0, width, height)
                    self._draw_grid(view_mat, pt_proj_mat)
                    GL.glDisable(GL.GL_BLEND)
                    if getattr(self.renderer, "show_bboxes", False):
                        self.renderer.render_bboxes_overlay(
                            view_mat=view_mat,
                            proj_mat=pt_proj_mat,
                            selected_prim_path=sel_paths,
                            viewport_width=width,
                            viewport_height=height,
                            target_fbo=frame_fbo,
                            viewport_rect=display_rect,
                        )
                    if sel_paths and getattr(self.renderer, "show_selection_highlight", True):
                        self.renderer.render_selection_outline(
                            view_mat=view_mat,
                            proj_mat=pt_proj_mat,
                            selected_prim_path=sel_paths,
                            viewport_width=width,
                            viewport_height=height,
                            target_fbo=frame_fbo,
                            display_rect=display_rect,
                        )
                    self.renderer.render_light_and_camera_overlays(
                        view_mat=view_mat,
                        proj_mat=pt_proj_mat,
                        selected_prim_path=sel_paths,
                        viewport_width=width,
                        viewport_height=height,
                        target_fbo=frame_fbo,
                        viewport_rect=display_rect,
                    )
                    if display_rect is not None:
                        GL.glViewport(0, 0, width, height)
                else:
                    # Show responsive OpenGL preview while background Morton LBVH builds
                    self.renderer.render(
                        view_mat=view_mat,
                        proj_mat=proj_mat,
                        eye_pos=eye_pos,
                        draw_mode=draw_mode_now,
                        selected_prim_path=sel_paths,
                        viewport_width=width,
                        viewport_height=height,
                        default_fbo=frame_fbo,
                    )
                    self._draw_grid(view_mat, proj_mat)
                    GL.glDisable(GL.GL_BLEND)
                if more_samples:
                    frame_ms = (time.perf_counter() - t_frame_start) * 1000.0
                    next_ms = max(16, min(120, int(frame_ms * 0.25))) if not bvh_building_now else 25
                    self._pt_progressive_timer.setInterval(next_ms)
                    if not self._pt_progressive_timer.isActive():
                        self._pt_progressive_timer.start()
            else:
                use_draft_or_non_shaded = (
                    getattr(self.renderer, "quality_preset", "High") == "Draft"
                    or draw_mode_now not in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface")
                )
                if use_draft_or_non_shaded:
                    try:
                        self.renderer.draw_dome_background(view_mat, proj_mat)
                    except Exception as e:
                        print(f"[Viewport Dome Sky Warning]: {e}")
                self.renderer.render(
                    view_mat=view_mat,
                    proj_mat=proj_mat_render,
                    proj_mat_unjittered=proj_mat,
                    eye_pos=eye_pos,
                    draw_mode=draw_mode_now,
                    selected_prim_path=sel_paths,
                    viewport_width=width,
                    viewport_height=height,
                    default_fbo=frame_fbo,
                    render_overlays_now=False,
                )
        except Exception as e:
            print(f"[Viewport Render Warning]: {e}")

        if not use_pt_now:
            # Post-AA LDR Overlay Pipeline: AA -> blit depth -> Grid + Overlays + Gizmo -> blit to default FBO
            ldr_fbo = 0
            try:
                if self.renderer._ensure_ldr_overlay_fbo(width, height):
                    ldr_fbo = int(getattr(self.renderer, "_ldr_overlay_fbo", 0) or 0)
            except Exception:
                ldr_fbo = 0
            aa_target = ldr_fbo if ldr_fbo != 0 else default_fbo
            try:
                self.renderer.apply_aa_pass(width, height, aa_target, src_fbo=frame_fbo)
            except Exception as e:
                print(f"[Viewport AA Warning]: {e}")

            if ldr_fbo != 0 and frame_fbo != ldr_fbo:
                try:
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, int(frame_fbo))
                    GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, int(ldr_fbo))
                    GL.glBlitFramebuffer(
                        0, 0, width, height,
                        0, 0, width, height,
                        GL.GL_DEPTH_BUFFER_BIT,
                        GL.GL_NEAREST,
                    )
                except Exception as _exc:
                    _LOGGER.debug("paintGL depth blit failed: %s", _exc)
            try:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(aa_target))
                GL.glViewport(0, 0, width, height)
            except Exception as _exc:
                _LOGGER.debug("paintGL overlay bind failed: %s", _exc)

            self._draw_grid(view_mat, proj_mat)
            try:
                self.renderer.render_overlays(
                    view_mat=view_mat,
                    proj_mat=proj_mat,
                    wire_proj_mat=proj_mat_render if taa_active else None,
                    eye_pos=eye_pos,
                    draw_mode=draw_mode_now,
                    selected_prim_path=sel_paths,
                    viewport_width=width,
                    viewport_height=height,
                )
            except Exception as e:
                print(f"[Viewport Overlays Warning]: {e}")

        # Render 3D Transform Gizmo (Translate / Scale / Rotate) only when exactly 1 prim is selected
        # And DO NOT render gizmo directly in front of lens if looking through this exact camera
        is_looking_through_selected_cam = (
            self.camera.active_camera_path is not None
            and self.selected_prim_path == self.camera.active_camera_path
        )
        if (
            self.selected_prim_path
            and len(self.selected_prim_paths) <= 1
            and self.stage
            and self.gizmo.mode != GizmoMode.SELECT
            and not is_looking_through_selected_cam
        ):
            try:
                prim = self.stage.GetPrimAtPath(Sdf.Path(self.selected_prim_path))
                if prim.IsValid():
                    xformable = UsdGeom.Xformable(prim)
                    if xformable:
                        world_mat = xformable.ComputeLocalToWorldTransform(Usd.TimeCode(self.current_time))
                        pivot_world = self._compute_prim_pivot_world_position(prim, world_mat)
                        self.gizmo.set_transform(np.array(world_mat, dtype=np.float32), pivot_world_pos=pivot_world)
                        if self.gizmo.is_dragging:
                            if pivot_world is not None:
                                self.gizmo.world_position = pivot_world
                            else:
                                self.gizmo.world_position = Gf.Vec3d(self._gizmo_current_pos)
                        self.gizmo.render(view_mat, proj_mat, eye_pos, viewport_size=(width, height))
            except Exception as _exc:
                _LOGGER.debug("paintGL gizmo render failed: %s", _exc)

        if not use_pt_now:
            try:
                self.renderer.blit_ldr_overlay_to_default(width, height, default_fbo)
            except Exception as e:
                print(f"[Viewport Overlay Blit Warning]: {e}")
        else:
            try:
                self.renderer.apply_aa_pass(width, height, default_fbo, src_fbo=frame_fbo)
            except Exception as e:
                print(f"[Viewport AA Warning]: {e}")

        frame_ms = max(0.05, (time.perf_counter() - t_frame_start) * 1000.0)
        inst_fps = min(999.0, 1000.0 / frame_ms)
        prev_fps = getattr(self, "_fps_smooth", 0.0)
        if prev_fps <= 0.0:
            self._fps_smooth = inst_fps
            self._frame_ms_smooth = frame_ms
        else:
            self._fps_smooth = 0.25 * inst_fps + 0.75 * prev_fps
            self._frame_ms_smooth = 0.25 * frame_ms + 0.75 * self._frame_ms_smooth
        now = time.perf_counter()
        hud_interval = 0.05 if self.render_engine == "RTX" else 0.2
        pt_obj = getattr(self, "pathtracer", None)
        pt_conv = (self.render_engine == "RTX") and bool(getattr(pt_obj, "is_converged", False))
        pt_finished = (self.render_engine == "RTX") and ((not more_samples) or pt_conv)
        if pt_finished or (now - getattr(self, "_last_hud_fps_update", 0.0) >= hud_interval):
            self._last_hud_fps_update = now
            self._update_hud()
        if (
            not use_pt_now
            and not getattr(self, "_gl_cleaned", False)
            and int(getattr(self, "_gl_convergence_remaining", 0)) > 0
            and not (hasattr(self, "renderer") and getattr(self.renderer, "interactive_nav", False))
        ):
            self._gl_convergence_remaining -= 1
            if self._gl_convergence_remaining > 0:
                t_conv = getattr(self, "_gl_convergence_timer", None)
                if t_conv is not None:
                    t_conv.start()

    def set_stage(self, stage: Optional[Usd.Stage], transform_only: bool = False, material_only: bool = False):
        self._cancel_gl_convergence()
        prev_stage = self.stage
        self.stage = stage
        self._scene_dirty = False
        self.renderer.auto_subdiv_active = self.render_engine == "RTX"
        rebuilt = False
        light_only_adopted = False
        if prev_stage is stage and stage is not None and self.renderer.batches:
            bits, _ = self._delta_tracker.consume()
            if bits == DirtyBits.NONE:
                rebuilt = True
            elif material_only and not (bits & (DirtyBits.TOPOLOGY | DirtyBits.POINTS)) and hasattr(self.renderer, "refresh_materials_from_stage"):
                rebuilt = self.renderer.refresh_materials_from_stage(self.stage, self.current_time)
            else:
                inc_res = self.renderer.try_incremental_stage_update(stage, self.current_time, bits)
                if inc_res in ("noop", "incremental"):
                    rebuilt = True
        elif material_only and prev_stage is not None and self.stage is not None and self.renderer.batches:
            if hasattr(self.renderer, "refresh_materials_from_stage"):
                rebuilt = self.renderer.refresh_materials_from_stage(self.stage, self.current_time)
        elif transform_only and prev_stage is not None and self.stage is not None:
            if hasattr(self.renderer, "refresh_from_stage_at_time"):
                rebuilt = self.renderer.refresh_from_stage_at_time(self.stage, self.current_time)
            elif hasattr(self.renderer, "refresh_transforms_from_stage"):
                rebuilt = self.renderer.refresh_transforms_from_stage(self.stage, self.current_time)
            if rebuilt and hasattr(self.renderer, "refresh_lights_from_stage"):
                self.renderer.refresh_lights_from_stage(self.stage, self.current_time)
        elif (
            prev_stage is not None
            and self.stage is not None
            and (self.renderer.batches or getattr(self.renderer, "_last_stage", None) is prev_stage)
            and hasattr(self.renderer, "try_adopt_light_only_stage")
        ):
            rebuilt = self.renderer.try_adopt_light_only_stage(prev_stage, self.stage, self.current_time)
            light_only_adopted = bool(rebuilt)
        if not rebuilt:
            self.renderer.rebuild_from_stage(self.stage, self.current_time)
            if hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()
        if prev_stage is not stage:
            self._delta_tracker.attach(stage)
            if hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()
        else:
            self._delta_tracker.clear()

        if stage is None:
            geom_changed = True
            if hasattr(self.pathtracer, "mark_stage_changed"):
                self.pathtracer.mark_stage_changed(self.renderer)
            else:
                self.pathtracer.mark_scene_dirty()
        elif hasattr(self.pathtracer, "mark_stage_changed"):
            geom_changed = bool(self.pathtracer.mark_stage_changed(self.renderer))
        else:
            self.pathtracer.mark_scene_dirty()
            geom_changed = True

        if (stage is None or (prev_stage is not stage and self.render_engine == "RTX" and geom_changed)) and self.isValid():
            from PySide6.QtGui import QOpenGLContext
            ctx = self.context()
            ctx_valid = bool(ctx is not None and ctx.isValid())
            already_current = ctx_valid and (QOpenGLContext.currentContext() is ctx)
            made_current = False
            if ctx_valid and not already_current:
                try:
                    self.makeCurrent()
                    made_current = True
                except Exception:
                    made_current = False
            try:
                if stage is None and getattr(self, "pathtracer", None) is not None and hasattr(self.pathtracer, "release_rtx_vram"):
                    self.pathtracer.release_rtx_vram(release_optix=True, release_oidn=True)
                if self.render_engine == "RTX" and hasattr(self.renderer, "release_lookdev_vram"):
                    self.renderer.release_lookdev_vram(release_arrays=True, ctx_token=getattr(self, "_gl_ctx_token", None))
            finally:
                if made_current:
                    try:
                        self.doneCurrent()
                    except Exception as _exc:
                        _LOGGER.debug("set_stage doneCurrent failed: %s", _exc)
        if self.stage and self.camera.active_camera_path:
            try:
                cam_prim = self.stage.GetPrimAtPath(Sdf.Path(self.camera.active_camera_path))
                if cam_prim.IsValid() and cam_prim.IsA(UsdGeom.Camera):
                    self.camera.sync_from_usd_camera(cam_prim, self.current_time)
            except Exception as _exc:
                _LOGGER.debug("set_stage camera sync skipped: %s", _exc)
        elif (
            prev_stage is not stage
            and self.stage is not None
            and not transform_only
            and not light_only_adopted
            and not getattr(self, "_camera_user_modified", False)
            and not self.camera.active_camera_path
            and self._is_camera_at_factory_default()
            and self.renderer.batches
        ):
            self.focus_selection()
        if self.selected_prim_path:
            self._sync_gizmo_from_stage()
        self._sync_or_schedule_dome_ibl()
        self._update_hud()
        self.update()

    def cancel_pending_ibl(self) -> None:
        coord = getattr(self, "_ibl_coordinator", None)
        if coord is not None:
            coord.cancel_all()
        if hasattr(self, "renderer") and self.renderer is not None:
            self.renderer._defer_uncached_dome_ibl = False

    def wait_for_pending_ibl(self, timeout_ms: int = 5000) -> bool:
        coord = getattr(self, "_ibl_coordinator", None)
        if coord is not None:
            return coord.wait_for_pending(timeout_ms=timeout_ms)
        return True

    def _sync_or_schedule_dome_ibl(self) -> None:
        if getattr(self, "_gl_cleaned", False):
            return
        r = getattr(self, "renderer", None)
        coord = getattr(self, "_ibl_coordinator", None)
        if r is None:
            return
        dome_path = getattr(r, "dome_texture_path", None)
        dome_active = bool(
            getattr(r, "has_dome_light", False)
            and dome_path
            and float(getattr(r, "dome_intensity", 0.0)) > 1e-6
            and not (hasattr(r, "_is_prim_locally_muted") and r._is_prim_locally_muted(getattr(r, "dome_prim_path", None)))
        )
        if not dome_active or not os.path.exists(str(dome_path)):
            if coord is not None:
                coord.cancel_all()
            r._defer_uncached_dome_ibl = False
            return

        from usd_composer.renderer.textures import TextureManager

        fmt = int(getattr(r, "dome_texture_format", 0) or 0)
        subtract_sun = bool(getattr(r, "enable_shadows", False))
        dome_cs = self.color_mgr.resolve_file_colorspace(dome_path)
        ctx_tok = getattr(self, "_gl_ctx_token", None)
        need_cube = (getattr(self, "render_engine", "OpenGL") != "RTX")
        if ctx_tok and TextureManager.is_dome_cached(ctx_tok, dome_path, dome_cs, subtract_sun, fmt, need_cube=need_cube):
            r._defer_uncached_dome_ibl = False
            return

        if not bool(getattr(self, "async_dome_ibl", True)):
            r._defer_uncached_dome_ibl = False
            return

        try:
            fsize = os.path.getsize(dome_path)
        except Exception:
            fsize = 0
        if fsize < int(getattr(self, "async_dome_min_bytes", 262_144)):
            r._defer_uncached_dome_ibl = False
            return

        r._defer_uncached_dome_ibl = True
        if ctx_tok and coord is not None:
            coord.schedule(
                dome_path,
                colorspace=dome_cs,
                subtract_sun=subtract_sun,
                dome_format=fmt,
                ctx_token=ctx_tok,
                vram_epoch=int(getattr(r, "_lookdev_vram_epoch", 0)),
            )

    def notify_pathtracer_interactive(
        self,
        geometry_changed: bool = False,
        transform_target_path: Optional[str] = None,
        transform_world_mat=None,
    ):
        """Restarts Path Tracer / RTX accumulation smoothly during live MMB, gizmo, or panel scrubbing."""
        if self.render_engine == "RTX":
            if geometry_changed and transform_target_path and transform_world_mat is not None:
                self.pathtracer.notify_interactive_transform(
                    self.renderer,
                    transform_target_path,
                    transform_world_mat,
                )
            else:
                self.pathtracer.notify_interactive_edit(geometry_dirty=geometry_changed)
            self._pt_interactive_idle_timer.start()

    def _on_pt_interactive_idle(self):
        self.pathtracer.set_interactive_hold(False)
        if self.render_engine == "RTX":
            self.update()

    def _cancel_gl_convergence(self):
        """Stops any pending finite OpenGL temporal convergence burst (0% idle at rest)."""
        self._gl_convergence_remaining = 0
        t = getattr(self, "_gl_convergence_timer", None)
        if t is not None:
            try:
                t.stop()
            except Exception as _exc:
                _LOGGER.debug("Convergence timer stop failed: %s", _exc)

    def _start_gl_convergence_burst(self, frames: int = 7):
        """Resets temporal history and runs a finite single-shot burst (1 settled + 6 convergence frames)."""
        if getattr(self, "_gl_cleaned", False) or self.render_engine != "OpenGL":
            return
        if hasattr(self, "renderer") and self.renderer is not None:
            if hasattr(self.renderer, "reset_temporal_history"):
                self.renderer.reset_temporal_history()
            elif hasattr(self.renderer, "reset_taa_history"):
                self.renderer.reset_taa_history()
            draw_mode_now = self.draw_mode_combo.currentText() if hasattr(self, "draw_mode_combo") else "Smooth Shaded"
            if hasattr(self.renderer, "needs_temporal_convergence") and self.renderer.needs_temporal_convergence(draw_mode_now):
                self._gl_convergence_remaining = max(0, int(frames))
            else:
                self._gl_convergence_remaining = 0
        self.update()

    def _on_gl_convergence_tick(self):
        if getattr(self, "_gl_cleaned", False) or self.render_engine != "OpenGL":
            self._gl_convergence_remaining = 0
            return
        if hasattr(self, "renderer") and self.renderer is not None and getattr(self.renderer, "interactive_nav", False):
            self._gl_convergence_remaining = 0
            return
        if int(getattr(self, "_gl_convergence_remaining", 0)) > 0:
            self.update()

    def _trigger_gl_interactive_nav(self):
        """Enables interactive GL navigation mode and restarts the 150 ms restore timer."""
        if getattr(self, "_gl_cleaned", False):
            return
        self._cancel_gl_convergence()
        if hasattr(self, "renderer") and self.renderer is not None:
            self.renderer.interactive_nav = True
        t = getattr(self, "_gl_interactive_timer", None)
        if t is not None:
            t.start()

    def _on_gl_interactive_idle(self):
        """Restores full-quality rendering 150 ms after interactive camera navigation stops."""
        changed = False
        if hasattr(self, "renderer") and self.renderer is not None and getattr(self.renderer, "interactive_nav", False):
            self.renderer.interactive_nav = False
            changed = True
        if changed and not getattr(self, "_gl_cleaned", False) and self.render_engine == "OpenGL":
            self._start_gl_convergence_burst(7)

    def _cancel_box_selection(self):
        """Clears any active marquee box selection border so it never remains stuck."""
        if getattr(self, "_is_box_selecting", False):
            self._is_box_selecting = False
            self.update()

    def _sync_purpose_controls(self, purposes):
        """Synchronizes toolbar & P-menu purpose checkboxes with active renderer purposes."""
        p_set = set(purposes or {"default"})
        state_map = {
            "Render": "render" in p_set,
            "Proxy": "proxy" in p_set,
            "Guide": "guide" in p_set,
            "Default": "default" in p_set,
        }
        self.purpose_default_checked = state_map["Default"]
        for attr, key in (("btn_render", "Render"), ("btn_proxy", "Proxy"), ("btn_guide", "Guide")):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.blockSignals(True)
                btn.setChecked(state_map[key])
                btn.blockSignals(False)
        checks = getattr(self, "purpose_checks", None) or {}
        for key, chk in checks.items():
            if chk is not None and key in state_map:
                chk.blockSignals(True)
                chk.setChecked(state_map[key])
                chk.blockSignals(False)

    def set_render_engine(self, engine_name: str):
        norm = str(engine_name or "OpenGL").strip()
        if norm == "Path Tracer":
            norm = "RTX"
        if norm not in ("OpenGL", "RTX"):
            norm = "OpenGL"
        self._cancel_gl_convergence()
        self._cancel_box_selection()
        prev_engine = getattr(self, "render_engine", "OpenGL")
        self.render_engine = norm
        self.renderer.render_engine = norm
        res_mode = str(getattr(self, "vram_residency_mode", "exclusive") or "exclusive").strip().lower()
        self.renderer.vram_residency_mode = res_mode
        if res_mode == "exclusive" and prev_engine != norm and self.isValid():
            from PySide6.QtGui import QOpenGLContext
            ctx = self.context()
            ctx_valid = bool(ctx is not None and ctx.isValid())
            already_current = ctx_valid and (QOpenGLContext.currentContext() is ctx)
            made_current = False
            if ctx_valid and not already_current:
                try:
                    self.makeCurrent()
                    made_current = True
                except Exception:
                    made_current = False
            try:
                if norm == "RTX":
                    if hasattr(self.renderer, "release_lookdev_vram"):
                        self.renderer.release_lookdev_vram(release_arrays=True, ctx_token=getattr(self, "_gl_ctx_token", None))
                else:
                    if getattr(self, "pathtracer", None) is not None and hasattr(self.pathtracer, "release_rtx_vram"):
                        self.pathtracer.release_rtx_vram(release_optix=True, release_oidn=True)
            finally:
                if made_current:
                    try:
                        self.doneCurrent()
                    except Exception as _exc:
                        _LOGGER.debug("set_render_engine doneCurrent failed: %s", _exc)
        if hasattr(self, "render_engine_combo") and self.render_engine_combo.currentText() != norm:
            self.render_engine_combo.blockSignals(True)
            self.render_engine_combo.setCurrentText(norm)
            self.render_engine_combo.blockSignals(False)
        self._sync_or_schedule_dome_ibl()
        prev_auto = prev_engine == "RTX" or bool(getattr(self.renderer, "auto_subdiv_active", False))
        new_auto = norm == "RTX"
        self.renderer.auto_subdiv_active = new_auto

        # Render modes (RTX / Path Tracer) switch Proxy -> Render/Default temporarily,
        # and returning to OpenGL restores the pre-Render purpose configuration.
        if new_auto:
            cur_purps = set(getattr(self.renderer, "active_purposes", {"default", "render"}))
            if not prev_auto:
                self._saved_opengl_purposes = set(cur_purps)
            if "proxy" in cur_purps or ("render" not in cur_purps and "default" not in cur_purps):
                next_purps = (cur_purps - {"proxy"}) | {"default", "render"}
                self.renderer.set_active_purposes(next_purps)
                self._sync_purpose_controls(next_purps)
        elif prev_auto:
            saved_purps = getattr(self, "_saved_opengl_purposes", None)
            if saved_purps:
                restored = set(saved_purps)
                self._saved_opengl_purposes = None
                self.renderer.set_active_purposes(restored)
                self._sync_purpose_controls(restored)

        dstats = getattr(self.renderer, "last_dedup_stats", None) or {}
        was_lod_applied = bool(dstats.get("lod_applied", False))
        unique_orig_tris = int(dstats.get("unique_orig_tris", 0) or 0)
        explicit_keep_lod = bool(getattr(self, "keep_lod_for_rtx", False))
        if not bool(getattr(self, "_rtx_keep_lod_by_guard", False)) and bool(getattr(self.renderer, "keep_lod_for_rtx", False)):
            explicit_keep_lod = True
        vram_guard_triggered = False
        if new_auto:
            try:
                from usd_composer.renderer.rtx_optix_engine import estimate_rtx_vram_requirement
                force_g = bool(getattr(self, "rtx_force_vram_guard", False))
                self.renderer.rtx_force_vram_guard = force_g
                dpr_cur = float(self.devicePixelRatioF() or 1.0)
                vp_sz = (max(8, int(self.width() * dpr_cur)), max(8, int(self.height() * dpr_cur)))
                self.renderer._last_vp_size = vp_sz
                vinfo = estimate_rtx_vram_requirement(
                    self.renderer,
                    force_guard=force_g,
                    optix_engine=getattr(self.pathtracer, "_optix_engine", None),
                    viewport_size=vp_sz,
                    enable_restir=bool(getattr(self.pathtracer, "rtx_enable_restir", True)) if self.pathtracer is not None else True,
                    denoiser_mode=str(getattr(self.pathtracer, "rtx_denoiser_mode", "auto")) if self.pathtracer is not None else "auto",
                )
                vram_guard_triggered = bool(vinfo.get("guard", False))
                eff_keep_lod = bool(explicit_keep_lod or vram_guard_triggered or (unique_orig_tris > 2_000_000))
                self._rtx_keep_lod_by_guard = bool(eff_keep_lod and not explicit_keep_lod)
                self.renderer.keep_lod_for_rtx = eff_keep_lod
                self.renderer.rtx_vram_guard_active = vram_guard_triggered
                self.renderer.rtx_vram_guard_reason = str(vinfo.get("reason", ""))
                if self.pathtracer is not None:
                    self.pathtracer.rtx_vram_scale_cap = float(vinfo.get("recommended_rtx_scale_cap", 1.0))
                    self.pathtracer._rtx_oidn_cuda_safe = bool(vinfo.get("oidn_cuda_safe", True))
                if vram_guard_triggered:
                    # Keep LOD geometry & do NOT inflate Catmull-Clark subdiv on OOM-guarded scenes
                    self.renderer.auto_subdiv_active = False
                    if self.pathtracer is not None:
                        self.pathtracer.rtx_vram_guard_active = True
                        self.pathtracer.rtx_vram_guard_reason = self.renderer.rtx_vram_guard_reason
                        if getattr(self.pathtracer, "_optix_engine", None) is not None:
                            self.pathtracer._optix_engine.vram_guard_active = True
                            self.pathtracer._optix_engine.vram_guard_reason = self.renderer.rtx_vram_guard_reason
                elif self.pathtracer is not None:
                    self.pathtracer.rtx_vram_guard_active = False
                    self.pathtracer.rtx_vram_guard_reason = ""
            except Exception:
                self._rtx_keep_lod_by_guard = bool((unique_orig_tris > 2_000_000) and not explicit_keep_lod)
                self.renderer.keep_lod_for_rtx = bool(explicit_keep_lod or (unique_orig_tris > 2_000_000))
                self.renderer.rtx_vram_guard_active = False
                self.renderer.rtx_vram_guard_reason = ""
                if self.pathtracer is not None:
                    self.pathtracer.rtx_vram_scale_cap = 1.0
                    self.pathtracer._rtx_oidn_cuda_safe = True
        else:
            self._rtx_keep_lod_by_guard = False
            self.renderer.keep_lod_for_rtx = explicit_keep_lod
            self.renderer.rtx_vram_guard_active = False
            self.renderer.rtx_vram_guard_reason = ""
            if self.pathtracer is not None:
                self.pathtracer.rtx_vram_guard_active = False
                self.pathtracer.rtx_vram_guard_reason = ""
                self.pathtracer.rtx_vram_scale_cap = 1.0
                self.pathtracer._rtx_oidn_cuda_safe = True

        need_lod_rebuild = (
            self.stage is not None
            and bool(getattr(self.renderer, "auto_lod_enabled", True))
            and (new_auto != prev_auto)
            and (
                (new_auto and was_lod_applied and not bool(self.renderer.keep_lod_for_rtx))
                or (
                    not new_auto
                    and (
                        unique_orig_tris > int(getattr(self.renderer, "auto_lod_poly_budget", 8000000) or 8000000)
                        or int(dstats.get("raw_total_tris", 0) or 0)
                        > int(getattr(self.renderer, "auto_lod_instanced_budget", 24000000) or 24000000)
                    )
                )
            )
        )
        eff_subdiv_auto_changed = bool(getattr(self.renderer, "auto_subdiv_active", False) != prev_auto)
        has_subdiv_targets = bool(getattr(self.renderer, "_has_auto_subdiv_candidates", True))
        need_subdiv_rebuild = bool(
            int(getattr(self.renderer, "subdiv_level", -1)) < 0
            and eff_subdiv_auto_changed
            and has_subdiv_targets
            and (not new_auto or (not bool(self.renderer.keep_lod_for_rtx) and unique_orig_tris <= 2_000_000))
        )
        if self.stage is not None and (need_lod_rebuild or need_subdiv_rebuild):
            self.renderer.rebuild_from_stage(self.stage, getattr(self, "current_time", 0.0))
        elif new_auto and self.stage is not None and hasattr(self.renderer, "sync_gpu_deformed_batches_to_cpu"):
            self.renderer.sync_gpu_deformed_batches_to_cpu(self.stage, getattr(self, "current_time", 0.0))
        self.pathtracer.mark_scene_dirty()
        if not new_auto and prev_engine != norm and hasattr(self.renderer, "reset_temporal_history"):
            self.renderer.reset_temporal_history(reset_hdr=True)
        if hasattr(self, "sync_ui_from_renderer"):
            self.sync_ui_from_renderer()
        else:
            if hasattr(self, "_sync_lighting_menu_render_mode"):
                self._sync_lighting_menu_render_mode(norm == "RTX")
            panel = getattr(self, "_display_settings_panel", None)
            if panel is not None:
                panel.sync_from_renderer()
        self._update_hud()
        self.update()

    def set_playback_active(self, playing: bool):
        playing_b = bool(playing)
        if self._playback_active == playing_b:
            return
        self._playback_active = playing_b
        if not playing_b and self.render_engine == "RTX":
            if self.stage is not None and hasattr(self.renderer, "sync_gpu_deformed_batches_to_cpu"):
                self.renderer.sync_gpu_deformed_batches_to_cpu(self.stage, self.current_time)
            self.pathtracer.set_interactive_hold(False)
            self.pathtracer.mark_stage_changed(self.renderer)
            self.update()

    def set_time_code(self, time_code: float):
        if self.current_time != time_code:
            self._cancel_gl_convergence()
            self.current_time = time_code
            use_pt_now = (
                self.render_engine == "RTX"
                and not (self._playback_active and int(getattr(self.pathtracer, "_num_tris", 0)) > 100000)
            )
            can_gpu_refit = (
                self.isValid()
                and (
                    getattr(self.pathtracer, "_optix_active", False)
                    or getattr(self.pathtracer, "_refit_meta", None) is not None
                )
                and getattr(self.renderer, "_gl_deformer", None) is not None
            )
            prefer_gpu_deform = (not use_pt_now) or self._playback_active or can_gpu_refit
            refreshed = False
            if self.stage is not None:
                gl_bound = False
                if prefer_gpu_deform and self.isValid():
                    try:
                        self.makeCurrent()
                        gl_bound = True
                    except Exception:
                        gl_bound = False
                try:
                    if hasattr(self.renderer, "refresh_from_stage_at_time"):
                        refreshed = self.renderer.refresh_from_stage_at_time(
                            self.stage, self.current_time, prefer_gpu_deform=prefer_gpu_deform
                        )
                    elif hasattr(self.renderer, "refresh_transforms_from_stage"):
                        refreshed = self.renderer.refresh_transforms_from_stage(self.stage, self.current_time)
                except Exception:
                    refreshed = False
                finally:
                    if gl_bound:
                        try:
                            self.doneCurrent()
                        except Exception as _exc:
                            _LOGGER.debug("set_time_code doneCurrent failed: %s", _exc)
            if not refreshed:
                self._scene_dirty = True
            if use_pt_now:
                heavy_bvh = int(getattr(self.pathtracer, "_num_tris", 0)) > 100000
                if self._playback_active and heavy_bvh:
                    # Keep playback responsive via OpenGL preview; rebuild heavy BVH when paused/stepped
                    self.pathtracer.set_interactive_hold(True)
                    self.pathtracer.mark_scene_dirty()
                else:
                    if not refreshed:
                        self.pathtracer.mark_scene_dirty()
                    elif hasattr(self.pathtracer, "mark_stage_changed"):
                        self.pathtracer.mark_stage_changed(self.renderer)
                    else:
                        self.pathtracer.mark_scene_dirty()
                    if not self._playback_active:
                        self.pathtracer.notify_interactive_edit(geometry_dirty=False, reset_temporal=False)
                        self._pt_interactive_idle_timer.start()
            if self.stage and self.camera.active_camera_path:
                try:
                    cam_prim = self.stage.GetPrimAtPath(Sdf.Path(self.camera.active_camera_path))
                    if cam_prim.IsValid() and cam_prim.IsA(UsdGeom.Camera):
                        self.camera.sync_from_usd_camera(cam_prim, self.current_time)
                except Exception as _exc:
                    _LOGGER.debug("set_time_code camera sync skipped: %s", _exc)
            if self.selected_prim_path and self.stage:
                self._sync_gizmo_from_stage()
            if not self._playback_active or (int(round(self.current_time)) % 8 == 0):
                self._update_hud()
            self.update()

    def set_selected_prim(self, prim_path_str: Optional[str]):
        if prim_path_str and prim_path_str != "/":
            self.set_selected_prims([prim_path_str])
        else:
            self.set_selected_prims([])

    def set_selected_prims(self, prim_paths: List[str]):
        clean_paths = [p for p in prim_paths if p and p != "/"]
        self.selected_prim_paths = set(clean_paths)
        self.selected_prim_path = clean_paths[-1] if len(clean_paths) == 1 else None
        if len(clean_paths) == 1:
            self._sync_gizmo_from_stage()
        else:
            self.gizmo.hover_axis = -1
            self.gizmo.is_dragging = False
        self.update()

    def _sync_gizmo_from_stage(self):
        """Synchronizes the gizmo position and orientation to the current stage prim transform."""
        self._init_prim_transform_state()

    def _is_camera_at_factory_default(self) -> bool:
        cam = getattr(self, "camera", None)
        if cam is None:
            return False
        t = cam.target
        return (
            abs(float(t[0])) < 1e-4
            and abs(float(t[1])) < 1e-4
            and abs(float(t[2])) < 1e-4
            and abs(float(cam.distance) - 10.0) < 1e-3
            and abs(float(cam.yaw) - 45.0) < 1e-3
            and abs(float(cam.pitch) - 30.0) < 1e-3
            and not bool(cam.is_orthographic)
        )

    def reset_camera(self):
        self._camera_user_modified = False
        self.camera.target = Gf.Vec3d(0, 0, 0)
        self.camera.distance = 10.0
        self.camera.yaw = 45.0
        self.camera.pitch = 30.0
        self.update()

    def focus_selection(self):
        if self.stage:
            target_prims = []
            if self.selected_prim_path:
                p = self.stage.GetPrimAtPath(Sdf.Path(self.selected_prim_path))
                if p.IsValid():
                    target_prims.append(p)
            elif self.selected_prim_paths:
                for sp in self.selected_prim_paths:
                    p = self.stage.GetPrimAtPath(Sdf.Path(sp))
                    if p.IsValid():
                        target_prims.append(p)
            if not target_prims:
                target_prims = [self.stage.GetPseudoRoot()]
            try:
                bbox_cache = UsdGeom.BBoxCache(
                    Usd.TimeCode(self.current_time),
                    [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render, UsdGeom.Tokens.guide],
                )
                combined_range = Gf.Range3d()
                for tp in target_prims:
                    r = bbox_cache.ComputeWorldBound(tp).ComputeAlignedRange()
                    if not r.IsEmpty():
                        combined_range.UnionWith(r)
                if not combined_range.IsEmpty():
                    center = (combined_range.GetMin() + combined_range.GetMax()) * 0.5
                    size = combined_range.GetSize().GetLength()
                    self.camera.focus(center, distance=max(size * 1.5, 3.0))
                    self.update()
                    return
            except Exception as _exc:
                _LOGGER.debug("focus_selection failed: %s", _exc)
        self.reset_camera()

    def set_camera_view(self, view_name: str):
        """Sets viewport camera to a predefined standard angle: 'persp', 'top', 'front', 'right'."""
        v = str(view_name).lower().strip()
        if "top" in v:
            if self.camera.active_camera_path is None and not self.camera.is_orthographic:
                self.camera.save_perspective_state()
            self.camera.set_view_top()
        elif "front" in v:
            if self.camera.active_camera_path is None and not self.camera.is_orthographic:
                self.camera.save_perspective_state()
            self.camera.set_view_front()
        elif "right" in v or "side" in v:
            if self.camera.active_camera_path is None and not self.camera.is_orthographic:
                self.camera.save_perspective_state()
            self.camera.set_view_right()
        else:
            self.camera.set_view_perspective()
        if hasattr(self, "renderer"):
            self.renderer.active_camera_path = None
        self._update_camera_menu_btn_visual()
        self.update()

    def enterEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)
        super().enterEvent(event)

    def leaveEvent(self, event):
        from PySide6.QtWidgets import QApplication as _QApp
        if not (_QApp.mouseButtons() & (Qt.LeftButton | Qt.MiddleButton)):
            self._cancel_gl_convergence()
        self._cancel_box_selection()
        super().leaveEvent(event)

    def focusOutEvent(self, event):
        self._cancel_gl_convergence()
        self._cancel_box_selection()
        super().focusOutEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        self._last_mouse_pos = event.pos()
        self._mouse_pressed_pos = event.pos()
        is_alt = bool(event.modifiers() & Qt.AltModifier)

        # Gizmo handle hit testing (LMB without Alt)
        is_looking_through_selected_cam = (
            self.camera.active_camera_path is not None
            and self.selected_prim_path == self.camera.active_camera_path
        )
        if (
            event.button() == Qt.LeftButton
            and not is_alt
            and self.selected_prim_path
            and self.gizmo.mode != GizmoMode.SELECT
            and not is_looking_through_selected_cam
        ):
            ray_orig, ray_dir = self._get_pick_ray(event.pos())
            hit_axis = self.gizmo.test_hit(ray_orig, ray_dir, self.camera.get_eye_position())
            if hit_axis:
                self.gizmo.active_axis = hit_axis
                self.gizmo.is_dragging = True
                self._gizmo_initial_mouse = event.pos()
                self._gizmo_has_dragged = False
                self._init_prim_transform_state()
                if self.render_engine == "RTX" and self.stage and self.selected_prim_path:
                    try:
                        from pxr import UsdLux as _UsdLux
                        p = self.stage.GetPrimAtPath(Sdf.Path(self.selected_prim_path))
                        xf = UsdGeom.Xformable(p) if p.IsValid() else None
                        if xf and not p.IsA(_UsdLux.DomeLight) and not p.IsA(UsdGeom.Camera):
                            wm = np.array(xf.ComputeLocalToWorldTransform(Usd.TimeCode(self.current_time)), dtype=np.float32)
                            self.pathtracer.notify_interactive_transform(
                                self.renderer, self.selected_prim_path, wm, prepare_only=True
                            )
                    except Exception as _exc:
                        _LOGGER.debug("Gizmo RTX interactive transform prep failed: %s", _exc)
                self.update()
                event.accept()
                return

        # Prepare Box selection for LMB and MMB without Alt
        if is_alt and self.camera.lock_to_view and self.camera.active_camera_path:
            eye, euler_deg, _ = self.camera.compute_camera_trs()
            self._locked_cam_drag_start = (
                self.camera.active_camera_path,
                (float(eye[0]), float(eye[1]), float(eye[2])),
                (float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2])),
            )
        else:
            self._locked_cam_drag_start = None
        if not is_alt and event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._box_select_start = event.pos()
            self._box_select_current = event.pos()
            self._box_initial_selection = set(self.selected_prim_paths)
            self._is_box_selecting = False

        if is_alt and event.button() in (Qt.LeftButton, Qt.MiddleButton, Qt.RightButton):
            self._is_navigating = True
            if event.button() == Qt.RightButton:
                w = max(self.width(), 1)
                h = max(self.height(), 1)
                self._zoom_locked_ndc = (
                    (2.0 * event.pos().x()) / float(w) - 1.0,
                    1.0 - (2.0 * event.pos().y()) / float(h),
                )
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent):
        delta = event.pos() - self._last_mouse_pos
        self._last_mouse_pos = event.pos()
        is_alt = bool(event.modifiers() & Qt.AltModifier)

        # Handle active gizmo dragging
        if self.gizmo.is_dragging and self.gizmo.active_axis:
            dx = event.pos().x() - self._gizmo_initial_mouse.x()
            dy = event.pos().y() - self._gizmo_initial_mouse.y()

            # Safeguard: Only ensure transform authoring node if actually dragged >= 5px
            # AND if the prim does not already have an authoring node in the graph!
            if (dx * dx + dy * dy >= 25) and not getattr(self, "_gizmo_has_dragged", False):
                self._gizmo_has_dragged = True
                win = self.window()
                if hasattr(win, "_ensure_transform_node_for_prim"):
                    existing_node = getattr(win, "_find_node_for_prim_path", lambda p: None)(self.selected_prim_path)
                    if existing_node is None:
                        win._ensure_transform_node_for_prim(self.selected_prim_path)

            if self.gizmo.mode == GizmoMode.TRANSLATE:
                self._gizmo_current_pos = self._compute_dragged_translation(self.gizmo.active_axis, dx, dy)
            elif self.gizmo.mode == GizmoMode.ROTATE:
                deg_delta = float(dx - dy) * 0.5
                if self.gizmo.snap_enabled and self.gizmo.snap_rotate > 0:
                    sr = self.gizmo.snap_rotate
                    deg_delta = round(deg_delta / sr) * sr

                start_rot = self._gizmo_drag_start_rot
                rot_init = (
                    Gf.Rotation(Gf.Vec3d.XAxis(), float(start_rot[0]))
                    * Gf.Rotation(Gf.Vec3d.YAxis(), float(start_rot[1]))
                    * Gf.Rotation(Gf.Vec3d.ZAxis(), float(start_rot[2]))
                )
                world_to_parent = getattr(self, "_gizmo_world_to_parent", Gf.Matrix4d(1.0))

                def _safe_norm(vec: Gf.Vec3d, fallback: Gf.Vec3d) -> Gf.Vec3d:
                    ln = vec.GetLength()
                    return (vec / ln) if ln > 1e-4 else fallback

                def _unwrap_euler_xyz(rot: Gf.Rotation, ref: Gf.Vec3d) -> Gf.Vec3d:
                    decomp = rot.Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
                    c1 = (float(decomp[2]), float(decomp[1]), float(decomp[0]))
                    c2 = (float(decomp[2]) + 180.0, 180.0 - float(decomp[1]), float(decomp[0]) + 180.0)
                    best = c1
                    best_dist = float("inf")
                    ref_t = (float(ref[0]), float(ref[1]), float(ref[2]))
                    for cand in (c1, c2):
                        unwrapped = []
                        dist = 0.0
                        for val, r_val in zip(cand, ref_t):
                            u = val + 360.0 * round((r_val - val) / 360.0)
                            unwrapped.append(u)
                            d_err = u - r_val
                            dist += d_err * d_err
                        if dist < best_dist:
                            best_dist = dist
                            best = (unwrapped[0], unwrapped[1], unwrapped[2])
                    return Gf.Vec3d(best[0], best[1], best[2])

                if self.gizmo.active_axis == "CENTER":
                    cam_dir = _safe_norm(self.camera.target - self.camera.get_eye_position(), Gf.Vec3d.ZAxis())
                    parent_dir = _safe_norm(world_to_parent.TransformDir(cam_dir), cam_dir)
                    delta_rot = Gf.Rotation(parent_dir, deg_delta)
                    new_rot = rot_init * delta_rot
                    ref_rot = getattr(self, "_gizmo_current_rot", start_rot)
                    self._gizmo_current_rot = _unwrap_euler_xyz(new_rot, ref_rot)
                elif self.gizmo.active_axis in ("X", "Y", "Z"):
                    ax_vec = {
                        "X": Gf.Vec3d.XAxis(),
                        "Y": Gf.Vec3d.YAxis(),
                        "Z": Gf.Vec3d.ZAxis(),
                    }[self.gizmo.active_axis]
                    if self.gizmo.coord_space == CoordSpace.LOCAL:
                        new_rot = Gf.Rotation(ax_vec, deg_delta) * rot_init
                        aligned = True
                    else:
                        parent_ax = _safe_norm(world_to_parent.TransformDir(ax_vec), ax_vec)
                        new_rot = rot_init * Gf.Rotation(parent_ax, deg_delta)
                        aligned = abs(Gf.Dot(parent_ax, ax_vec) - 1.0) < 1e-4
                    prev_rot = getattr(self, "_gizmo_current_rot", start_rot)
                    ref_rot = (start_rot + ax_vec * deg_delta) if aligned else prev_rot
                    self._gizmo_current_rot = _unwrap_euler_xyz(new_rot, ref_rot)
            elif self.gizmo.mode == GizmoMode.SCALE:
                factor = max(0.01, 1.0 + float(dx - dy) * 0.01)
                if self.gizmo.snap_enabled and self.gizmo.snap_scale > 0:
                    ss = self.gizmo.snap_scale
                    factor = max(ss, round(factor / ss) * ss)
                s = Gf.Vec3d(self._gizmo_drag_start_scale)
                if self.gizmo.active_axis == "UNIFORM":
                    s *= factor
                elif self.gizmo.active_axis == "X":
                    s[0] *= factor
                elif self.gizmo.active_axis == "Y":
                    s[1] *= factor
                elif self.gizmo.active_axis == "Z":
                    s[2] *= factor
                self._gizmo_current_scale = s

            self._apply_interactive_transform(
                self._gizmo_current_pos, self._gizmo_current_rot, self._gizmo_current_scale
            )
            self.prim_transform_interactive.emit(
                self.selected_prim_path,
                self._gizmo_current_pos,
                self._gizmo_current_rot,
                self._gizmo_current_scale,
            )
            self.update()
            event.accept()
            return

        # Gizmo hover testing when not navigating and not box selecting
        if not is_alt and not getattr(self, "_is_box_selecting", False) and self.selected_prim_path and self.gizmo.mode != GizmoMode.SELECT and not getattr(self, "_is_navigating", False):
            if not (self.camera.active_camera_path is not None and self.selected_prim_path == self.camera.active_camera_path):
                ray_orig, ray_dir = self._get_pick_ray(event.pos())
                hover_axis = self.gizmo.test_hit(ray_orig, ray_dir, self.camera.get_eye_position())
                if hover_axis != self.gizmo.hover_axis:
                    self.gizmo.hover_axis = hover_axis
                    self.update()

        # Box Selection (LMB or MMB drag without Alt)
        if not is_alt and (event.buttons() & (Qt.LeftButton | Qt.MiddleButton)):
            dist = (event.pos() - getattr(self, "_box_select_start", event.pos())).manhattanLength()
            if dist >= 4 or getattr(self, "_is_box_selecting", False):
                self._is_box_selecting = True
                self._box_select_current = event.pos()
                box_rect = QRect(self._box_select_start, self._box_select_current).normalized()
                self._select_prims_in_box(box_rect, event.modifiers(), commit=False)
                self.update()
                event.accept()
                return

        # Camera Navigation: Strictly requires Alt!
        if is_alt:
            # 1. Orbit: Alt + LMB (Blocked in Orthographic views: Top, Front, Right)
            if (event.buttons() & Qt.LeftButton) and not (event.modifiers() & Qt.ShiftModifier):
                if not self.camera.is_orthographic:
                    self._handle_unlocked_camera_popout()
                    self._camera_user_modified = True
                    self.camera.orbit(delta.x(), delta.y())
                    self._sync_active_camera_to_node()
                    self._trigger_gl_interactive_nav()
                    self.notify_pathtracer_interactive(geometry_changed=False)
                    self.update()
                event.accept()
                return

            # 2. Pan: Alt + MMB or Alt + Shift + LMB
            if (event.buttons() & Qt.MiddleButton) or ((event.buttons() & Qt.LeftButton) and (event.modifiers() & Qt.ShiftModifier)):
                self._handle_unlocked_camera_popout()
                self._camera_user_modified = True
                self.camera.pan(delta.x(), delta.y())
                self._sync_active_camera_to_node()
                self._trigger_gl_interactive_nav()
                self.notify_pathtracer_interactive(geometry_changed=False)
                self.update()
                event.accept()
                return

            # 3. Zoom: Alt + RMB (Smooth zoom towards locked initial cursor position)
            if event.buttons() & Qt.RightButton:
                self._handle_unlocked_camera_popout()
                self._camera_user_modified = True
                w = max(self.width(), 1)
                h = max(self.height(), 1)
                aspect = float(w) / float(h)
                cursor_ndc = getattr(self, "_zoom_locked_ndc", None)
                if cursor_ndc is None:
                    cursor_ndc = (
                        (2.0 * event.pos().x()) / float(w) - 1.0,
                        1.0 - (2.0 * event.pos().y()) / float(h),
                    )
                    self._zoom_locked_ndc = cursor_ndc
                drag_amount = float(delta.x() - delta.y())
                self.camera.zoom_towards_cursor(drag_amount, cursor_ndc=cursor_ndc, aspect=aspect)
                self._sync_active_camera_to_node()
                self._trigger_gl_interactive_nav()
                self.notify_pathtracer_interactive(geometry_changed=False)
                self.update()
                event.accept()
                return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        was_gl_nav = bool(getattr(self, "_is_navigating", False)) or bool(
            hasattr(self, "renderer") and getattr(self.renderer, "interactive_nav", False)
        )
        self._is_navigating = False
        self._zoom_locked_ndc = None
        t_gl = getattr(self, "_gl_interactive_timer", None)
        if t_gl is not None:
            try:
                t_gl.stop()
            except Exception as _exc:
                _LOGGER.debug("mouseReleaseEvent timer stop failed: %s", _exc)
        if hasattr(self, "renderer") and self.renderer is not None:
            self.renderer.interactive_nav = False
        if self.gizmo.is_dragging:
            self._cancel_gl_convergence()
            self._cancel_box_selection()
            self.gizmo.is_dragging = False
            self.gizmo.active_axis = None
            old_p = self._gizmo_drag_start_pos
            old_r = self._gizmo_drag_start_rot
            old_s = self._gizmo_drag_start_scale
            cur_p = self._gizmo_current_pos
            cur_r = self._gizmo_current_rot
            cur_s = self._gizmo_current_scale
            if cur_p != old_p or cur_r != old_r or cur_s != old_s:
                self.prim_transform_committed[str, object, object, object, object, object, object].emit(
                    self.selected_prim_path,
                    old_p,
                    old_r,
                    old_s,
                    cur_p,
                    cur_r,
                    cur_s,
                )
            self.update()
            event.accept()
            return

        cur_pos = event.position().toPoint() if hasattr(event, "position") else event.pos()

        # If Box Selection was active, perform marquee selection
        if getattr(self, "_is_box_selecting", False):
            self._is_box_selecting = False
            box_rect = QRect(self._box_select_start, cur_pos).normalized()
            self._select_prims_in_box(box_rect, event.modifiers(), commit=True)
            self.update()
            event.accept()
            return

        move_dist = (cur_pos - self._mouse_pressed_pos).manhattanLength()
        # Single click selection (LMB without Alt)
        if event.button() == Qt.LeftButton and move_dist < 4 and not (event.modifiers() & Qt.AltModifier):
            self._pick_primitive(cur_pos, event.modifiers())
            event.accept()
            return

        if was_gl_nav and not getattr(self, "_gl_cleaned", False):
            self._commit_locked_camera_undo()
            if self.render_engine == "OpenGL":
                self._start_gl_convergence_burst(7)
            else:
                self.update()
            event.accept()
            return

        self._commit_locked_camera_undo()
        super().mouseReleaseEvent(event)

    def _commit_locked_camera_undo(self, before_trs=None):
        snap = before_trs if before_trs is not None else getattr(self, "_locked_cam_drag_start", None)
        self._locked_cam_drag_start = None
        if not snap or not self.camera.lock_to_view or not self.camera.active_camera_path:
            return
        cam_path, old_t, old_r = snap
        if cam_path != self.camera.active_camera_path:
            return
        eye, euler_deg, _ = self.camera.compute_camera_trs()
        new_t = (float(eye[0]), float(eye[1]), float(eye[2]))
        new_r = (float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2]))
        if new_t == old_t and new_r == old_r:
            return
        win = self.window()
        node = win._find_node_for_prim_path(cam_path) if hasattr(win, "_find_node_for_prim_path") else None
        undo_stack = getattr(self, "undo_stack", None) or getattr(win, "undo_stack", None)
        if node is not None and undo_stack is not None:
            from usd_composer.core.undo import TransformCameraNodeCommand
            undo_stack.push(TransformCameraNodeCommand(node, old_t, old_r, new_t, new_r))
        if hasattr(win, "mark_project_dirty"):
            win.mark_project_dirty()

    def wheelEvent(self, event: QWheelEvent):
        # Camera zoom via wheel STRICTLY requires Alt!
        try:
            app_mods = QApplication.keyboardModifiers()
        except Exception:
            from PySide6.QtWidgets import QApplication as _QApp
            app_mods = _QApp.keyboardModifiers()
        is_alt = bool((event.modifiers() | app_mods) & Qt.AltModifier)
        if not is_alt:
            super().wheelEvent(event)
            return

        # On Windows, Alt+wheel can be mapped by OS/drivers to horizontal angleDelta().x()
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.angleDelta().x()
        if delta == 0 and hasattr(event, "pixelDelta"):
            p_delta = event.pixelDelta()
            if not p_delta.isNull():
                delta = p_delta.y() or p_delta.x()

        if delta != 0:
            wheel_snap = None
            if self.camera.lock_to_view and self.camera.active_camera_path:
                eye0, rot0, _ = self.camera.compute_camera_trs()
                wheel_snap = (
                    self.camera.active_camera_path,
                    (float(eye0[0]), float(eye0[1]), float(eye0[2])),
                    (float(rot0[0]), float(rot0[1]), float(rot0[2])),
                )
            self._handle_unlocked_camera_popout()
            self._camera_user_modified = True
            w = max(self.width(), 1)
            h = max(self.height(), 1)
            aspect = float(w) / float(h)
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            nx = (2.0 * pos.x()) / float(w) - 1.0
            ny = 1.0 - (2.0 * pos.y()) / float(h)
            notches = float(delta) / 120.0
            drag_amount = notches * 42.0
            self.camera.zoom_towards_cursor(drag_amount, cursor_ndc=(nx, ny), aspect=aspect)
            self._sync_active_camera_to_node()
            if wheel_snap is not None:
                self._commit_locked_camera_undo(wheel_snap)
            self._trigger_gl_interactive_nav()
            self.notify_pathtracer_interactive(geometry_changed=False)
            self.update()
            event.accept()
        else:
            event.accept()

    def keyPressEvent(self, event: QKeyEvent):
        # Undo: Ctrl+Z
        if event.matches(QKeySequence.Undo) or (event.key() == Qt.Key_Z and event.modifiers() == Qt.ControlModifier):
            if self.undo_stack:
                self.undo_stack.undo()
                event.accept()
                return

        # Redo: Ctrl+Y or Ctrl+Shift+Z
        if (
            event.matches(QKeySequence.Redo)
            or (event.key() == Qt.Key_Y and event.modifiers() == Qt.ControlModifier)
            or (event.key() == Qt.Key_Z and event.modifiers() == (Qt.ControlModifier | Qt.ShiftModifier))
        ):
            if self.undo_stack:
                self.undo_stack.redo()
                event.accept()
                return

        k = event.key()
        if k == Qt.Key_Q and event.modifiers() == Qt.NoModifier:
            self._set_gizmo_mode(GizmoMode.SELECT)
            event.accept()
            return
        elif k == Qt.Key_T and event.modifiers() == Qt.NoModifier:
            self._set_gizmo_mode(GizmoMode.TRANSLATE)
            event.accept()
            return
        elif k == Qt.Key_S and event.modifiers() == Qt.NoModifier:
            if hasattr(self, "btn_gizmo_snap"):
                self.btn_gizmo_snap.toggle()
            else:
                self._toggle_gizmo_snap(not getattr(self.gizmo, "snap_enabled", False))
            event.accept()
            return
        elif k == Qt.Key_W and event.modifiers() == Qt.NoModifier:
            cur_mode = self.draw_mode_combo.currentText()
            if cur_mode == "Wireframe":
                target_mode = getattr(self, "_last_shaded_draw_mode", "Smooth Shaded")
            else:
                self._last_shaded_draw_mode = cur_mode
                target_mode = "Wireframe"
            if hasattr(self, "_select_draw_mode"):
                self._select_draw_mode(target_mode)
            else:
                self.draw_mode_combo.setCurrentText(target_mode)
            event.accept()
            return
        elif k == Qt.Key_E and event.modifiers() == Qt.NoModifier:
            self._set_gizmo_mode(GizmoMode.SCALE)
            event.accept()
            return
        elif k == Qt.Key_R and event.modifiers() == Qt.NoModifier:
            self._set_gizmo_mode(GizmoMode.ROTATE)
            event.accept()
            return
        elif k == Qt.Key_F and event.modifiers() == Qt.NoModifier:
            self._camera_user_modified = True
            self.focus_selection()
            event.accept()
            return
        elif k == Qt.Key_D and event.modifiers() == Qt.NoModifier:
            self._toggle_display_settings_panel()
            event.accept()
            return
        super().keyPressEvent(event)
