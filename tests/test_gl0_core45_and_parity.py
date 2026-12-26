"""Tests for Minifázis GL-0.1 (OpenGL 4.5 Core Profile & Post-AA Overlays) and GL-0.2 (Parity & Velocity Prep)."""

from __future__ import annotations

import os
import tempfile
import unittest
import numpy as np
from OpenGL import GL
from PySide6.QtGui import QImage, QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


def _get_qapp():
    app = QApplication.instance()
    if app is None:
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setSamples(0)
        fmt.setDepthBufferSize(24)
        QSurfaceFormat.setDefaultFormat(fmt)
        app = QApplication([])
    return app


def _make_core45_context():
    _get_qapp()
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 5)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setSamples(0)
    fmt.setDepthBufferSize(24)

    surface = QOffscreenSurface()
    surface.setFormat(fmt)
    surface.create()

    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create() or not ctx.makeCurrent(surface):
        return None, None
    return ctx, surface


def _drain_gl_errors():
    errs = []
    for _ in range(16):
        e = int(GL.glGetError())
        if e == int(GL.GL_NO_ERROR):
            break
        errs.append(e)
    return errs


class TestGL0Core45AndParity(unittest.TestCase):
    def test_core45_all_draw_modes_and_post_aa_overlays_zero_gl_error(self):
        from usd_composer.renderer.pipeline import UsdStageGLRenderer
        from usd_composer.ui.viewport.gizmo import TransformGizmo, GizmoMode

        ctx, surface = _make_core45_context()
        if ctx is None:
            self.skipTest("OpenGL 4.5 Core offscreen context unavailable")

        try:
            major = int(GL.glGetIntegerv(GL.GL_MAJOR_VERSION))
            minor = int(GL.glGetIntegerv(GL.GL_MINOR_VERSION))
            mask = int(GL.glGetIntegerv(GL.GL_CONTEXT_PROFILE_MASK))
            self.assertGreaterEqual((major, minor), (4, 5))
            self.assertTrue(bool(mask & int(GL.GL_CONTEXT_CORE_PROFILE_BIT)))

            stage = Usd.Stage.CreateInMemory()
            cube = UsdGeom.Cube.Define(stage, "/World/Cube")
            cube.GetSizeAttr().Set(2.0)

            renderer = UsdStageGLRenderer()
            renderer.rebuild_from_stage(stage)

            w, h = 256, 256
            self.assertTrue(renderer._ensure_ldr_overlay_fbo(w, h))
            ldr_fbo = int(renderer._ldr_overlay_fbo)
            self.assertNotEqual(ldr_fbo, 0)

            view = np.eye(4, dtype=np.float32)
            view[3, 2] = -6.0
            f = 1.0 / np.tan(np.radians(45.0) * 0.5)
            near, far = 0.1, 100.0
            proj = np.zeros((4, 4), dtype=np.float32)
            proj[0, 0] = f
            proj[1, 1] = f
            proj[2, 2] = (far + near) / (near - far)
            proj[2, 3] = -1.0
            proj[3, 2] = (2.0 * far * near) / (near - far)

            gizmo = TransformGizmo()
            gizmo.mode = GizmoMode.TRANSLATE
            gizmo.set_transform(np.eye(4, dtype=np.float32))
            eye_vec = Gf.Vec3d(0.0, 0.0, 6.0)

            _drain_gl_errors()
            for mode in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface", "Wireframe", "Points", "Bounding Box"):
                msaa_fbo = renderer.begin_msaa_frame(w, h, ldr_fbo)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, msaa_fbo)
                GL.glViewport(0, 0, w, h)
                GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
                renderer.draw_dome_background(view, proj)
                renderer.render(
                    view_mat=view,
                    proj_mat=proj,
                    eye_pos=eye_vec,
                    draw_mode=mode,
                    selected_prim_path="/World/Cube",
                    viewport_width=w,
                    viewport_height=h,
                    default_fbo=msaa_fbo,
                    render_overlays_now=False,
                )
                renderer.apply_aa_pass(w, h, ldr_fbo, src_fbo=msaa_fbo)
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, int(msaa_fbo))
                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, int(ldr_fbo))
                GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(ldr_fbo))
                renderer.render_overlays(
                    view_mat=view,
                    proj_mat=proj,
                    eye_pos=eye_vec,
                    draw_mode=mode,
                    selected_prim_path="/World/Cube",
                    viewport_width=w,
                    viewport_height=h,
                )
                gizmo.render(view, proj, eye_vec, viewport_size=(w, h))
                errs = _drain_gl_errors()
                self.assertEqual(errs, [], f"GL errors in draw_mode={mode}: {errs}")

            # Instanced selection outline check
            mats = np.array([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], dtype=np.float32)
            mats[1, 3, 0] = 2.5
            renderer.batches[0].instance_matrices = mats
            renderer.batches[0].instance_prim_paths = ["/World/Cube#0", "/World/Cube#1"]
            _drain_gl_errors()
            renderer.render_selection_outline(
                view_mat=view,
                proj_mat=proj,
                selected_prim_path="/World/Cube",
                viewport_width=w,
                viewport_height=h,
                target_fbo=ldr_fbo,
            )
            self.assertEqual(_drain_gl_errors(), [])

            renderer.clear()
        finally:
            ctx.doneCurrent()

    def test_material_ir_and_scene_index_preserve_coat_specular_emission(self):
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.prim_extractors import MaterialResolver
        from usd_composer.renderer.geometry import RenderPrimBatch
        from usd_composer.renderer.scene_index import clone_batch_as_instance_group

        stage = Usd.Stage.CreateInMemory()
        mat = UsdShade.Material.Define(stage, "/World/Mat")
        shader = UsdShade.Shader.Define(stage, "/World/Mat/OpenPBR")
        shader.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
        shader.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).Set(0.75)
        shader.CreateInput("coat_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.2, 0.5, 0.9))
        shader.CreateInput("specular_weight", Sdf.ValueTypeNames.Float).Set(0.42)
        shader.CreateInput("specular_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.8, 0.3))

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tex_path = tf.name
        try:
            img = QImage(4, 4, QImage.Format_RGBA8888)
            img.fill(0xFFFFFFFF)
            img.save(tex_path)
            tex_node = UsdShade.Shader.Define(stage, "/World/Mat/EmTex")
            tex_node.CreateIdAttr("ND_image_color3")
            tex_node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
            em_out = tex_node.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
            shader.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(em_out)
            mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("out", Sdf.ValueTypeNames.Token))
            cube = UsdGeom.Cube.Define(stage, "/World/Cube")
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

            ir = MaterialCompiler.compile_prim(MaterialResolver(), cube.GetPrim(), Usd.TimeCode.Default(), stage=stage)
            self.assertAlmostEqual(ir.coat_weight, 0.75, places=4)
            self.assertEqual(tuple(round(c, 3) for c in ir.coat_color), (0.2, 0.5, 0.9))
            self.assertAlmostEqual(ir.specular_weight, 0.42, places=4)
            self.assertEqual(tuple(round(c, 3) for c in ir.specular_color), (0.9, 0.8, 0.3))
            self.assertTrue(bool(ir.emission_tex_path))

            tmpl = RenderPrimBatch(
                prim_path="/World/Proto",
                transform_matrix=np.eye(4, dtype=np.float32),
                world_bbox_min=Gf.Vec3d(-1, -1, -1),
                world_bbox_max=Gf.Vec3d(1, 1, 1),
                local_bbox_min=Gf.Vec3d(-1, -1, -1),
                local_bbox_max=Gf.Vec3d(1, 1, 1),
                vertices=np.zeros((3, 3), dtype=np.float32),
                smooth_normals=np.zeros((3, 3), dtype=np.float32),
                flat_normals=np.zeros((3, 3), dtype=np.float32),
                uvs=np.zeros((3, 2), dtype=np.float32),
                tangents=np.zeros((3, 3), dtype=np.float32),
                colors=np.ones((3, 3), dtype=np.float32),
                wire_vertices=np.zeros((0, 3), dtype=np.float32),
                base_color=(0.5, 0.5, 0.5),
                roughness=0.5,
                metallic=0.0,
                coat_weight=ir.coat_weight,
                coat_color=ir.coat_color,
                specular_weight=ir.specular_weight,
                specular_color=ir.specular_color,
                emission_color=ir.emission_color,
                emission_weight=ir.emission_weight,
                emission_tex_path=ir.emission_tex_path,
                material_ir=ir,
            )
            cloned = clone_batch_as_instance_group(
                tmpl,
                "/World/Inst",
                np.array([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], dtype=np.float32),
                "default",
            )
            self.assertEqual(cloned.coat_color, ir.coat_color)
            self.assertAlmostEqual(cloned.specular_weight, ir.specular_weight, places=4)
            self.assertEqual(cloned.specular_color, ir.specular_color)
            self.assertEqual(cloned.emission_tex_path, ir.emission_tex_path)
            self.assertIs(cloned.material_ir, ir)
        finally:
            if os.path.exists(tex_path):
                os.remove(tex_path)

    def test_vbo_prev_pos_and_culler_prev_model_and_points_ui(self):
        from usd_composer.renderer.geometry import GPUMeshBuffers, RenderPrimBatch
        from usd_composer.renderer.gl_culler import GLInstanceCuller
        from usd_composer.ui.preferences_dialog import PreferencesDialog
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        ctx, surface = _make_core45_context()
        if ctx is None:
            self.skipTest("OpenGL 4.5 Core offscreen context unavailable")

        try:
            v0 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
            v1 = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float32)
            n = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
            uv = np.zeros((3, 2), dtype=np.float32)
            tan = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
            col = np.ones((3, 3), dtype=np.float32)

            buf = GPUMeshBuffers()
            self.assertTrue(buf.upload(v0, n, n, uv, tan, col, None))
            self.assertNotEqual(buf.vbo_prev_pos, 0)
            self.assertTrue(buf.update_positions_normals(v1))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf.vbo_prev_pos)
            prev_read = np.frombuffer(GL.glGetBufferSubData(GL.GL_ARRAY_BUFFER, 0, v0.nbytes), dtype=np.float32).reshape(3, 3)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            np.testing.assert_allclose(prev_read, v0, atol=1e-5)
            buf.dispose()

            m0 = np.array([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], dtype=np.float32)
            m1 = np.array([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)], dtype=np.float32)
            m1[0, 3, 0] = 0.5
            batch = RenderPrimBatch(
                prim_path="/World/InstBatch",
                transform_matrix=np.eye(4, dtype=np.float32),
                world_bbox_min=Gf.Vec3d(-1, -1, -1),
                world_bbox_max=Gf.Vec3d(1, 1, 1),
                local_bbox_min=Gf.Vec3d(-1, -1, -1),
                local_bbox_max=Gf.Vec3d(1, 1, 1),
                vertices=v0,
                smooth_normals=n,
                flat_normals=n,
                uvs=uv,
                tangents=tan,
                colors=col,
                wire_vertices=np.zeros((0, 3), dtype=np.float32),
                base_color=(0.5, 0.5, 0.5),
                roughness=0.5,
                metallic=0.0,
                instance_matrices=m0,
            )
            culler = GLInstanceCuller()
            planes = np.array(
                [[1, 0, 0, 100], [-1, 0, 0, 100], [0, 1, 0, 100], [0, -1, 0, 100], [0, 0, 1, 100], [0, 0, -1, 100]],
                dtype=np.float32,
            )
            self.assertIsNotNone(culler.cull_and_prepare(batch, 3, planes))
            batch.instance_matrices = m1
            self.assertIsNotNone(culler.cull_and_prepare(batch, 3, planes))
            prev_vbo = culler.get_prev_matrices_vbo(batch)
            self.assertNotEqual(prev_vbo, 0)
            culler.clear()

            # UI Points check
            vp = GLViewportWidget()
            items = [vp.draw_mode_combo.itemText(i) for i in range(vp.draw_mode_combo.count())]
            self.assertIn("Points", items)
            dlg = PreferencesDialog()
            pref_items = [dlg.cmb_default_shading.itemText(i) for i in range(dlg.cmb_default_shading.count())]
            self.assertIn("Points", pref_items)
        finally:
            ctx.doneCurrent()


if __name__ == "__main__":
    unittest.main()
