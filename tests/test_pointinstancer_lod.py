"""Minifázis A verification: PointInstancer-aware C++ Auto-LOD & Native Instance prototype matching."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import QApplication
from pxr import Gf, Usd, UsdGeom

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from usd_composer.renderer import usd_composer_native as _NATIVE  # noqa: E402
from usd_composer.renderer.pipeline import UsdStageGLRenderer  # noqa: E402
from usd_composer.renderer.prim_extractors import openusd_stage_cache_id  # noqa: E402


def _make_grid_mesh(stage: Usd.Stage, path: str, nx: int, ny: int, scale: float = 1.0) -> UsdGeom.Mesh:
    """Builds an indexed quad-grid USD mesh (~2*nx*ny triangles) with UVs."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = []
    uvs = []
    for j in range(ny + 1):
        v = j / float(ny)
        py = (v - 0.5) * scale
        for i in range(nx + 1):
            u = i / float(nx)
            px = (u - 0.5) * scale
            pz = 0.05 * scale * float(np.sin(px * 4.0) * np.cos(py * 4.0))
            pts.append(Gf.Vec3f(px, py, pz))
            uvs.append(Gf.Vec2f(u, v))
    counts = []
    indices = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            i0 = j * stride + i
            counts.append(4)
            indices.extend([i0, i0 + 1, i0 + stride + 1, i0 + stride])
    mesh.GetPointsAttr().Set(pts)
    mesh.GetFaceVertexCountsAttr().Set(counts)
    mesh.GetFaceVertexIndicesAttr().Set(indices)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Usd.GeomTokens if False else __import__("pxr").Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    return mesh


class TestPointInstancerLod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])
        fmt = QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        cls._surf = QOffscreenSurface()
        cls._surf.setFormat(fmt)
        cls._surf.create()
        cls._ctx = QOpenGLContext()
        cls._ctx.setFormat(fmt)
        assert cls._ctx.create(), "Failed to create headless OpenGL 4.5 context"
        assert cls._ctx.makeCurrent(cls._surf)

    @classmethod
    def tearDownClass(cls):
        if cls._ctx is not None:
            cls._ctx.doneCurrent()

    def setUp(self):
        self.assertTrue(self._ctx.makeCurrent(self._surf))

    def test_01_pointinstancer_and_native_instance_lod(self):
        """PointInstancer instances count toward C++ Auto-LOD budget and Native USD prototypes use decimated C++ geometry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            prop_path = os.path.join(tmpdir, "native_prop.usda")
            prop_st = Usd.Stage.CreateNew(prop_path)
            UsdGeom.SetStageUpAxis(prop_st, UsdGeom.Tokens.y)
            UsdGeom.Xform.Define(prop_st, "/Asset")
            _make_grid_mesh(prop_st, "/Asset/PropMesh", 120, 120, scale=1.5)  # 28,800 tris
            prop_st.SetDefaultPrim(prop_st.GetPrimAtPath("/Asset"))
            prop_st.Save()

            main_path = os.path.join(tmpdir, "main_pi_lod.usda")
            stage = Usd.Stage.CreateNew(main_path)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdGeom.Xform.Define(stage, "/World")

            # 1) PointInstancer with 1,500 instances of a 1,600-tri speck (28x28 quads = 1,568 tris -> 2.35M tris!)
            pi = UsdGeom.PointInstancer.Define(stage, "/World/DustInstancer")
            UsdGeom.Scope.Define(stage, "/World/DustInstancer/Prototypes")
            proto_xform = UsdGeom.Xform.Define(stage, "/World/DustInstancer/Prototypes/Speck")
            _make_grid_mesh(stage, "/World/DustInstancer/Prototypes/Speck/Mesh", 28, 28, scale=0.2)

            n_pi = 1500
            positions = [Gf.Vec3f((i % 50) * 0.4 - 10.0, 0.5, (i // 50) * 0.4 - 6.0) for i in range(n_pi)]
            pi.GetPrototypesRel().SetTargets([proto_xform.GetPath()])
            pi.GetProtoIndicesAttr().Set([0] * n_pi)
            pi.GetPositionsAttr().Set(positions)

            # 2) 20 Native USD instances referencing native_prop.usda (20 * 28,800 = 576k tris)
            for i in range(20):
                inst_xf = UsdGeom.Xform.Define(stage, f"/World/NativeProps/Inst_{i:02d}")
                inst_xf.GetPrim().GetReferences().AddReference(prop_path)
                inst_xf.GetPrim().SetInstanceable(True)
                inst_xf.AddTranslateOp().Set(Gf.Vec3d((i % 5) * 3.0 - 6.0, 0.0, (i // 5) * 3.0 - 6.0))

            # 3) 1x Hero mesh (~100k tris)
            _make_grid_mesh(stage, "/World/HeroMesh", 224, 224, scale=4.0)  # 100,352 tris
            stage.Save()

            with openusd_stage_cache_id(stage) as sid:
                res = _NATIVE.usd_extract_stage_meshes(
                    int(sid), 0.0, [], [], True, 0, False, True,
                    True, 8_000_000, 25_000, 750_000,
                )

            st = res["stats"]
            self.assertEqual(st["point_instancer_instances"], n_pi)
            self.assertTrue(st["lod_applied"])
            speck_proto = res["meshes"]["/World/DustInstancer/Prototypes/Speck/Mesh"]["proto"]
            self.assertTrue(speck_proto["lod_applied"], "PointInstancer speck prototype must be decimated")
            self.assertLess(speck_proto["final_tris"], 400)
            self.assertLessEqual(st["lod_instanced_tris"], 800_000)

            renderer = UsdStageGLRenderer()
            try:
                renderer.auto_lod_enabled = True
                renderer.auto_lod_poly_budget = 8_000_000
                renderer.auto_lod_instanced_budget = 750_000
                renderer.rebuild_from_stage(stage, 0.0)

                total_rendered_tris = sum(int(b.face_count) * int(getattr(b, "instance_count", 1)) for b in renderer.batches)
                print(
                    f"[Minifázis A Test] C++ raw={st['raw_total_tris']:,} -> lod_inst={st['lod_instanced_tris']:,} | "
                    f"speck={speck_proto['orig_tris']}->{speck_proto['final_tris']} | renderer total_tris={total_rendered_tris:,}"
                )
                self.assertLessEqual(total_rendered_tris, 850_000)

                # Smoke render in headless GL 4.5
                fbo = GL.glGenFramebuffers(1)
                color_tex = GL.glGenTextures(1)
                depth_rbo = GL.glGenRenderbuffers(1)
                GL.glBindTexture(GL.GL_TEXTURE_2D, color_tex)
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, 320, 180, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
                GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, depth_rbo)
                GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, 320, 180)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, color_tex, 0)
                GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, depth_rbo)

                eye = Gf.Vec3d(0, 8, 18)
                view = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 1, 0))
                fr = Gf.Frustum()
                fr.SetPerspective(45.0, 320.0 / 180.0, 0.1, 500.0)
                renderer.render(view, fr.ComputeProjectionMatrix(), eye, viewport_width=320, viewport_height=180, default_fbo=int(fbo))
                GL.glFinish()
                self.assertEqual(GL.glGetError(), GL.GL_NO_ERROR)

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                GL.glDeleteFramebuffers(1, [fbo])
                GL.glDeleteTextures([color_tex])
                GL.glDeleteRenderbuffers(1, [depth_rbo])
            finally:
                renderer.clear()


if __name__ == "__main__":
    unittest.main()
