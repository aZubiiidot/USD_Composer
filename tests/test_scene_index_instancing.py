"""Tests for Milestone 1.1: SceneIndex PrototypePool, PointInstancer and Native Instancing compaction."""

import time
import unittest
from pxr import Usd, UsdGeom, Gf

from usd_composer.renderer.pipeline import UsdStageGLRenderer
from usd_composer.renderer.pathtracer import FlatBVHBuilder


class TestSceneIndexInstancing(unittest.TestCase):
    def test_point_instancer_5000_compacts_to_one_batch_per_prototype(self):
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(st, "/World")
        protos = UsdGeom.Scope.Define(st, "/World/Protos")
        cube = UsdGeom.Cube.Define(st, "/World/Protos/Box")
        cube.CreateSizeAttr(1.0)
        sphere = UsdGeom.Sphere.Define(st, "/World/Protos/Ball")
        sphere.CreateRadiusAttr(0.5)

        pi = UsdGeom.PointInstancer.Define(st, "/World/Forest")
        pi.CreatePrototypesRel().SetTargets([cube.GetPath(), sphere.GetPath()])

        n = 5000
        proto_idx = [i % 2 for i in range(n)]
        positions = [Gf.Vec3f(float(i % 100) * 2.0, 0.0, float(i // 100) * 2.0) for i in range(n)]
        pi.CreateProtoIndicesAttr(proto_idx)
        pi.CreatePositionsAttr(positions)

        r = UsdStageGLRenderer()
        t0 = time.perf_counter()
        r.rebuild_from_stage(st, 0.0)
        ms = (time.perf_counter() - t0) * 1000.0

        # Prototypes live outside PointInstancer too (2 prototype batches) + 2 compacted instancer batches = 4 total batches (NOT 5002!)
        inst_batches = [b for b in r.batches if b.instancer_path == "/World/Forest"]
        self.assertEqual(len(inst_batches), 2)
        self.assertEqual(sum(b.instance_count for b in inst_batches), 5000)
        self.assertEqual(inst_batches[0].instance_matrices.shape, (2500, 4, 4))
        self.assertEqual(inst_batches[1].instance_matrices.shape, (2500, 4, 4))
        self.assertLess(ms, 2000.0)

    def test_native_instancing_1000_compacts_and_supports_per_instance_picking_and_rtx(self):
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

        app = QApplication.instance() or QApplication([])

        st = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(st, "/World")
        # Define a non-rendered class prototype inside the stage
        cls = st.CreateClassPrim("/_AssetClass")
        c = UsdGeom.Cube.Define(st, "/_AssetClass/Mesh")
        c.CreateSizeAttr(1.8)
        for i in range(1000):
            xp = UsdGeom.Xform.Define(st, f"/World/Inst_{i}")
            xp.GetPrim().GetReferences().AddInternalReference("/_AssetClass")
            xp.GetPrim().SetInstanceable(True)
            xp.AddTranslateOp().Set(Gf.Vec3d(float(i * 4), 0.0, 0.0))

        vp = GLViewportWidget()
        vp.resize(320, 240)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.renderer.subdiv_level = 0
            vp.renderer.rebuild_from_stage(st, 0.0)

            self.assertEqual(len(vp.renderer._scene_index.prototypes), 1)
            inst_batches = [b for b in vp.renderer.batches if b.instance_matrices is not None]
            self.assertEqual(len(inst_batches), 1)
            self.assertEqual(inst_batches[0].instance_count, 1000)
            self.assertEqual(len(inst_batches[0].instance_prim_paths), 1000)

            prims, verts, faces = vp.renderer.get_visible_stats()
            self.assertEqual(prims, 1000)
            self.assertEqual(faces, 1000 * 6)

            # Frame Inst_0 and pick center -> must return /World/Inst_0
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 4.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 0.0
            vp.repaint()
            app.processEvents()
            vp.makeCurrent()
            dpr = vp.devicePixelRatioF()
            pw, ph = int(320 * dpr), int(240 * dpr)
            vm = vp.camera.get_view_matrix()
            pm = vp.camera.get_projection_matrix(320.0 / 240.0)
            picked0 = vp.renderer.pick_prim_at_pixel(pw // 2, ph // 2, vm, pm, pw, ph)
            self.assertEqual(picked0, "/World/Inst_0")

            # Frame Inst_1 (at x=4.0) and pick center -> must return /World/Inst_1
            vp.camera.target = Gf.Vec3d(4.0, 0.0, 0.0)
            vp.repaint()
            app.processEvents()
            vp.makeCurrent()
            vm1 = vp.camera.get_view_matrix()
            picked1 = vp.renderer.pick_prim_at_pixel(pw // 2, ph // 2, vm1, pm, pw, ph)
            self.assertEqual(picked1, "/World/Inst_1")

            # FlatBVHBuilder still expands cleanly until TLAS/BLAS phase 2.1
            _, _, _, _, _, _, n_tris, _, _, _ = FlatBVHBuilder.build(
                vp.renderer.batches, {"default"}, include_uvs=True
            )
            self.assertGreaterEqual(n_tris, 1000 * 6)
        finally:
            vp.cleanup_gl()
            vp.close()

    def test_gpu_frustum_culler_and_indirect_draw_filters_offscreen_instances(self):
        import ctypes
        import numpy as np
        from OpenGL import GL
        from PySide6.QtWidgets import QApplication
        from usd_composer.ui.viewport.viewport_widget import GLViewportWidget
        from usd_composer.renderer.math_culling import extract_frustum_planes

        app = QApplication.instance() or QApplication([])
        st = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(st, "/World/Box")
        cube.CreateSizeAttr(1.0)
        pi = UsdGeom.PointInstancer.Define(st, "/World/Grid")
        pi.CreatePrototypesRel().SetTargets([cube.GetPath()])
        # Half near origin (visible), half far behind/sideways (offscreen)
        positions = [
            Gf.Vec3f(float((i % 50) * 2 - 50), 0.0, float((i // 50) * 2 - 50))
            if i < 5000
            else Gf.Vec3f(0.0, 0.0, 5000.0 + float(i))
            for i in range(10000)
        ]
        pi.CreateProtoIndicesAttr([0] * 10000)
        pi.CreatePositionsAttr(positions)

        vp = GLViewportWidget()
        vp.resize(320, 240)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
            vp.camera.distance = 25.0
            vp.camera.yaw = 0.0
            vp.camera.pitch = 20.0
            vp.repaint()
            app.processEvents()

            inst_batch = next(b for b in vp.renderer.batches if b.instancer_path == "/World/Grid")
            self.assertEqual(inst_batch.instance_count, 10000)

            vp.makeCurrent()
            if vp.renderer._gl_culler.ensure_compiled():
                planes = extract_frustum_planes(
                    vp.camera.get_view_matrix(),
                    vp.camera.get_projection_matrix(320.0 / 240.0),
                )
                res = vp.renderer._gl_culler.cull_and_prepare(
                    inst_batch, inst_batch.gpu_buffers.vertex_count, planes
                )
                self.assertIsNotNone(res)
                _, cmd_buf = res
                cmd_out = np.zeros(4, dtype=np.uint32)
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, cmd_buf)
                GL.glGetBufferSubData(
                    GL.GL_SHADER_STORAGE_BUFFER, 0, cmd_out.nbytes, ctypes.c_void_p(cmd_out.ctypes.data)
                )
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
                culled_count = int(cmd_out[1])
                self.assertGreater(culled_count, 0)
                self.assertLess(culled_count, 6000)
        finally:
            vp.cleanup_gl()
            vp.close()

    def test_two_level_bvh_instancing_10000_compacts_tris_and_renders_both_backends(self):
        import numpy as np
        from OpenGL import GL
        from pxr import UsdLux
        from PySide6.QtWidgets import QApplication
        from usd_composer.renderer.tlas_builder import TwoLevelBVHBuilder, PrototypeBLASCache
        from usd_composer.ui.viewport.hydra_viewport import HydraViewport

        app = QApplication.instance() or QApplication([])
        stage = Usd.Stage.CreateInMemory()

        proto_cube = UsdGeom.Cube.Define(stage, "/World/Instancer/Prototypes/Cube")
        proto_cube.CreateSizeAttr(1.0)
        instancer = UsdGeom.PointInstancer.Define(stage, "/World/Instancer")
        instancer.CreatePrototypesRel().SetTargets([proto_cube.GetPath()])

        n = 10000
        grid = 100
        xs = (np.arange(n, dtype=np.float32) % grid - grid * 0.5) * 0.1
        zs = (np.arange(n, dtype=np.float32) // grid - grid * 0.5) * 0.1
        positions = [Gf.Vec3f(float(x), 0.0, float(z)) for x, z in zip(xs, zs)]
        orientations = [Gf.Quath(0.9238795, 0.0, 0.3826834, 0.0) if (i % 2 == 0) else Gf.Quath(1.0, 0.0, 0.0, 0.0) for i in range(n)]
        scales = [Gf.Vec3f(0.08, 0.08, 0.08)] * n
        instancer.CreateProtoIndicesAttr([0] * n)
        instancer.CreatePositionsAttr(positions)
        instancer.CreateOrientationsAttr(orientations)
        instancer.CreateScalesAttr(scales)

        light = UsdLux.DistantLight.Define(stage, "/World/Sun")
        light.CreateIntensityAttr(5.0)
        UsdGeom.XformCommonAPI(light).SetRotate(Gf.Vec3f(-45.0, 35.0, 0.0))

        # 1. Populate batches via HydraViewport and verify TwoLevelBVHBuilder + PrototypeBLASCache
        vp = HydraViewport()
        vp.resize(160, 120)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(stage)
            cache = PrototypeBLASCache()
            res1 = TwoLevelBVHBuilder.build(
                FlatBVHBuilder,
                vp.renderer.batches,
                vp.renderer.active_purposes,
                exclude_proxy=True,
                blas_cache=cache,
            )
            bvh_all, v4_all, _, _, _, _, cur_tri_off, _, _, _, inst_arr = res1
            # Prototype cube has 12 triangles; 10,000 instances must NOT expand triangles!
            self.assertEqual(cur_tri_off, 12)
            self.assertEqual(v4_all.shape[0], 12 * 3)
            self.assertEqual(inst_arr.shape, (n * 10, 4))
            self.assertGreater(bvh_all.shape[0], 0)

            t0 = time.perf_counter()
            res2 = TwoLevelBVHBuilder.build(
                FlatBVHBuilder,
                vp.renderer.batches,
                vp.renderer.active_purposes,
                exclude_proxy=True,
                blas_cache=cache,
            )
            t_cached_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(res2[6], 12)
            self.assertEqual(res2[10].shape, (n * 10, 4))
            # Cache hit should rebuild TLAS+pack in well under 500 ms
            self.assertLess(t_cached_ms, 500.0)

            # 2. Render in HydraViewport RTX mode across Fragment (TBO) and Compute (SSBO)
            vp.set_render_engine("RTX")
            pt = vp.pathtracer
            pt.prefer_optix = False
            pt.rtx_enable_denoiser = False
            pt.rtx_samples_per_frame = 2

            for use_compute in (False, True):
                pt.prefer_compute = use_compute
                pt.mark_scene_dirty()
                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()

                self.assertTrue(pt._use_tlas)
                self.assertEqual(pt._num_tris, 12)
                self.assertGreater(pt.sample_count, 0)

                latest_idx = 1 - pt._ping_idx
                rt_w, rt_h = pt.last_rt_width, pt.last_rt_height
                GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_albedo[latest_idx])
                alb_raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, pt._tex_accum[latest_idx])
                acc_raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                vp.doneCurrent()

                alb = np.frombuffer(alb_raw, dtype=np.float32).reshape(rt_h, rt_w, 4)
                acc = np.frombuffer(acc_raw, dtype=np.float32).reshape(rt_h, rt_w, 4)
                hit_pixels = int((alb[..., 3] > 0.8).sum())
                self.assertGreater(hit_pixels, 100, f"Too few TLAS hits for compute={use_compute}")
                self.assertGreater(float(acc[..., :3].mean()), 0.01, f"Black render for compute={use_compute}")
        finally:
            vp.close()

    def test_instanceable_and_pointinstancer_preserve_subprim_purpose(self):
        from pxr import Usd, UsdGeom
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        st = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(st, "/World")

        # Prototype asset containing explicit render and proxy sub-prims
        cls = st.CreateClassPrim("/_AssetWithProxy")
        render_cube = UsdGeom.Cube.Define(st, "/_AssetWithProxy/RenderGeo")
        render_cube.GetPurposeAttr().Set(UsdGeom.Tokens.render)
        proxy_sphere = UsdGeom.Sphere.Define(st, "/_AssetWithProxy/ProxyGeo")
        proxy_sphere.GetPurposeAttr().Set(UsdGeom.Tokens.proxy)

        # Two standard instanceable prims (inherited purpose='default' on instance root)
        for i in range(2):
            xp = UsdGeom.Xform.Define(st, f"/World/Inst_{i}")
            xp.GetPrim().GetReferences().AddInternalReference("/_AssetWithProxy")
            xp.GetPrim().SetInstanceable(True)

        # Third instanceable prim with VisibilityAPI hiding proxy purpose specifically
        xp_hide = UsdGeom.Xform.Define(st, "/World/Inst_HiddenProxy")
        xp_hide.GetPrim().GetReferences().AddInternalReference("/_AssetWithProxy")
        xp_hide.GetPrim().SetInstanceable(True)
        vis_api = UsdGeom.VisibilityAPI.Apply(xp_hide.GetPrim())
        vis_api.GetPurposeVisibilityAttr(UsdGeom.Tokens.proxy).Set(UsdGeom.Tokens.invisible)

        # PointInstancer referencing a child prototype under /World/Scatter/Prototypes with render + proxy children
        pi = UsdGeom.PointInstancer.Define(st, "/World/Scatter")
        UsdGeom.Scope.Define(st, "/World/Scatter/Prototypes")
        pi_proto = UsdGeom.Xform.Define(st, "/World/Scatter/Prototypes/Item")
        pi_ren = UsdGeom.Cube.Define(st, "/World/Scatter/Prototypes/Item/RenderMesh")
        pi_ren.GetPurposeAttr().Set(UsdGeom.Tokens.render)
        pi_prx = UsdGeom.Cube.Define(st, "/World/Scatter/Prototypes/Item/ProxyMesh")
        pi_prx.GetPurposeAttr().Set(UsdGeom.Tokens.proxy)

        pi.CreatePrototypesRel().SetTargets([pi_proto.GetPath()])
        pi.CreateProtoIndicesAttr().Set([0, 0])
        pi.CreatePositionsAttr().Set([(0, 0, 0), (5, 0, 0)])

        r = UsdStageGLRenderer()
        r.rebuild_from_stage(st, 0.0)

        native_batches = [b for b in r.batches if b.instancer_path is None]
        native_render = [b for b in native_batches if b.purpose == "render"]
        native_proxy = [b for b in native_batches if b.purpose == "proxy"]
        native_default = [b for b in native_batches if b.purpose == "default"]
        self.assertEqual(native_default, [], "Instanceable sub-prims with render/proxy must never collapse to default")
        self.assertEqual(sum(b.instance_count for b in native_render), 3)
        # Only Inst_0 and Inst_1 have visible proxy (Inst_HiddenProxy hides proxy via VisibilityAPI)
        self.assertEqual(sum(b.instance_count for b in native_proxy), 2)

        pi_batches = [b for b in r.batches if b.instancer_path == "/World/Scatter"]
        self.assertEqual(sorted(b.purpose for b in pi_batches), ["proxy", "render"])

        # With default active_purposes={"default", "render"}, visible face count excludes ALL proxy meshes
        r.set_active_purposes({"default", "render"})
        _, _, render_faces = r.get_visible_stats()
        r.set_active_purposes({"proxy"})
        _, _, proxy_faces = r.get_visible_stats()
        # Render = 3 native cubes (18) + 2 PI cubes (12) = 30 faces; Proxy = 2 native spheres + 2 PI cubes > 0
        self.assertEqual(render_faces, 30)
        self.assertGreater(proxy_faces, 12)


if __name__ == "__main__":
    unittest.main()
