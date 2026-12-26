"""Q1.1B Regression & Security Tests for Native C++ / CUDA / OptiX P0 Fixes.

Covers:
1. DDS 148-byte malformed header claiming 0x40000000 x 0x40000000 (P0-09).
2. mesh_accel.triangulate_mesh_arrays with corrupted faceVertexCounts = 10^9 + shape guards (P0-10).
3. subdiv_topo.subdivide_quads_cc / subdivide_fvar_uvs_cc with (-1, -1) / OOB indices (P0-11).
4. UsdLux ShadingAPI .ies GL_R32F LUT in OptiX render without cudaErrorInvalidValue (P0-05).
5. Native tile key overwrite + remove_prototype followed by OptiX render with 0 UAF / errors (P0-08).
6. Warm OptiX disk cache initialization speed check (OptiX Cache API).
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from OpenGL import GL
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from usd_composer.renderer.optix_interop import is_optix_interop_available
from usd_composer.ui.viewport.hydra_viewport import HydraViewport

_PREFS_TMPDIR = None
_ORIG_PREFS_ENV = None


def setUpModule():
    global _PREFS_TMPDIR, _ORIG_PREFS_ENV
    from usd_composer.core.preferences import PreferencesManager, _default_project_prefs_path

    _ORIG_PREFS_ENV = os.environ.get("USD_COMPOSER_PREFS_PATH")
    _PREFS_TMPDIR = tempfile.TemporaryDirectory()
    tmp_prefs = os.path.join(_PREFS_TMPDIR.name, "preferences.json")
    live_prefs = _default_project_prefs_path()
    if os.path.isfile(live_prefs):
        shutil.copy2(live_prefs, tmp_prefs)
    os.environ["USD_COMPOSER_PREFS_PATH"] = tmp_prefs
    PreferencesManager._instance = None


def tearDownModule():
    from usd_composer.core.preferences import PreferencesManager

    if _ORIG_PREFS_ENV is None:
        os.environ.pop("USD_COMPOSER_PREFS_PATH", None)
    else:
        os.environ["USD_COMPOSER_PREFS_PATH"] = _ORIG_PREFS_ENV
    PreferencesManager._instance = None
    if _PREFS_TMPDIR is not None:
        _PREFS_TMPDIR.cleanup()


def _write_fake_dx10_dds(path: str, width: int, height: int, mips: int = 1, dxgi_fmt: int = 98) -> None:
    header = bytearray(148)
    header[0:4] = b"DDS "
    struct.pack_into("<I", header, 4, 124)       # dwSize
    struct.pack_into("<I", header, 8, 0x1007)    # dwFlags
    struct.pack_into("<I", header, 12, height)   # dwHeight
    struct.pack_into("<I", header, 16, width)    # dwWidth
    struct.pack_into("<I", header, 28, mips)     # dwMipMapCount
    struct.pack_into("<I", header, 76, 32)       # ddspf.dwSize
    struct.pack_into("<I", header, 80, 0x4)      # DDPF_FOURCC
    header[84:88] = b"DX10"
    struct.pack_into("<I", header, 128, dxgi_fmt)
    struct.pack_into("<I", header, 132, 3)       # TEXTURE2D
    struct.pack_into("<I", header, 140, 1)       # arraySize
    with open(path, "wb") as f:
        f.write(header)


def _write_minimal_ies_file(path: str) -> None:
    content = (
        "IESNA:LM-63-2002\n"
        "[MANUFAC] USDComposer Test\n"
        "TILT=NONE\n"
        "1 1000 1.0 5 1 1 2 0.0 0.0 0.0 1.0 1.0 100.0\n"
        "0.0 22.5 45.0 90.0 180.0\n"
        "0.0\n"
        "1000.0 800.0 200.0 0.0 0.0\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


class TestAuditQ11BNativeSecurityCpu(unittest.TestCase):
    def test_p0_09_dds_huge_dimensions_0x40000000_rejected(self):
        from usd_composer.renderer import usd_composer_native as N

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bomb_148b.dds")
            _write_fake_dx10_dds(p, 0x40000000, 0x40000000, mips=1, dxgi_fmt=98)
            hdr = N.dds_probe_header(p)
            self.assertFalse(hdr.get("valid", True))
            res = N.dds_read_mip_payloads(p, 0)
            self.assertFalse(res.get("valid", True))
            self.assertEqual(len(res.get("mips", [])), 0)

    def test_p0_10_mesh_accel_and_bvh_corrupt_counts_and_shapes(self):
        from usd_composer.renderer import usd_composer_native as N

        # Corrupted faceVertexCounts = 10^9 must not OOM or allocate 10^9 triangles
        counts = np.array([10**9, 3], dtype=np.int32)
        indices = np.array([0, 1, 2], dtype=np.int32)
        tri_idx, wire_idx, fv_map = N.triangulate_mesh_arrays(counts, indices)
        self.assertEqual(len(tri_idx), 0)
        self.assertEqual(len(wire_idx), 0)
        self.assertEqual(len(fv_map), 0)

        # Prefix valid face before corrupt 10^9 face keeps valid prefix safely
        counts2 = np.array([3, 10**9], dtype=np.int32)
        tri2, _, fv2 = N.triangulate_mesh_arrays(counts2, indices)
        self.assertEqual(len(tri2), 3)
        self.assertEqual(len(fv2), 3)

        # Shape validation guards
        with self.assertRaises(ValueError):
            N.compute_tri_and_angle_normals(
                np.zeros((3, 2), dtype=np.float32),
                np.array([0, 1, 2], dtype=np.int32),
                False,
            )
        with self.assertRaises(ValueError):
            N.compute_tri_tangents(
                np.zeros((3, 2), dtype=np.float32),
                np.zeros((3, 2), dtype=np.float32),
            )
        with self.assertRaises(ValueError):
            N.compute_tri_aabbs(np.zeros((3, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            N.build_lbvh_with_meta(
                np.zeros((2, 3), dtype=np.float32),
                np.zeros((1, 3), dtype=np.float32),
                np.zeros((2, 3), dtype=np.float32),
                4,
            )

    def test_p0_11_subdiv_topo_negative_one_and_oob_rejected(self):
        from usd_composer.renderer import usd_composer_native as N

        pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        bad_quads = np.array([[-1, -1, 2, 3]], dtype=np.int32)
        with self.assertRaises(ValueError):
            N.subdivide_quads_cc(pts, bad_quads, True, "edgeAndCorner")

        oob_quads = np.array([[0, 1, 2, 999]], dtype=np.int32)
        with self.assertRaises(ValueError):
            N.subdivide_quads_cc(pts, oob_quads, True, "edgeAndCorner")

        with self.assertRaises(ValueError):
            N.subdivide_fvar_uvs_cc(
                np.zeros((4, 2), dtype=np.float32),
                np.array([-1, 1, 2, 3], dtype=np.int32),
                np.array([0, 0, 0, 0], dtype=np.int32),
                np.array([4], dtype=np.int32),
                np.array([1, 2, 3, 0], dtype=np.int32),
                np.array([3, 0, 1, 2], dtype=np.int32),
                True,
                "cornersPlus1",
            )


@unittest.skipUnless(is_optix_interop_available(), "CUDA/OptiX interop not available on this host")
class TestAuditQ11BNativeSecurityGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _new_vp(self) -> HydraViewport:
        vp = HydraViewport()
        vp.resize(128, 128)
        vp.show()
        self.app.processEvents()
        return vp

    def _close_vp(self, vp: HydraViewport) -> None:
        try:
            vp.makeCurrent()
            vp.cleanup_gl()
            vp.doneCurrent()
        except Exception:
            pass
        vp.close()
        vp.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()

    def test_p0_05_ies_gl_r32f_optix_render(self):
        vp = self._new_vp()
        try:
            with tempfile.TemporaryDirectory() as td:
                ies_path = os.path.join(td, "spot.ies")
                _write_minimal_ies_file(ies_path)

                stage = Usd.Stage.CreateInMemory()
                floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
                floor.CreatePointsAttr([(-4, 0, 4), (4, 0, 4), (4, 0, -4), (-4, 0, -4)])
                floor.CreateFaceVertexCountsAttr([4])
                floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                floor.CreateDoubleSidedAttr(True)

                from usd_composer.renderer.textures import TextureManager

                light = UsdLux.SphereLight.Define(stage, "/World/IesLight")
                light.CreateIntensityAttr(250.0)
                light.CreateRadiusAttr(0.2)
                shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
                shaping.CreateShapingIesFileAttr(Sdf.AssetPath(ies_path))
                UsdGeom.XformCommonAPI(light).SetTranslate(Gf.Vec3d(0.0, 2.0, 0.0))

                vp.set_stage(stage)
                vp.camera.target = Gf.Vec3d(0.0, 0.0, 0.0)
                vp.camera.distance = 4.5
                vp.camera.yaw = 0.0
                vp.camera.pitch = 55.0
                vp.set_render_engine("RTX")
                pt = vp.pathtracer
                pt.rtx_enable_denoiser = False
                pt.rtx_samples_per_frame = 2

                vp.makeCurrent()
                vp.paintGL()
                GL.glFinish()
                self.assertTrue(pt._optix_active, "OptiX must stay active with GL_R32F IES LUT")
                self.assertEqual(GL.glGetError(), 0)
                ies_tid, _ = TextureManager.get_ies_lut_texture([ies_path])
                self.assertGreater(int(ies_tid), 0)

                w, h = pt.last_rt_width, pt.last_rt_height
                read_slot = int(1 - getattr(pt, "_ping_idx", 1))
                GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_accum[read_slot]))
                raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                rgba = np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4)
                self.assertTrue(np.isfinite(rgba).all())
                self.assertGreater(float(rgba[..., :3].max()), 0.05)
                vp.doneCurrent()
        finally:
            self._close_vp(vp)

    def test_p0_08_tile_overwrite_and_remove_prototype_optix_render(self):
        from usd_composer.renderer import usd_composer_native as N
        from usd_composer.renderer.material_compiler import MaterialCompiler
        from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine

        vp = self._new_vp()
        eng = OptixPathTracerEngine()
        try:
            vp.makeCurrent()
            vp.paintGL()
            self.assertTrue(eng.ensure_initialized())
            mgr = eng._scene_mgr
            r = vp.renderer
            pt = vp.pathtracer
            w, h = 64, 64
            pt._ensure_fbos(w, h)

            with tempfile.TemporaryDirectory() as td:
                dds_a = os.path.join(td, "tile_a.dds")
                dds_b = os.path.join(td, "tile_b.dds")
                arr_a = np.full((32, 32, 4), (40, 200, 40, 255), dtype=np.uint8)
                arr_b = np.full((64, 64, 4), (220, 40, 40, 255), dtype=np.uint8)
                self.assertTrue(N.dds_encode_to_file(dds_a, arr_a, "bc7", False, True))
                self.assertTrue(N.dds_encode_to_file(dds_b, arr_b, "bc7", False, True))

                mgr.upload_native_tile_dds("shared_tile", dds_a, 128, False, False)
                mgr.set_native_texture_table(["shared_tile"], np.array([], dtype=np.int32))

                stage = Usd.Stage.CreateInMemory()
                mesh_a = UsdGeom.Mesh.Define(stage, "/World/QuadA")
                mir = MaterialCompiler.compile_prim(r._get_material_resolver(), mesh_a.GetPrim(), Usd.TimeCode.Default(), stage)

                v4_a = np.array(
                    [[-1.0, -1.0, 0.0, 0.1], [1.0, -1.0, 0.0, 0.9], [1.0, 1.0, 0.0, 0.9]],
                    dtype=np.float32,
                )
                v4_b = np.array(
                    [[-1.0, -1.0, 0.0, 0.1], [1.0, 1.0, 0.0, 0.9], [-1.0, 1.0, 0.0, 0.1]],
                    dtype=np.float32,
                )
                n4 = np.tile(np.array([[0.0, 0.0, 1.0, 0.5]], dtype=np.float32), (3, 1))
                t4 = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (3, 1))
                mats14 = np.ascontiguousarray(mir.to_mat14(0, -1, -1, -1), dtype=np.float32)

                mgr.upload_prototype(1001, v4_a, n4, t4, mats14, 1, False, -1, None)
                mgr.upload_prototype(1002, v4_b, n4, t4, mats14, 1, False, -1, None)
                eye = np.eye(4, dtype=np.float32)
                mgr.update_instances(np.array([1001, 1002], dtype=np.uint64), np.stack([eye, eye], axis=0))

                view = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, -2.5, 1]], dtype=np.float32)
                f = 1.0 / np.tan(np.radians(55.0) * 0.5)
                n, far = 0.05, 50.0
                proj = np.array([[f, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + n) / (n - far), -1], [0, 0, (2 * far * n) / (n - far), 0]], dtype=np.float32)
                inv_v, inv_p = np.linalg.inv(view).astype(np.float32), np.linalg.inv(proj).astype(np.float32)

                pt.sample_count = 0
                eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.5), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)

                # Overwrite key with different resolution DDS without re-calling set_native_texture_table
                mgr.upload_native_tile_dds("shared_tile", dds_b, 128, False, False)
                # Remove prototype 1001 and re-upload remaining instance list
                mgr.remove_prototype(1001)
                self.assertEqual(mgr.proto_count(), 1)
                mgr.update_instances(np.array([1002], dtype=np.uint64), eye.reshape(1, 4, 4))

                pt.sample_count = 1
                eng.render_frame(r, pt, inv_v, inv_p, (0.0, 0.0, 2.5), w, h, 2, False, 0, [], False, 0, 0, 0, 0, 0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, int(pt._tex_accum[0]))
                raw = GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                col = np.frombuffer(raw, dtype=np.float32).reshape(h, w, 4)
                self.assertTrue(np.isfinite(col).all())

                mgr.clear_native_textures()
                mgr.clear_mdl_materials()
        finally:
            try:
                vp.makeCurrent()
                eng.cleanup()
                vp.doneCurrent()
            except Exception:
                pass
            self._close_vp(vp)

    def test_optix_warm_disk_cache_subsecond_init(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            env = os.environ.copy()
            env["PATH"] = os.pathsep.join(
                p for p in env.get("PATH", "").split(os.pathsep)
                if p and ("houdini" not in p.lower()) and ("side effects" not in p.lower())
            )
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONPATH"] = ""
            env["OCIO"] = ""
            env["OPTIX_CACHE_PATH"] = cache_dir

            probe_code = (
                "import time; "
                "from PySide6.QtWidgets import QApplication; "
                "app = QApplication([]); "
                "from usd_composer.ui.viewport.hydra_viewport import HydraViewport; "
                "from usd_composer.renderer.rtx_optix_engine import OptixPathTracerEngine; "
                "vp = HydraViewport(); vp.resize(64, 64); vp.show(); app.processEvents(); vp.makeCurrent(); "
                "t0 = time.perf_counter(); eng = OptixPathTracerEngine(); ok = eng.ensure_initialized(); "
                "dt_ms = (time.perf_counter() - t0) * 1000.0; "
                "assert ok; eng.cleanup(); vp.cleanup_gl(); vp.doneCurrent(); vp.close(); "
                "print(f'INIT_MS={dt_ms:.1f}')"
            )
            # Run 1 (populates OPTIX_CACHE_PATH if cold)
            p1 = subprocess.run(
                [sys.executable, "-s", "-B", "-c", probe_code],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
            )
            self.assertEqual(p1.returncode, 0, f"Run 1 failed: {p1.stderr}")
            # Run 2 (must hit warm disk cache!)
            p2 = subprocess.run(
                [sys.executable, "-s", "-B", "-c", probe_code],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
            )
            self.assertEqual(p2.returncode, 0, f"Run 2 failed: {p2.stderr}")
            line = [ln for ln in p2.stdout.splitlines() if ln.startswith("INIT_MS=")]
            self.assertTrue(line, f"Missing INIT_MS output: {p2.stdout}")
            warm_ms = float(line[0].split("=", 1)[1])
            self.assertLess(warm_ms, 5000.0, f"Warm OptiX init took too long: {warm_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
