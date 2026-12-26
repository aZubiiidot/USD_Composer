"""Phase 1-3 verification tests for MaterialX displacement parity, normals, boundary subdiv, and adaptive tessellation."""

import os
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade, Sdf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from usd_composer.renderer.prim_extractors import MaterialResolver, GprimBatchExtractor


class TestMaterialXDisplacementParity(unittest.TestCase):
    def setUp(self):
        MaterialResolver._disp_image_cache.clear()

    def test_full_4k_resolution_preserved_on_mine_cart(self):
        """Phase 1: 4K displacement textures must NOT be point-subsampled down to 2K."""
        tex = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "assets",
                "Mine_Cart",
                "textures",
                "Mine_Cart_ujzhahdfa_High_4K_Displacement.srgb_tx.jpg",
            )
        )
        if not os.path.exists(tex):
            self.skipTest("Mine_Cart asset not present")
        arr = MaterialResolver._load_displacement_array(tex, channel=0, decode_srgb=False)
        self.assertIsNotNone(arr)
        self.assertEqual(arr.shape, (4096, 4096))

        # Verify evaluate_displacement matches exact 4K formula within < 1e-5 m
        usd_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "Mine_Cart", "Mine_Cart.usda"))
        stage = Usd.Stage.Open(usd_path)
        prim = stage.GetPrimAtPath("/Mine_Cart/geo/render/Mine_Cart/Mine_Cart_high")
        tc = Usd.TimeCode(0.0)
        uvs = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").ComputeFlattened(tc), dtype=np.float32)

        mat_res = MaterialResolver({})
        out = mat_res.evaluate_displacement(prim, tc, stage, uvs)
        self.assertIsNotNone(out)

        # Compare directly against manual 4K bilinear evaluation of the MaterialX graph
        u_px = np.mod(uvs[:, 0], 1.0) * 4095.0
        v_px = (1.0 - np.mod(uvs[:, 1], 1.0)) * 4095.0
        x0 = np.clip(np.floor(u_px).astype(np.int32), 0, 4095)
        y0 = np.clip(np.floor(v_px).astype(np.int32), 0, 4095)
        x1 = (x0 + 1) % 4096
        y1 = (y0 + 1) % 4096
        fx = (u_px - x0).astype(np.float32)
        fy = (v_px - y0).astype(np.float32)
        raw_r = (arr[y0, x0] * (1.0 - fx) + arr[y0, x1] * fx) * (1.0 - fy) + (
            arr[y1, x0] * (1.0 - fx) + arr[y1, x1] * fx
        ) * fy
        p = np.power(np.maximum(raw_r, 0.0), 2.2)
        enc = np.where(p > 0.0031308, 1.055 * np.power(np.maximum(p, 0.0), 0.41666) - 0.055, 12.92 * p)
        rem = (enc - 0.055241913) / (0.9574316 - 0.055241913)
        expected = np.clip(rem - 0.779069, 0.0, 1.0) * 7.39117 / 100.0
        self.assertLess(float(np.max(np.abs(out - expected))), 1e-5)

    def test_colorspace_srgb_vs_raw_and_nodedef_defaults(self):
        """Phase 1: ND_image honors colorSpace, uaddressmode='clamp'/'constant', and ND_range_float doclamp=False."""
        with tempfile.TemporaryDirectory() as tmp:
            tex_path = os.path.join(tmp, "grad.png")
            # Left column = 0, right column = 128 (~0.502 raw, ~0.216 linear sRGB)
            img_arr = np.tile(np.array([[0, 128]], dtype=np.uint8), (2, 1))
            Image.fromarray(img_arr, mode="L").save(tex_path)

            stage = Usd.Stage.CreateInMemory()
            mat = UsdShade.Material.Define(stage, "/M")

            # 1) ND_image_color3 with colorSpace='sRGB' + clamp address mode
            img_srgb = UsdShade.Shader.Define(stage, "/M/ImgSrgb")
            img_srgb.CreateIdAttr("ND_image_color3")
            in_file = img_srgb.CreateInput("file", Sdf.ValueTypeNames.Asset)
            in_file.Set(tex_path)
            in_file.GetAttr().SetColorSpace("sRGB")
            img_srgb.CreateInput("uaddressmode", Sdf.ValueTypeNames.String).Set("clamp")
            img_srgb.CreateInput("vaddressmode", Sdf.ValueTypeNames.String).Set("clamp")

            sep = UsdShade.Shader.Define(stage, "/M/Sep")
            sep.CreateIdAttr("ND_separate3_color3")
            sep.CreateInput("in", Sdf.ValueTypeNames.Color3f).ConnectToSource(img_srgb.ConnectableAPI(), "out")

            rng = UsdShade.Shader.Define(stage, "/M/Range")
            rng.CreateIdAttr("ND_range_float")
            rng.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(sep.ConnectableAPI(), "outr")
            rng.CreateInput("inlow", Sdf.ValueTypeNames.Float).Set(0.0)
            rng.CreateInput("inhigh", Sdf.ValueTypeNames.Float).Set(0.1)  # 0.216 > 0.1 => unclamped ~2.16!
            rng.CreateInput("outlow", Sdf.ValueTypeNames.Float).Set(0.0)
            rng.CreateInput("outhigh", Sdf.ValueTypeNames.Float).Set(0.1)

            disp = UsdShade.Shader.Define(stage, "/M/Disp")
            disp.CreateIdAttr("ND_displacement_float")
            disp.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(rng.ConnectableAPI(), "out")
            mat.CreateDisplacementOutput("mtlx").ConnectToSource(disp.ConnectableAPI(), "out")

            mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 0, 1)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

            res = MaterialResolver({})
            tc = Usd.TimeCode(0.0)
            # Sample clamped u=1.0 and u=1.5 (both clamp to x=1 -> sRGB(128/255)=0.21586)
            uvs = np.array([[0.0, 0.5], [1.0, 0.5], [1.5, 0.5]], dtype=np.float32)
            vals = res.evaluate_displacement(mesh.GetPrim(), tc, stage, uvs)
            self.assertAlmostEqual(float(vals[0]), 0.0, places=4)
            expected_lin = ((128.0 / 255.0 + 0.055) / 1.055) ** 2.4
            self.assertAlmostEqual(float(vals[1]), expected_lin, places=4)
            self.assertAlmostEqual(float(vals[2]), expected_lin, places=4)

            # Now test 'raw' colorSpace on same asset input -> returns 128/255 = 0.50196
            in_file.GetAttr().SetColorSpace("raw")
            vals_raw = res.evaluate_displacement(mesh.GetPrim(), tc, stage, uvs)
            self.assertAlmostEqual(float(vals_raw[1]), 128.0 / 255.0, places=4)

            # Test 'constant' OOB returns default=0.25
            img_srgb.CreateInput("uaddressmode", Sdf.ValueTypeNames.String).Set("constant")
            img_srgb.CreateInput("default", Sdf.ValueTypeNames.Color3f).Set((0.25, 0.0, 0.0))
            vals_oob = res.evaluate_displacement(mesh.GetPrim(), tc, stage, np.array([[1.5, 0.5]], dtype=np.float32))
            self.assertAlmostEqual(float(vals_oob[0]), 0.25, places=4)

    def test_angle_weighted_normals_symmetric_on_unequal_bevel(self):
        """Phase 2: Corner-angle weighted vertex normals remain symmetric regardless of sliver triangulation."""
        # A corner at (0,0,0) meeting one big +Y triangle (split into 3 slivers) vs one +X quad split cleanly
        pts = np.array([
            [0.0, 0.0, 0.0],  # 0: shared edge vertex on bevel
            [1.0, 0.0, 0.0],  # 1
            [0.0, 0.0, 1.0],  # 2: +Y face
            [0.2, 0.0, 1.0],  # 3
            [0.4, 0.0, 1.0],  # 4
            [0.0, -1.0, 0.0], # 5: +X-side -> -Z/-Y? Let's build a 90deg dihedral along X-axis!
            [1.0, -1.0, 0.0], # 6
        ], dtype=np.float32)
        # Dihedral at vertex 0 along +X axis:
        # Top (+Y normal) fan split into 3 narrow 30deg triangles summing to 90deg total at vertex 0
        # Side (+Z normal) single 90deg triangle at vertex 0 (wait: (0,0,0),(0,-1,0),(1,0,0) has +Z cross if rightHanded)
        # Wait: let's make top fan rays from (0,0,0): along (1,0,0), (0.866,0,0.5), (0.5,0,0.866), (0,0,1)
        pts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8660254, 0.0, 0.5],
            [0.5, 0.0, 0.8660254],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ], dtype=np.float32)
        # Right-handed triangles at vertex 0:
        # 3 top triangles (normal +Y = (0,1,0)), angles 30+30+30 = 90 deg total
        # 1 side triangle (0, 5, 1) -> e01=(0,-1,0), e02=(1,0,0), cross=(0,0,1) (+Z), angle 90 deg
        tris = np.array([
            0, 2, 1,
            0, 3, 2,
            0, 4, 3,
            0, 5, 1,
        ], dtype=np.int32)
        _fn, _flat, vn = GprimBatchExtractor._compute_tri_and_angle_normals(pts, tris, is_left_handed=False)
        # Symmetry: +Y has total angle pi/2, +Z has total angle pi/2 -> vertex 0 normal MUST be exact 45deg (0, 0.7071, 0.7071)!
        # (Unweighted corner sum would give 3:1 bias!)
        self.assertAlmostEqual(float(vn[0, 1]), float(vn[0, 2]), places=4)
        self.assertAlmostEqual(float(vn[0, 1]), 1.0 / np.sqrt(2.0), places=4)

    def test_boundary_preserving_subdiv_and_mixed_poly(self):
        """Phase 2: edgeAndCorner boundary rule preserves square corners & allows mixed [3,4] subdiv + authored normals."""
        # 1) Quad boundary preservation (Loop-subdivided triangulated square keeps corners pinned)
        pts_sq = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        tris_sq = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        new_pts, new_tris, _ = GprimBatchExtractor._subdivide_tris_step(
            pts_sq, tris_sq, None, smooth_loop=True, interpolate_boundary="edgeAndCorner"
        )
        # Check outer corners remain at +-1 (not shrunk inward!)
        self.assertAlmostEqual(float(np.min(new_pts[:, 0])), -1.0, places=5)
        self.assertAlmostEqual(float(np.max(new_pts[:, 0])), 1.0, places=5)
        self.assertAlmostEqual(float(np.min(new_pts[:, 2])), -1.0, places=5)
        self.assertAlmostEqual(float(np.max(new_pts[:, 2])), 1.0, places=5)

        # 2) Mixed [3, 4] mesh subdivides cleanly when subdiv_level=1 AND authored faceVarying normals preserved when subdiv=0 & no disp
        stage = Usd.Stage.CreateInMemory()
        m = UsdGeom.Mesh.Define(stage, "/Mixed")
        m.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (2, 0, 0)])
        m.CreateFaceVertexCountsAttr([4, 3])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 2])
        m.CreateSubdivisionSchemeAttr("catmullClark")
        m.CreateNormalsAttr([(0, 1, 0)] * 4 + [(0, 0.6, 0.8)] * 3)
        m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

        tc = Usd.TimeCode(0.0)
        xc = UsdGeom.XformCache(tc)
        bc = UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_])

        ext0 = GprimBatchExtractor(MaterialResolver({}), {}, subdiv_level=0, enable_displacement=False)
        b0 = ext0._extract_gprim_batch(m.GetPrim(), tc, xc, bc, stage, "default")
        self.assertEqual(b0.face_count, 2)
        # Triangles come first in fast mixed-[3,4] bucketed triangulation -> authored normal (0, 0.6, 0.8)
        self.assertAlmostEqual(float(b0.smooth_normals[0, 2]), 0.8, places=4)
        self.assertAlmostEqual(float(b0.smooth_normals[-1, 1]), 1.0, places=4)

        ext1 = GprimBatchExtractor(MaterialResolver({}), {}, subdiv_level=1, enable_displacement=False)
        b1 = ext1._extract_gprim_batch(m.GetPrim(), tc, xc, bc, stage, "default")
        # True OpenSubdiv-style Catmull-Clark on mixed [4, 3]: 1 quad -> 4 quads, + 1 tri -> 3 quads = 7 pure quads (14 tris)!
        self.assertEqual(b1.face_count, 7)
        self.assertEqual(len(b1.vertices), 42)
        self.assertEqual(len(b1.wire_vertices), 56)  # 7 quads * 4 edges * 2 endpoints (no diagonals)
        self.assertEqual(np.isnan(b1.vertices).sum(), 0)

        # Trash_Bag (pure triangles, subdiv=catmullClark): Subdiv level 2 turns 11,212 tris into 134,544 smooth pure quads
        tb_usd = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "Trash_Bag", "Trash_Bag.usda"))
        if os.path.exists(tb_usd):
            tbs = Usd.Stage.Open(tb_usd)
            tbp = tbs.GetPrimAtPath("/Trash_Bag/geo/render/Trash_Bag/Trash_Bag_high")
            if tbp:
                tb2 = GprimBatchExtractor(
                    MaterialResolver({}), {}, subdiv_level=2, enable_displacement=True, adaptive_displacement=True
                )._extract_gprim_batch(
                    tbp, tc, UsdGeom.XformCache(tc), UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.render, UsdGeom.Tokens.default_]), tbs, "render"
                )
                self.assertEqual(tb2.face_count, 11212 * 12)
                self.assertEqual(len(tb2.vertices), 11212 * 12 * 6)
                self.assertEqual(len(tb2.wire_vertices), 11212 * 12 * 8)
                self.assertEqual(np.isnan(tb2.vertices).sum(), 0)

        # 3) Real asset Bigleaf_Hydrangea mixed [3,4] mesh subdivides cleanly without NaN
        hyd_usd = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "Bigleaf_Hydrangea", "Bigleaf_Hydrangea.usda"))
        if os.path.exists(hyd_usd):
            hs = Usd.Stage.Open(hyd_usd)
            for hp in hs.Traverse():
                if hp.IsA(UsdGeom.Mesh) and str(UsdGeom.Imageable(hp).ComputePurpose()) in ("default", "render"):
                    hb = GprimBatchExtractor(MaterialResolver({}), {}, subdiv_level=1, enable_displacement=False)._extract_gprim_batch(
                        hp, tc, UsdGeom.XformCache(tc), UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.render, UsdGeom.Tokens.default_]), hs, "render"
                    )
                    self.assertGreater(hb.face_count, 100000)
                    self.assertEqual(np.isnan(hb.vertices).sum(), 0)
                    break

    def test_opengl_and_render_displacement_toggle_and_adaptive_refinement_mine_cart(self):
        """Phase 3: OpenGL applies MaterialX displacement and honors toggle OFF; RTX adds adaptive tessellation."""
        import time
        from usd_composer.renderer.pipeline import UsdStageGLRenderer

        usd_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "Mine_Cart", "Mine_Cart.usda"))
        if not os.path.exists(usd_path):
            self.skipTest("Mine_Cart asset not present")
        stage = Usd.Stage.Open(usd_path)

        # OpenGL with enable_displacement=True & adaptive_displacement=False -> base face count + MaterialX displacement
        r_gl = UsdStageGLRenderer()
        r_gl.set_active_purposes({"default", "render"})
        r_gl.render_engine = "OpenGL"
        r_gl.auto_subdiv_active = False
        r_gl.enable_displacement = True
        r_gl.adaptive_displacement = False
        r_gl.rebuild_from_stage(stage)
        b_gl = next(b for b in r_gl.batches if "Mine_Cart_high" in b.prim_path)
        self.assertEqual(b_gl.face_count, 28108)

        # OpenGL with subdiv_level=0 & adaptive_displacement=True (Option A) -> adaptive tessellation within cap
        r_gl_adapt = UsdStageGLRenderer()
        r_gl_adapt.set_active_purposes({"default", "render"})
        r_gl_adapt.render_engine = "OpenGL"
        r_gl_adapt.auto_subdiv_active = False
        r_gl_adapt.enable_displacement = True
        r_gl_adapt.adaptive_displacement = True
        r_gl_adapt.rebuild_from_stage(stage)
        b_gl_adapt = next(b for b in r_gl_adapt.batches if "Mine_Cart_high" in b.prim_path)
        self.assertGreater(b_gl_adapt.face_count, 28108)
        self.assertLessEqual(b_gl_adapt.face_count, 450000)

        # OpenGL with enable_displacement=False -> toggle turns off displacement cleanly
        r_off = UsdStageGLRenderer()
        r_off.set_active_purposes({"default", "render"})
        r_off.render_engine = "OpenGL"
        r_off.auto_subdiv_active = False
        r_off.enable_displacement = False
        r_off.rebuild_from_stage(stage)
        b_off = next(b for b in r_off.batches if "Mine_Cart_high" in b.prim_path)
        self.assertGreater(float(np.max(np.abs(b_gl.vertices - b_off.vertices))), 1e-3)

        # RTX mode -> adaptive refinement runs cleanly & quickly above base level 1 (112,432) within cap (450,000)
        t0 = time.perf_counter()
        r_rtx = UsdStageGLRenderer()
        r_rtx.set_active_purposes({"default", "render"})
        r_rtx.render_engine = "RTX"
        r_rtx.auto_subdiv_active = True
        r_rtx.enable_displacement = True
        r_rtx.rebuild_from_stage(stage)
        dt = time.perf_counter() - t0
        b_rtx = next(b for b in r_rtx.batches if "Mine_Cart_high" in b.prim_path)
        self.assertGreater(b_rtx.face_count, 112432)
        self.assertLessEqual(b_rtx.face_count, 450000)
        self.assertEqual(np.isnan(b_rtx.vertices).sum(), 0)
        self.assertLess(dt, 5.0)

    def test_adaptive_split_watertight_no_t_junctions(self):
        """Phase 3: Mixed 0/1/2/3-edge Red-Green split produces a 100% watertight manifold with zero cracks."""
        # Build a 4x4 grid (16 quads -> 32 tris) and mark ONLY center triangles for refinement
        gx, gz = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5), indexing="ij")
        pts = np.column_stack([gx.ravel(), np.zeros(25), gz.ravel()]).astype(np.float32)
        tris = []
        for i in range(4):
            for j in range(4):
                a = i * 5 + j
                b = (i + 1) * 5 + j
                c = (i + 1) * 5 + (j + 1)
                d = i * 5 + (j + 1)
                tris.append([a, b, c])
                tris.append([a, c, d])
        tris_np = np.array(tris, dtype=np.int32)
        fv_uvs = np.zeros((len(tris_np) * 3, 2), dtype=np.float32)

        u_a = np.concatenate([tris_np[:, 0], tris_np[:, 1], tris_np[:, 2]])
        u_b = np.concatenate([tris_np[:, 1], tris_np[:, 2], tris_np[:, 0]])
        e_keys = (np.minimum(u_a, u_b).astype(np.int64) << 32) | np.maximum(u_a, u_b).astype(np.int64)
        uniq_keys, inv_edge = np.unique(e_keys, return_inverse=True)
        first_occ = np.zeros(len(uniq_keys), dtype=np.int32)
        first_occ[inv_edge] = np.arange(len(inv_edge), dtype=np.int32)
        e_pts = (0.5 * (pts[u_a] + pts[u_b]))[first_occ].astype(np.float32)

        # Split an arbitrary subset of interior edges (triggers all 0, 1, 2, 3 edge split cases simultaneously!)
        eu = (uniq_keys >> 32).astype(np.int32)
        ev = (uniq_keys & 0xFFFFFFFF).astype(np.int32)
        split_mask = (eu == 12) | (ev == 12) | (eu == 6)  # forces mixed 1-, 2-, and 3-edge neighbors!

        new_pts, new_tris, _ = GprimBatchExtractor._split_tris_watertight_by_edges(
            pts, tris_np, fv_uvs, split_mask, uniq_keys, inv_edge, e_pts
        )
        # Watertight check: every interior edge must have degree == 2 (ZERO T-junction boundary edges inside!)
        boundary_cnt = 0
        ua2 = np.concatenate([new_tris[:, 0], new_tris[:, 1], new_tris[:, 2]])
        ub2 = np.concatenate([new_tris[:, 1], new_tris[:, 2], new_tris[:, 0]])
        k2 = (np.minimum(ua2, ub2).astype(np.int64) << 32) | np.maximum(ua2, ub2).astype(np.int64)
        u2, c2 = np.unique(k2, return_counts=True)
        # Outer perimeter of 4x4 grid has 16 edges (if unsplit, or +1 per split perimeter edge -> check NO interior edge has count == 1!)
        eu2 = (u2 >> 32).astype(np.int32)
        ev2 = (u2 & 0xFFFFFFFF).astype(np.int32)
        mid_x = 0.5 * (new_pts[eu2, 0] + new_pts[ev2, 0])
        mid_z = 0.5 * (new_pts[eu2, 2] + new_pts[ev2, 2])
        is_interior = (np.abs(mid_x) < 1.99) & (np.abs(mid_z) < 1.99)
        interior_bad = np.sum(is_interior & (c2 != 2))
        self.assertEqual(int(interior_bad), 0)
        self.assertTrue(np.all(c2 <= 2))

    def test_catmull_clark_flat_bevel_zero_uv_distortion_and_seam_split(self):
        """Catmull-Clark face-varying UV smoothing (cornersPlus1) avoids flat bevel texture stretch & preserves seams."""
        xs = [0.0, 0.05, 0.95, 1.0]
        pts = [(x, 0.0, z) for z in xs for x in xs]
        quads = []
        tris = []
        for j in range(3):
            for i in range(3):
                a = j * 4 + i
                quads.extend([a, a + 1, a + 5, a + 4])
                tris.extend([a, a + 1, a + 5, a, a + 5, a + 4])
        uvs = [(x, z) for (x, _, z) in pts]

        st = Usd.Stage.CreateInMemory()
        mq = UsdGeom.Mesh.Define(st, "/FlatBevelQuad")
        mq.CreatePointsAttr(pts)
        mq.CreateFaceVertexCountsAttr([4] * 9)
        mq.CreateFaceVertexIndicesAttr(quads)
        mq.CreateSubdivisionSchemeAttr("catmullClark")
        UsdGeom.PrimvarsAPI(mq.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(uvs)

        mt = UsdGeom.Mesh.Define(st, "/FlatBevelTri")
        mt.CreatePointsAttr(pts)
        mt.CreateFaceVertexCountsAttr([3] * 18)
        mt.CreateFaceVertexIndicesAttr(tris)
        mt.CreateSubdivisionSchemeAttr("catmullClark")
        UsdGeom.PrimvarsAPI(mt.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(uvs)

        # Separated UV islands sharing 3D edge x=1: left island in [0, 0.35], right island in [0.65, 1.0]
        ms = UsdGeom.Mesh.Define(st, "/SeamSplit")
        ms.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (2, 0, 0), (2, 0, 1)])
        ms.CreateFaceVertexCountsAttr([4, 4])
        ms.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 5, 2])
        ms.CreateSubdivisionSchemeAttr("catmullClark")
        fv_seam_uvs = [
            (0.0, 0.0), (0.35, 0.0), (0.35, 1.0), (0.0, 1.0),
            (0.65, 0.0), (1.0, 0.0), (1.0, 1.0), (0.65, 1.0),
        ]
        UsdGeom.PrimvarsAPI(ms.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(fv_seam_uvs)

        tc = Usd.TimeCode(0.0)
        xc = UsdGeom.XformCache(tc)
        bc = UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_])
        ext = GprimBatchExtractor(MaterialResolver({}), {}, subdiv_level=2, enable_displacement=False)

        bq = ext._extract_gprim_batch(mq.GetPrim(), tc, xc, bc, st, "default")
        err_q = np.abs(bq.uvs[:, 0] - bq.vertices[:, 0]) + np.abs(bq.uvs[:, 1] - bq.vertices[:, 2])
        self.assertLess(float(err_q.max()), 1e-5)

        bt = ext._extract_gprim_batch(mt.GetPrim(), tc, xc, bc, st, "default")
        err_t = np.abs(bt.uvs[:, 0] - bt.vertices[:, 0]) + np.abs(bt.uvs[:, 1] - bt.vertices[:, 2])
        self.assertLess(float(err_t.mean()), 0.002)

        bs = ext._extract_gprim_batch(ms.GetPrim(), tc, xc, bc, st, "default")
        # Left island stays <= 0.35, right island stays >= 0.65 (zero bleeding into 0.35..0.65 seam gap!)
        u_vals = bs.uvs[:, 0]
        self.assertEqual(int(np.sum((u_vals > 0.351) & (u_vals < 0.649))), 0)


if __name__ == "__main__":
    unittest.main()
