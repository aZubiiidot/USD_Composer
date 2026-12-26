"""Reproducible 2027 Subsystem Benchmark Suite for USD Composer.

Runs strictly on synthetic tempfile USD scenes and the repo's own assets/HumanFemale
(NEVER touches external proprietary scenes or out-of-repo assets!).

Measures:
  1. Startup & Init: Python + pxr import, MdlSdkContext init, MaterialX C++ stdlib load, GLViewportWidget cold 1st frame.
  2. Geometry & USD: C++ usd_fast_extract vs Python (HumanFemale 89 skinned meshes, synthetic 100k/1M/2M tri,
     O(1) GetPropertyStack dedup, Auto-LOD decimation, Displacement + adaptive tessellation).
  3. OpenGL 4.5 (1920x1080): High vs Draft frame time (ms/FPS), GPU (GL_TIME_ELAPSED) + CPU pass breakdown,
     10 / 50 / 150 UsdLux light scaling.
  4. OptiX 9.1 RTX (1920x1080): 1 spp ReSTIR ON/OFF, CUDA SVGF vs CUDA OIDN, 10 / 50 / 150 lights,
     MaterialXGenMdl cold compile vs arg_block live update (ms), OpenGL MtlxGBufferShader live uniform (ms),
     live Displacement scrub (ms).
  5. Textures & Memory: Sidecar .dds (bc7enc_rdo BC4/BC5/BC7 cold bake vs fseek warm load at 512/1024/2048px),
     peak RAM and VRAM Exclusive residency (OpenGL -> RTX -> OpenGL release, 0-leak verification).

Usage (isolated PowerShell):
  .\\runtime\\python\\python.exe -s -B -X faulthandler tests/benchmark_suite.py [--out report.json]
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _get_process_ram_mb() -> Tuple[float, float]:
    """Returns (working_set_mb, peak_working_set_mb) on Windows via psapi."""
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    hproc = k32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024.0 * 1024.0), pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    return 0.0, 0.0


def _isolated_env() -> Dict[str, str]:
    env = os.environ.copy()
    parts = [p for p in env.get("PATH", "").split(";") if p and not re.search(r"Houdini|Side Effects", p, re.I)]
    env["PATH"] = ";".join(parts)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env["OCIO"] = ""
    return env


def bench_1_startup_and_init() -> Dict[str, Any]:
    """Cold subprocess timings for Python+pxr, MdlSdkContext, MaterialX stdlib, and GLViewportWidget 1st frame."""
    py_exe = sys.executable
    env = _isolated_env()

    def _run_probe(code: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [py_exe, "-s", "-B", "-X", "faulthandler", "-c", code],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("JSON:"):
                d = json.loads(line[5:])
                d["subprocess_wall_ms"] = round(wall_ms, 2)
                return d
        return {"error": proc.stderr[-400:], "rc": proc.returncode, "subprocess_wall_ms": round(wall_ms, 2)}

    # 1a. Cold Python + pxr import
    r_pxr = _run_probe(
        "import json, time; t0=time.perf_counter(); from pxr import Usd, UsdGeom, UsdShade, UsdLux, UsdSkel; "
        "t1=time.perf_counter(); print('JSON:'+json.dumps({'pxr_import_ms': round((t1-t0)*1000, 2), 'usd_version': list(Usd.GetVersion())}))"
    )
    # 1b. Cold MdlSdkContext + MaterialX stdlib load
    r_sdk = _run_probe(
        "import json, time; "
        "t0=time.perf_counter(); import usd_composer.renderer.usd_composer_native as nat; t1=time.perf_counter(); "
        "from usd_composer.renderer.mdl_parser import MdlSdkDistiller; "
        "t2=time.perf_counter(); ok_mdl=MdlSdkDistiller.ensure_initialized([]); t3=time.perf_counter(); "
        "ok_mtlx=nat.mtlx_shadergen_available(); "
        "ok_val, _ = nat.mtlx_validate('<?xml version=\"1.0\"?><materialx version=\"1.39\"></materialx>'); t4=time.perf_counter(); "
        "print('JSON:'+json.dumps({'native_import_ms': round((t1-t0)*1000,2), 'mdl_init_ms': round((t3-t2)*1000,2), "
        "'mdl_ok': bool(ok_mdl), 'mtlx_stdlib_load_ms': round((t4-t3)*1000,2), 'mtlx_ok': bool(ok_mtlx and ok_val)}))"
    )
    # 1c. Cold GLViewportWidget + 1st 1920x1080 High frame
    r_gl = _run_probe(
        "import json, time; "
        "t0=time.perf_counter(); from PySide6.QtWidgets import QApplication; "
        "from pxr import Usd, UsdGeom, UsdLux; "
        "from usd_composer.ui.viewport.viewport_widget import GLViewportWidget; "
        "app = QApplication.instance() or QApplication([]); "
        "st = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y); "
        "UsdGeom.Cube.Define(st, '/World/Cube'); UsdLux.DomeLight.Define(st, '/World/Dome').CreateIntensityAttr(1.0); "
        "t1=time.perf_counter(); vp = GLViewportWidget(); vp.resize(1920, 1080); vp.show(); app.processEvents(); "
        "vp.set_stage(st); vp.makeCurrent(); vp.paintGL(); "
        "from OpenGL import GL; GL.glFinish(); t2=time.perf_counter(); "
        "vp.doneCurrent(); vp.cleanup_gl(); vp.close(); "
        "print('JSON:'+json.dumps({'qt_import_ms': round((t1-t0)*1000,2), 'gl_viewport_cold_1st_frame_ms': round((t2-t1)*1000,2)}))"
    )
    return {"pxr": r_pxr, "sdk_and_mtlx": r_sdk, "gl_cold": r_gl}


def _make_grid_mesh_stage(nx: int, nz: int, num_copies: int = 1, same_proto: bool = False) -> Tuple[Any, int]:
    """Creates a synthetic USD stage with exact 2 * nx * nz * num_copies triangles."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")

    # Build grid arrays via NumPy
    xs = np.linspace(-5.0, 5.0, nx + 1, dtype=np.float32)
    zs = np.linspace(-5.0, 5.0, nz + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    gy = (np.sin(gx * 0.8) * np.cos(gz * 0.8) * 0.3).astype(np.float32)
    pts_np = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    us = np.linspace(0.0, 1.0, nx + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nz + 1, dtype=np.float32)
    gu, gv = np.meshgrid(us, vs)
    uvs_np = np.stack([gu.ravel(), gv.ravel()], axis=1)

    j_idx, i_idx = np.meshgrid(np.arange(nz, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
    a = (j_idx * (nx + 1) + i_idx).ravel()
    b = a + 1
    c = a + (nx + 1) + 1
    d = a + (nx + 1)
    tri_idx = np.empty(len(a) * 6, dtype=np.int32)
    tri_idx[0::6] = a
    tri_idx[1::6] = b
    tri_idx[2::6] = c
    tri_idx[3::6] = a
    tri_idx[4::6] = c
    tri_idx[5::6] = d
    counts = np.full(len(a) * 2, 3, dtype=np.int32)

    pts_vt = Vt.Vec3fArray.FromNumpy(pts_np)
    uvs_vt = Vt.Vec2fArray.FromNumpy(uvs_np)
    idx_vt = Vt.IntArray.FromNumpy(tri_idx)
    cnt_vt = Vt.IntArray.FromNumpy(counts)

    if same_proto and num_copies > 1:
        # Author single class/reference prototype so GetPropertyStack O(1) dedup fires!
        proto_stage = Usd.Stage.CreateInMemory()
        pm = UsdGeom.Mesh.Define(proto_stage, "/ProtoMesh")
        pm.CreatePointsAttr(pts_vt)
        pm.CreateFaceVertexCountsAttr(cnt_vt)
        pm.CreateFaceVertexIndicesAttr(idx_vt)
        pm.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(pm).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(uvs_vt)
        proto_stage.SetDefaultPrim(pm.GetPrim())
        # Keep anonymous layer alive on stage root via sublayer or internal reference
        proto_ref = proto_stage.GetRootLayer().identifier
        st._keep_proto_layer = proto_stage
        cols = max(1, int(np.ceil(np.sqrt(num_copies))))
        for k in range(num_copies):
            p = st.DefinePrim(f"/World/Ref_{k:04d}")
            p.GetReferences().AddReference(proto_ref)
            xf = UsdGeom.XformCommonAPI(p)
            xf.SetTranslate(Gf.Vec3d(float(k % cols) * 12.0, 0.0, float(k // cols) * 12.0))
    else:
        for k in range(num_copies):
            m = UsdGeom.Mesh.Define(st, f"/World/Grid_{k:04d}")
            m.CreatePointsAttr(pts_vt)
            m.CreateFaceVertexCountsAttr(cnt_vt)
            m.CreateFaceVertexIndicesAttr(idx_vt)
            m.CreateSubdivisionSchemeAttr("none")
            UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(uvs_vt)
            if k > 0:
                UsdGeom.XformCommonAPI(m).SetTranslate(Gf.Vec3d(float(k) * 12.0, 0.0, 0.0))

    return st, int(len(counts) * num_copies)


def bench_2_geometry_and_usd() -> Dict[str, Any]:
    """C++ usd_fast_extract vs Python extraction, GetPropertyStack dedup, Auto-LOD & Displacement."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade
    from usd_composer.renderer import usd_composer_native as nat
    from usd_composer.renderer.pipeline import UsdStageGLRenderer
    from usd_composer.renderer.prim_extractors import MaterialResolver

    out: Dict[str, Any] = {}

    def _time_extract(stage: Usd.Stage, use_cpp: bool, auto_lod: bool = False, lod_budget: int = 8_000_000) -> Dict[str, Any]:
        r = UsdStageGLRenderer()
        r.use_cpp_usd_extract = use_cpp
        r.auto_lod_enabled = auto_lod
        r.auto_lod_poly_budget = lod_budget
        r.enable_displacement = False
        t0 = time.perf_counter()
        r.rebuild_from_stage(stage)
        ms = (time.perf_counter() - t0) * 1000.0
        total_tris = sum(int(len(b.vertices) // 3) for b in r.batches)
        return {"ms": round(ms, 2), "batches": len(r.batches), "tris": total_tris}

    # 2a. HumanFemale (89 skinned meshes) if present in repo assets/
    hf_path = os.path.join(ROOT, "assets", "HumanFemale", "HumanFemale.walk.usd")
    if os.path.isfile(hf_path):
        st_hf = Usd.Stage.Open(hf_path)
        cpp_hf = _time_extract(st_hf, use_cpp=True)
        py_hf = _time_extract(st_hf, use_cpp=False)
        out["human_female"] = {
            "cpp": cpp_hf,
            "python": py_hf,
            "speedup_x": round(py_hf["ms"] / max(cpp_hf["ms"], 0.01), 2),
        }

    # 2b. Synthetic 100k, 1M, 2M triangles (C++ vs Python)
    for label, nx, nz in [("100k_tri", 224, 224), ("1M_tri", 707, 707), ("2M_tri", 1000, 1000)]:
        st_g, expected_tris = _make_grid_mesh_stage(nx, nz)
        cpp_res = _time_extract(st_g, use_cpp=True)
        py_res = _time_extract(st_g, use_cpp=False)
        out[label] = {
            "expected_tris": expected_tris,
            "cpp": cpp_res,
            "python": py_res,
            "speedup_x": round(py_res["ms"] / max(cpp_res["ms"], 0.01), 2),
        }

    # 2c. O(1) GetPropertyStack dedup: 400 referenced copies of a 2,000-tri mesh (800k total tris)
    st_dedup, exp_dedup = _make_grid_mesh_stage(32, 32, num_copies=400, same_proto=True)
    cpp_dedup = _time_extract(st_dedup, use_cpp=True)
    py_dedup = _time_extract(st_dedup, use_cpp=False)
    out["property_stack_dedup_400x2k"] = {
        "expected_tris": exp_dedup,
        "cpp": cpp_dedup,
        "python": py_dedup,
        "speedup_x": round(py_dedup["ms"] / max(cpp_dedup["ms"], 0.01), 2),
    }

    # 2d. Auto-LOD decimation (1M tri mesh decimated to 100k target)
    st_1m, _ = _make_grid_mesh_stage(707, 707)
    lod_res = _time_extract(st_1m, use_cpp=True, auto_lod=True, lod_budget=100_000)
    out["auto_lod_1M_to_100k"] = lod_res

    # 2e. Displacement + adaptive tessellation (2048px heightmap on 16x16 grid)
    with tempfile.TemporaryDirectory() as tmp:
        MaterialResolver._disp_image_cache.clear()
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512.0
        h_img = ((0.5 + 0.5 * np.sin(xx * 25.0) * np.cos(yy * 25.0)) * 65535.0).astype(np.uint16)
        tex_p = os.path.join(tmp, "disp_height.png")
        Image.fromarray(h_img).save(tex_p)

        st_d, base_tris = _make_grid_mesh_stage(16, 16)
        mesh_prim = st_d.GetPrimAtPath("/World/Grid_0000")
        mat = UsdShade.Material.Define(st_d, "/World/DispMat")
        im = UsdShade.Shader.Define(st_d, "/World/DispMat/Img")
        im.CreateIdAttr("ND_image_float")
        fi = im.CreateInput("file", Sdf.ValueTypeNames.Asset)
        fi.Set(tex_p)
        fi.GetAttr().SetColorSpace("raw")
        ds = UsdShade.Shader.Define(st_d, "/World/DispMat/Disp")
        ds.CreateIdAttr("ND_displacement_float")
        ds.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(im.ConnectableAPI(), "out")
        ds.CreateInput("scale", Sdf.ValueTypeNames.Float).Set(0.25)
        mat.CreateDisplacementOutput("mtlx").ConnectToSource(ds.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat)

        r_no_adapt = UsdStageGLRenderer()
        r_no_adapt.enable_displacement = True
        r_no_adapt.adaptive_displacement = False
        t0 = time.perf_counter()
        r_no_adapt.rebuild_from_stage(st_d)
        ms_no_adapt = (time.perf_counter() - t0) * 1000.0
        tris_no_adapt = sum(int(len(b.vertices) // 3) for b in r_no_adapt.batches)

        MaterialResolver._disp_image_cache.clear()
        r_adapt = UsdStageGLRenderer()
        r_adapt.enable_displacement = True
        r_adapt.adaptive_displacement = True
        t0 = time.perf_counter()
        r_adapt.rebuild_from_stage(st_d)
        ms_adapt = (time.perf_counter() - t0) * 1000.0
        tris_adapt = sum(int(len(b.vertices) // 3) for b in r_adapt.batches)

        out["displacement"] = {
            "base_tris": base_tris,
            "uniform_ms": round(ms_no_adapt, 2),
            "uniform_tris": tris_no_adapt,
            "adaptive_ms": round(ms_adapt, 2),
            "adaptive_tris": tris_adapt,
        }

    return out


def _build_rich_lookdev_stage(num_lights: int = 10, with_mtlx: bool = True, with_glass: bool = True, with_sss: bool = True) -> Any:
    """Synthetic rich PBR + MaterialX + Translucent + SSS + PointInstancer + N UsdLux lights stage."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    from usd_composer.core.material_network import MaterialNetworkGraph
    from usd_composer.core.material_usd_author import author_material_network

    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.Xform.Define(st, "/World")

    # Floor
    fl = UsdGeom.Mesh.Define(st, "/World/Floor")
    fl.CreatePointsAttr([(-40, 0, 40), (40, 0, 40), (40, 0, -40), (-40, 0, -40)])
    fl.CreateFaceVertexCountsAttr([4])
    fl.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    fl.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(fl).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [(0, 0), (8, 0), (8, 8), (0, 8)]
    )
    fmat = UsdShade.Material.Define(st, "/World/Mats/FloorMat")
    fsh = UsdShade.Shader.Define(st, "/World/Mats/FloorMat/PBR")
    fsh.CreateIdAttr("UsdPreviewSurface")
    fsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45, 0.46, 0.48))
    fsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    fmat.CreateSurfaceOutput().ConnectToSource(fsh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(fl.GetPrim()).Bind(fmat)

    # Hero MaterialX sphere
    hero = UsdGeom.Sphere.Define(st, "/World/HeroMtlx")
    hero.CreateRadiusAttr(1.2)
    UsdGeom.XformCommonAPI(hero).SetTranslate(Gf.Vec3d(-2.2, 1.2, 0.0))
    if with_mtlx:
        mnet = MaterialNetworkGraph()
        b = mnet.create_builder("materialx", name="BenchMtlxMat")
        surf = next(n for n in b.nodes.values() if not n.is_output_node)
        noise = b.add_node("mtlx:unifiednoise3d", name="Noise1")
        noise.set_param_value("freq", (4.0, 4.0, 4.0))
        cc = b.add_node("mtlx:colorcorrect", name="CC1")
        cc.set_signature("color3")
        b.connect(noise.id, "out", cc.id, "in")
        b.connect(cc.id, "out", surf.id, "base_color")
        surf.set_param_value("specular_roughness", 0.22)
        surf.set_param_value("coat_weight", 0.4)
        author_material_network(st, "/World/Mats", mnet)
        UsdShade.MaterialBindingAPI.Apply(hero.GetPrim()).Bind(
            UsdShade.Material.Get(st, "/World/Mats/BenchMtlxMat")
        )

    # SSS sphere
    if with_sss:
        sss_sp = UsdGeom.Sphere.Define(st, "/World/SSSSphere")
        sss_sp.CreateRadiusAttr(1.0)
        UsdGeom.XformCommonAPI(sss_sp).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0))
        smat = UsdShade.Material.Define(st, "/World/Mats/SSSMat")
        ssh = UsdShade.Shader.Define(st, "/World/Mats/SSSMat/Surf")
        ssh.CreateIdAttr("ND_standard_surface_surfaceshader")
        ssh.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.55, 0.45))
        ssh.CreateInput("subsurface", Sdf.ValueTypeNames.Float).Set(0.65)
        ssh.CreateInput("subsurface_radius", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.35, 0.2))
        smat.CreateSurfaceOutput("mtlx").ConnectToSource(ssh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(sss_sp.GetPrim()).Bind(smat)

    # Glass sphere
    if with_glass:
        gl_sp = UsdGeom.Sphere.Define(st, "/World/GlassSphere")
        gl_sp.CreateRadiusAttr(1.0)
        UsdGeom.XformCommonAPI(gl_sp).SetTranslate(Gf.Vec3d(2.4, 1.0, 0.5))
        gmat = UsdShade.Material.Define(st, "/World/Mats/GlassMat")
        gsh = UsdShade.Shader.Define(st, "/World/Mats/GlassMat/PBR")
        gsh.CreateIdAttr("UsdPreviewSurface")
        gsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.97, 1.0))
        gsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.06)
        gsh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.18)
        gsh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
        gmat.CreateSurfaceOutput().ConnectToSource(gsh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(gl_sp.GetPrim()).Bind(gmat)

    # PointInstancer (500 cubes for GPU Compute Cull pass)
    proto = UsdGeom.Cube.Define(st, "/World/Instancer/Protos/Box")
    proto.CreateSizeAttr(0.4)
    pi = UsdGeom.PointInstancer.Define(st, "/World/Instancer")
    pi.CreatePrototypesRel().SetTargets(["/World/Instancer/Protos/Box"])
    pts_pi = []
    for k in range(500):
        r_i, c_i = divmod(k, 25)
        pts_pi.append(Gf.Vec3f((c_i - 12) * 1.3, 0.25, -4.0 - r_i * 1.3))
    pi.CreatePositionsAttr(pts_pi)
    pi.CreateProtoIndicesAttr([0] * len(pts_pi))

    # DomeLight + N UsdLux Lights
    dome = UsdLux.DomeLight.Define(st, "/World/Dome")
    dome.CreateIntensityAttr(0.4)
    dome.CreateColorAttr(Gf.Vec3f(0.75, 0.85, 1.0))

    cols = max(1, int(np.ceil(np.sqrt(num_lights))))
    for i in range(num_lights):
        r_i, c_i = divmod(i, cols)
        lx = (c_i - cols * 0.5) * 3.5
        lz = (r_i - cols * 0.5) * 3.5
        p = f"/World/Lights/L_{i:03d}"
        if i % 3 == 0:
            lt = UsdLux.SphereLight.Define(st, p)
            lt.CreateRadiusAttr(0.35)
        elif i % 3 == 1:
            lt = UsdLux.RectLight.Define(st, p)
            lt.CreateWidthAttr(1.2)
            lt.CreateHeightAttr(1.2)
        else:
            lt = UsdLux.DiskLight.Define(st, p)
            lt.CreateRadiusAttr(0.45)
        lt.CreateIntensityAttr(12.0)
        lt.CreateColorAttr(Gf.Vec3f(1.0, 0.92, 0.82))
        UsdLux.ShadowAPI.Apply(lt.GetPrim()).CreateShadowEnableAttr(i < 4)
        xf = UsdGeom.XformCommonAPI(lt)
        xf.SetTranslate(Gf.Vec3d(lx, 4.5, lz))
        xf.SetRotate(Gf.Vec3f(-90.0, 0.0, 0.0))

    return st


def _gen_query() -> int:
    from OpenGL import GL
    q = GL.glGenQueries(1)
    return int(np.asarray(q).ravel()[0])


def _read_query_ms(q: int) -> float:
    from OpenGL import GL
    val = ctypes.c_uint64(0)
    GL.glGetQueryObjectui64v(int(q), GL.GL_QUERY_RESULT, ctypes.byref(val))
    return float(val.value) / 1e6


def bench_3_opengl_1080p() -> Dict[str, Any]:
    """OpenGL 4.5 1920x1080: High vs Draft frame time, GPU (GL_TIME_ELAPSED) + CPU pass breakdown, 10/50/150 lights."""
    from OpenGL import GL
    from PySide6.QtWidgets import QApplication
    from pxr import Gf
    from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

    app = QApplication.instance() or QApplication([])
    vp = GLViewportWidget()
    vp.resize(1920, 1080)
    vp.show()
    app.processEvents()

    out: Dict[str, Any] = {}
    try:
        st10 = _build_rich_lookdev_stage(num_lights=10)
        vp.set_stage(st10)
        vp.render_engine = "OpenGL"
        vp.camera.target = Gf.Vec3d(0.0, 1.0, -2.0)
        vp.camera.distance = 11.0
        vp.camera.yaw = 20.0
        vp.camera.pitch = 22.0

        r = vp.renderer
        r.quality_preset = "High"
        r.lookdev_quality = "High"
        r.lighting_mode = "Scene Lights"
        r.enable_shadows = True
        r.shadow_mode = "PCSS"
        r.enable_ao = True
        r.ao_mode = "XeGTAO"
        r.enable_ssr = True
        r.enable_ssgi = True
        r.enable_ssss = True
        r.enable_refraction = True
        r.enable_bloom = True
        r.enable_aa = True
        r.aa_mode = "TAA"

        # Warmup 4 frames so _prev_hdr_valid / SSR / SSGI / TAA are steady-state
        vp.makeCurrent()
        for _ in range(4):
            vp.paintGL()
        GL.glFinish()

        # 3a. High 1080p Steady-State Frame Time (avg over 12 frames)
        q_frame = _gen_query()
        gpu_ms_list, cpu_ms_list = [], []
        for _ in range(12):
            GL.glBeginQuery(GL.GL_TIME_ELAPSED, q_frame)
            t0 = time.perf_counter()
            vp.paintGL()
            cpu_ms = (time.perf_counter() - t0) * 1000.0
            GL.glEndQuery(GL.GL_TIME_ELAPSED)
            GL.glFinish()
            gpu_ms_list.append(_read_query_ms(q_frame))
            cpu_ms_list.append(cpu_ms)
        GL.glDeleteQueries(1, [q_frame])
        avg_gpu = float(np.mean(gpu_ms_list))
        avg_cpu = float(np.mean(cpu_ms_list))
        out["high_1080p_10lights"] = {
            "gpu_ms": round(avg_gpu, 3),
            "cpu_wall_ms": round(avg_cpu, 3),
            "fps_gpu": round(1000.0 / max(avg_gpu, 0.01), 1),
            "fps_wall": round(1000.0 / max(avg_cpu, 0.01), 1),
            "draw_stats": dict(getattr(r, "last_draw_call_stats", {})),
        }

        # 3b. Per-Pass GPU (GL_TIME_ELAPSED) + CPU Breakdown (non-invasive instance hooks!)
        pass_gpu: Dict[str, List[float]] = {}
        pass_cpu: Dict[str, List[float]] = {}
        q_pass = _gen_query()

        def _wrap_method(obj: Any, attr: str, label: str):
            orig = getattr(obj, attr)
            def wrapped(*args, **kwargs):
                GL.glFinish()
                GL.glBeginQuery(GL.GL_TIME_ELAPSED, q_pass)
                t0 = time.perf_counter()
                res = orig(*args, **kwargs)
                dt_cpu = (time.perf_counter() - t0) * 1000.0
                GL.glEndQuery(GL.GL_TIME_ELAPSED)
                pass_gpu.setdefault(label, []).append(_read_query_ms(q_pass))
                pass_cpu.setdefault(label, []).append(dt_cpu)
                return res
            setattr(obj, attr, wrapped)
            return orig

        # Hook key pipeline methods + glDispatchCompute for ClusterBuild / ClusteredLighting / SSGI / SSR
        saved = []
        for obj, attr, lbl in [
            (r, "_render_shadow_pass", "Shadow"),
            (r._gl_culler, "dispatch_cull_batch", "Cull"),
            (r, "_draw_gbuffer_bucket_pass", "Opaque_GBuffer"),
            (r, "_draw_mtlx_gbuffer_pass", "MtlxGBuffer"),
            (r, "_run_xegtao_pass", "XeGTAO"),
            (r, "_run_hiz_depth_pass", "HiZ_Depth"),
            (r, "_run_ssss_pass", "SSSS"),
            (r, "_composite_opaque_to_hdr_scene", "HDRComposite"),
            (r, "_run_taa_pass", "TAA"),
            (r, "_run_bloom_and_hdr_display", "Bloom_OCIO"),
            (r, "render_overlays", "Overlays"),
        ]:
            if hasattr(obj, attr):
                saved.append((obj, attr, _wrap_method(obj, attr, lbl)))

        # Also hook GL.glDispatchCompute to capture ClusterBuild, ClusteredLighting, Hi-Z SSR, SSGI 3-pass A-Trous separately
        orig_dispatch = GL.glDispatchCompute
        prog_labels = {}
        for attr_name, lbl in [
            ("cluster_build_cs", "ClusterBuild"),
            ("clustered_lighting_cs", "ClusteredLighting"),
            ("ssr_cs", "HiZ_SSR"),
            ("ssr_denoise_cs", "HiZ_SSR"),
            ("ssgi_cs", "SSGI_3pass_ATrous"),
            ("ssgi_denoise_cs", "SSGI_3pass_ATrous"),
            ("ssgi_atrous_cs", "SSGI_3pass_ATrous"),
        ]:
            sh = getattr(r, attr_name, None)
            if sh is not None and getattr(sh, "program", None):
                prog_labels[int(sh.program)] = lbl

        def _wrapped_dispatch(gx, gy, gz):
            cur_p = int(GL.glGetIntegerv(GL.GL_CURRENT_PROGRAM))
            lbl = prog_labels.get(cur_p)
            if lbl is None:
                return orig_dispatch(gx, gy, gz)
            GL.glFinish()
            GL.glBeginQuery(GL.GL_TIME_ELAPSED, q_pass)
            t0 = time.perf_counter()
            res = orig_dispatch(gx, gy, gz)
            dt_cpu = (time.perf_counter() - t0) * 1000.0
            GL.glEndQuery(GL.GL_TIME_ELAPSED)
            pass_gpu.setdefault(lbl, []).append(_read_query_ms(q_pass))
            pass_cpu.setdefault(lbl, []).append(dt_cpu)
            return res

        # Hook Translucent draw via GL.glDrawArrays / _NATIVE when hdr_translucent_shader is active
        tr_prog = int(getattr(getattr(r, "hdr_translucent_shader", None), "program", 0) or 0)
        orig_draw_arrays = GL.glDrawArrays

        def _wrapped_draw_arrays(mode, first, count):
            if tr_prog and int(GL.glGetIntegerv(GL.GL_CURRENT_PROGRAM)) == tr_prog:
                GL.glFinish()
                GL.glBeginQuery(GL.GL_TIME_ELAPSED, q_pass)
                t0 = time.perf_counter()
                res = orig_draw_arrays(mode, first, count)
                dt_cpu = (time.perf_counter() - t0) * 1000.0
                GL.glEndQuery(GL.GL_TIME_ELAPSED)
                pass_gpu.setdefault("Translucent", []).append(_read_query_ms(q_pass))
                pass_cpu.setdefault("Translucent", []).append(dt_cpu)
                return res
            return orig_draw_arrays(mode, first, count)

        GL.glDispatchCompute = _wrapped_dispatch
        GL.glDrawArrays = _wrapped_draw_arrays
        prev_cpp_tr = getattr(r, "use_cpp_gl_batch_draw", True)
        r.use_cpp_gl_batch_draw = False  # force Python translucent call just for pass timing probe
        try:
            n_prof = 5
            for _ in range(n_prof):
                # Force non-cached Shadow Atlas recompute on every profiled frame
                r._xform_revision = int(getattr(r, "_xform_revision", 0)) + 1
                vp.paintGL()
            GL.glFinish()
        finally:
            r.use_cpp_gl_batch_draw = prev_cpp_tr
            GL.glDispatchCompute = orig_dispatch
            GL.glDrawArrays = orig_draw_arrays
            for obj, attr, orig in saved:
                setattr(obj, attr, orig)
            GL.glDeleteQueries(1, [q_pass])

        out["pass_breakdown_1080p"] = {
            k: {
                "gpu_ms_per_frame": round(sum(pass_gpu.get(k, [])) / 5.0, 3),
                "cpu_ms_per_frame": round(sum(pass_cpu.get(k, [])) / 5.0, 3),
                "calls_per_frame": round(len(pass_gpu.get(k, [])) / 5.0, 2),
            }
            for k in sorted(pass_gpu.keys())
        }

        # 3c. Draft Mode 1080p (also explicitly records P0-01 pbr_shader.is_valid!)
        r.quality_preset = "Draft"
        r.lookdev_quality = "Draft"
        for _ in range(3):
            vp.paintGL()
        GL.glFinish()
        t_draft = []
        for _ in range(10):
            t0 = time.perf_counter()
            vp.paintGL()
            GL.glFinish()
            t_draft.append((time.perf_counter() - t0) * 1000.0)
        out["draft_1080p"] = {
            "wall_ms": round(float(np.mean(t_draft)), 3),
            "fps": round(1000.0 / max(float(np.mean(t_draft)), 0.01), 1),
            "pbr_shader_is_valid": bool(getattr(r.pbr_shader, "is_valid", False)),
            "note": "P0-01 active: pbr_shader.is_valid == False -> Draft draws empty scene!" if not getattr(r.pbr_shader, "is_valid", False) else "OK",
        }

        # 3d. Light Scaling: 10 / 50 / 150 UsdLux Lights (High 1080p)
        r.quality_preset = "High"
        r.lookdev_quality = "High"
        light_scaling = {}
        for nl in (10, 50, 150):
            st_l = _build_rich_lookdev_stage(num_lights=nl, with_mtlx=False, with_sss=False)
            vp.set_stage(st_l)
            vp.makeCurrent()
            for _ in range(3):
                vp.paintGL()
            GL.glFinish()
            q_l = _gen_query()
            g_l, w_l = [], []
            for _ in range(10):
                GL.glBeginQuery(GL.GL_TIME_ELAPSED, q_l)
                t0 = time.perf_counter()
                vp.paintGL()
                GL.glFinish()
                w_l.append((time.perf_counter() - t0) * 1000.0)
                GL.glEndQuery(GL.GL_TIME_ELAPSED)
                g_l.append(_read_query_ms(q_l))
            GL.glDeleteQueries(1, [q_l])
            light_scaling[f"{nl}_lights"] = {
                "gpu_ms": round(float(np.mean(g_l)), 3),
                "wall_ms": round(float(np.mean(w_l)), 3),
                "fps": round(1000.0 / max(float(np.mean(w_l)), 0.01), 1),
                "uploaded_lights": int(r._light_ssbo.num_lights),
            }
        out["light_scaling_1080p_high"] = light_scaling

        # 3e. OpenGL MtlxGBufferShader live uniform update latency
        st_m = _build_rich_lookdev_stage(num_lights=4, with_mtlx=True, with_glass=False, with_sss=False)
        vp.set_stage(st_m)
        vp.makeCurrent()
        vp.paintGL()
        GL.glFinish()
        sh_prim = st_m.GetPrimAtPath("/World/Mats/BenchMtlxMat/OpenPBR_Surface")
        if not sh_prim.IsValid():
            # Find surface shader prim
            for p in st_m.Traverse():
                if p.GetPath().pathString.startswith("/World/Mats/BenchMtlxMat/") and p.GetTypeName() == "Shader":
                    if "open_pbr" in str(p.GetAttribute("info:id").Get() or "").lower():
                        sh_prim = p
                        break
        mtlx_refresh_ms = []
        mtlx_total_ms = []
        if sh_prim.IsValid():
            from pxr import UsdShade
            inp = UsdShade.Shader(sh_prim).GetInput("specular_roughness")
            for k in range(10):
                inp.Set(0.1 + 0.07 * k)
                t0 = time.perf_counter()
                r.refresh_materials_from_stage(st_m)
                t1 = time.perf_counter()
                vp.paintGL()
                GL.glFinish()
                t2 = time.perf_counter()
                mtlx_refresh_ms.append((t1 - t0) * 1000.0)
                mtlx_total_ms.append((t2 - t0) * 1000.0)
        out["gl_mtlx_live_uniform_ms"] = {
            "refresh_only_ms": round(float(np.mean(mtlx_refresh_ms)), 3) if mtlx_refresh_ms else None,
            "refresh_plus_1080p_paint_ms": round(float(np.mean(mtlx_total_ms)), 3) if mtlx_total_ms else None,
        }
        vp.doneCurrent()
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()
    return out


def bench_4_optix_rtx_1080p_and_live_scrub() -> Dict[str, Any]:
    """OptiX 9.1 RTX 1920x1080: 1 spp ReSTIR ON/OFF, SVGF vs OIDN, 10/50/150 lights, MtlX MDL cold vs arg_block, disp scrub."""
    from OpenGL import GL
    from PySide6.QtWidgets import QApplication
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    from usd_composer.renderer import usd_composer_native as nat
    from usd_composer.renderer.material_compiler import clear_mtlx_shadergen_caches
    from usd_composer.renderer.mdl_parser import MdlSdkDistiller
    from usd_composer.renderer.mtlx_serializer import usdshade_to_mtlx_xml
    from usd_composer.renderer.optix_interop import is_optix_interop_available
    from usd_composer.renderer.prim_extractors import MaterialResolver
    from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

    if not is_optix_interop_available():
        return {"skipped": "OptiX interop unavailable"}

    MdlSdkDistiller.ensure_initialized([])
    app = QApplication.instance() or QApplication([])
    vp = GLViewportWidget()
    vp.resize(1920, 1080)
    vp.show()
    app.processEvents()
    out: Dict[str, Any] = {}

    try:
        st10 = _build_rich_lookdev_stage(num_lights=10, with_mtlx=True, with_glass=True, with_sss=True)
        vp.set_stage(st10)
        vp.camera.target = Gf.Vec3d(0.0, 1.0, -2.0)
        vp.camera.distance = 11.0
        vp.camera.yaw = 20.0
        vp.camera.pitch = 22.0
        vp.set_render_engine("RTX")

        pt = vp.pathtracer
        pt.rtx_samples_per_frame = 1
        pt.samples_per_pixel = 1
        vp.makeCurrent()

        # 4a. Matrix: ReSTIR ON/OFF x Denoiser (Off / SVGF / OIDN) at 1920x1080 1 spp
        configs = [
            ("restir_ON_svgf", True, True, "svgf"),
            ("restir_ON_oidn", True, True, "oidn"),
            ("restir_ON_off", True, False, "off"),
            ("restir_OFF_svgf", False, True, "svgf"),
            ("restir_OFF_oidn", False, True, "oidn"),
            ("restir_OFF_off", False, False, "off"),
        ]
        rtx_matrix = {}
        for label, restir_on, den_on, den_mode in configs:
            pt.rtx_enable_restir = restir_on
            pt.rtx_enable_denoiser = den_on
            pt.rtx_denoiser_mode = den_mode
            pt.reset_accumulation()
            for _ in range(3):
                vp.paintGL()
            GL.glFinish()
            ts = []
            for _ in range(8):
                t0 = time.perf_counter()
                vp.paintGL()
                GL.glFinish()
                ts.append((time.perf_counter() - t0) * 1000.0)
            avg_ms = float(np.mean(ts))
            rtx_matrix[label] = {
                "ms": round(avg_ms, 2),
                "fps": round(1000.0 / max(avg_ms, 0.01), 1),
                "optix_active": bool(pt._optix_active),
            }
        out["rtx_1080p_1spp_10lights"] = rtx_matrix

        # 4b. OptiX 10 / 50 / 150 Lights Scaling (1080p, 1 spp, ReSTIR ON + SVGF)
        rtx_lights = {}
        for nl in (10, 50, 150):
            st_l = _build_rich_lookdev_stage(num_lights=nl, with_mtlx=False, with_sss=False)
            vp.set_stage(st_l)
            vp.makeCurrent()
            pt.rtx_enable_restir = True
            pt.rtx_enable_denoiser = True
            pt.rtx_denoiser_mode = "svgf"
            pt.reset_accumulation()
            for _ in range(3):
                vp.paintGL()
            GL.glFinish()
            ts = []
            for _ in range(8):
                t0 = time.perf_counter()
                vp.paintGL()
                GL.glFinish()
                ts.append((time.perf_counter() - t0) * 1000.0)
            rtx_lights[f"{nl}_lights"] = {
                "ms": round(float(np.mean(ts)), 2),
                "fps": round(1000.0 / max(float(np.mean(ts)), 0.01), 1),
            }
        out["rtx_light_scaling_1080p_restir_svgf"] = rtx_lights

        # 4c. MaterialXGenMdl cold compile vs arg_block live update (ms)
        st_m = _build_rich_lookdev_stage(num_lights=4, with_mtlx=True, with_glass=False, with_sss=False)
        mat_prim = st_m.GetPrimAtPath("/World/Mats/BenchMtlxMat")
        clear_mtlx_shadergen_caches()
        t0 = time.perf_counter()
        ser = usdshade_to_mtlx_xml(mat_prim, resolver=MaterialResolver())
        t1 = time.perf_counter()
        mdl_res = nat.mtlx_generate_mdl(ser.xml, ser.material_name)
        t2 = time.perf_counter()
        comp = nat.mdl_compile_mdl_source(f"::bench_mtlx_{int(time.time()*1000)}", mdl_res["mdl_code"], ser.material_name, 1.0, {})
        t3 = time.perf_counter()
        handle = comp.get("compiled_handle", "") or ""
        ptx_res = nat.mdl_generate_ptx([handle]) if handle else {}
        t4 = time.perf_counter()
        arg_times = []
        if handle:
            pnames = nat.mdl_get_arg_block_param_names(handle)
            target_p = next((p for p in pnames if "roughness" in p.lower() or "specular" in p.lower()), pnames[0] if pnames else None)
            if target_p:
                for k in range(20):
                    tu0 = time.perf_counter()
                    res_ab = nat.mdl_update_material_arguments(handle, {target_p: float(0.1 + 0.03 * k)})
                    if res_ab is not None:
                        arg_times.append((time.perf_counter() - tu0) * 1000.0)
            nat.mdl_remove_compiled_handle(handle)
        out["mtlx_mdl_compile_vs_arg_block"] = {
            "compile_ok": bool(comp.get("ok", False)),
            "ptx_ok": bool(ptx_res.get("ok", False)) if ptx_res else False,
            "serialize_xml_ms": round((t1 - t0) * 1000.0, 2),
            "mtlx_generate_mdl_ms": round((t2 - t1) * 1000.0, 2),
            "mdl_sdk_compile_ms": round((t3 - t2) * 1000.0, 2),
            "mdl_generate_ptx_ms": round((t4 - t3) * 1000.0, 2),
            "total_cold_compile_ms": round((t4 - t0) * 1000.0, 2),
            "arg_block_live_update_ms": round(float(np.mean(arg_times)), 4) if arg_times else None,
        }

        # 4d. Live Displacement Scrub (CPU re-extract + GL/OptiX upload at 32x32 grid -> ~2k base tris)
        with tempfile.TemporaryDirectory() as tmp:
            yy, xx = np.mgrid[0:256, 0:256].astype(np.float32) / 256.0
            h_img = ((0.5 + 0.5 * np.sin(xx * 18.0) * np.cos(yy * 18.0)) * 65535.0).astype(np.uint16)
            tex_p = os.path.join(tmp, "scrub_disp.png")
            Image.fromarray(h_img).save(tex_p)
            st_d, _ = _make_grid_mesh_stage(32, 32)
            mesh_prim = st_d.GetPrimAtPath("/World/Grid_0000")
            mat = UsdShade.Material.Define(st_d, "/World/DispMat")
            im = UsdShade.Shader.Define(st_d, "/World/DispMat/Img")
            im.CreateIdAttr("ND_image_float")
            fi = im.CreateInput("file", Sdf.ValueTypeNames.Asset)
            fi.Set(tex_p)
            fi.GetAttr().SetColorSpace("raw")
            ds = UsdShade.Shader.Define(st_d, "/World/DispMat/Disp")
            ds.CreateIdAttr("ND_displacement_float")
            ds.CreateInput("displacement", Sdf.ValueTypeNames.Float).ConnectToSource(im.ConnectableAPI(), "out")
            scale_inp = ds.CreateInput("scale", Sdf.ValueTypeNames.Float)
            scale_inp.Set(0.1)
            mat.CreateDisplacementOutput("mtlx").ConnectToSource(ds.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat)

            vp.renderer.enable_displacement = True
            vp.renderer.adaptive_displacement = False
            vp.set_stage(st_d)
            vp.makeCurrent()
            vp.paintGL()
            GL.glFinish()
            scrub_ms = []
            for k in range(6):
                scale_inp.Set(0.05 + 0.04 * k)
                t0 = time.perf_counter()
                vp.renderer.rebuild_from_stage(st_d)
                vp.paintGL()
                GL.glFinish()
                scrub_ms.append((time.perf_counter() - t0) * 1000.0)
            out["live_displacement_scrub_rtx_ms"] = round(float(np.mean(scrub_ms)), 2)

        vp.doneCurrent()
    finally:
        vp.cleanup_gl()
        vp.close()
        app.processEvents()
    return out


def bench_5_textures_dds_and_vram_exclusive() -> Dict[str, Any]:
    """Sidecar .dds BC4/BC5/BC7 cold bake vs fseek warm load (512/1024/2048px) + RAM/VRAM Exclusive residency."""
    from OpenGL import GL
    from PySide6.QtWidgets import QApplication
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    from usd_composer.renderer import usd_composer_native as nat
    from usd_composer.renderer.rtx_optix_engine import get_cuda_mem_info
    from usd_composer.renderer.textures import TextureManager
    from usd_composer.ui.viewport.viewport_widget import GLViewportWidget

    out: Dict[str, Any] = {}

    # 5a. DDS BC4 / BC5 / BC7 cold bake vs warm fseek load at 512 / 1024 / 2048 px
    dds_bench = {}
    with tempfile.TemporaryDirectory() as tmp:
        for dim in (512, 1024, 2048):
            rng = np.random.default_rng(42 + dim)
            rgba = rng.integers(0, 256, size=(dim, dim, 4), dtype=np.uint8)
            rgba[:, :, 3] = 255
            dds_bench[f"{dim}px"] = {}
            for fmt_mode in ("bc4", "bc5", "bc7"):
                dds_path = os.path.join(tmp, f"tex_{dim}_{fmt_mode}.dds")
                t0 = time.perf_counter()
                ok_enc = nat.dds_encode_to_file(dds_path, rgba, fmt_mode, False, True)
                t_cold = (time.perf_counter() - t0) * 1000.0
                size_kb = os.path.getsize(dds_path) / 1024.0 if os.path.isfile(dds_path) else 0.0
                # Warm fseek read (average of 5 runs)
                warm_ts = []
                for _ in range(5):
                    tw0 = time.perf_counter()
                    hdr = nat.dds_probe_header(dds_path)
                    mips = nat.dds_read_mip_payloads(dds_path, dim)
                    warm_ts.append((time.perf_counter() - tw0) * 1000.0)
                t_warm = float(np.mean(warm_ts))
                dds_bench[f"{dim}px"][fmt_mode.upper()] = {
                    "ok": bool(ok_enc and hdr.get("valid") and mips.get("valid")),
                    "cold_bake_ms": round(t_cold, 2),
                    "warm_fseek_ms": round(t_warm, 3),
                    "speedup_x": round(t_cold / max(t_warm, 0.001), 1),
                    "file_kb": round(size_kb, 1),
                }
    out["dds_bc_cache"] = dds_bench

    # 5b. Exclusive VRAM Residency: OpenGL -> RTX -> OpenGL (0-leak verification) + RAM profile
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        UsdLux.DomeLight.Define(st, "/World/Dome").CreateIntensityAttr(1.0)
        for i in range(64):
            arr = np.full((256, 256, 3), ((i * 37) % 255, (i * 73) % 255, (i * 113) % 255), dtype=np.uint8)
            tp = os.path.join(tmp, f"t_{i:02d}.png")
            Image.fromarray(arr, mode="RGB").save(tp)
            m = UsdGeom.Cube.Define(st, f"/World/C_{i:02d}")
            UsdGeom.XformCommonAPI(m).SetTranslate(Gf.Vec3d((i % 8) * 2.5, 0.0, (i // 8) * 2.5))
            mat = UsdShade.Material.Define(st, f"/World/M_{i:02d}")
            sh = UsdShade.Shader.Define(st, f"/World/M_{i:02d}/PBR")
            sh.CreateIdAttr("UsdPreviewSurface")
            tx = UsdShade.Shader.Define(st, f"/World/M_{i:02d}/Tx")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tp)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

        TextureManager.VRAM_RESIDENCY_MODE = "exclusive"
        vp = GLViewportWidget()
        vp.vram_residency_mode = "exclusive"
        vp.resize(1280, 720)
        vp.show()
        app.processEvents()
        try:
            vp.set_stage(st)
            vp.set_render_engine("OpenGL")
            vp.makeCurrent()
            for _ in range(2):
                vp.paintGL()
            GL.glFinish()
            gl_arr_mb_1 = TextureManager.get_array_cache_vram_bytes(getattr(vp, "_gl_ctx_token", None)) / (1024**2)
            free_gl1, total_vram = get_cuda_mem_info()
            ram_gl1, peak_ram_gl1 = _get_process_ram_mb()
            vp.doneCurrent()

            vp.set_render_engine("RTX")
            vp.makeCurrent()
            gl_arr_after_rtx = TextureManager.get_array_cache_vram_bytes(getattr(vp, "_gl_ctx_token", None)) / (1024**2)
            gbuf_fbo_in_rtx = int(getattr(vp.renderer, "_gbuf_fbo", 0))
            for _ in range(3):
                vp.paintGL()
            GL.glFinish()
            rtx_usage = vp.pathtracer._optix_engine.get_vram_usage()
            free_rtx, _ = get_cuda_mem_info()
            ram_rtx, peak_ram_rtx = _get_process_ram_mb()
            vp.doneCurrent()

            vp.set_render_engine("OpenGL")
            vp.makeCurrent()
            rtx_after_back = vp.pathtracer._optix_engine.get_vram_usage()
            free_gl2, _ = get_cuda_mem_info()
            for _ in range(2):
                vp.paintGL()
            GL.glFinish()
            ram_gl2, peak_ram_gl2 = _get_process_ram_mb()
            vp.doneCurrent()

            out["exclusive_vram_and_ram"] = {
                "gpu_total_vram_mb": round(total_vram / (1024**2), 1),
                "step1_gl_array_mb": round(gl_arr_mb_1, 2),
                "step1_cuda_free_mb": round(free_gl1 / (1024**2), 1),
                "step2_rtx_gl_array_mb": round(gl_arr_after_rtx, 2),
                "step2_rtx_gbuf_fbo": gbuf_fbo_in_rtx,
                "step2_rtx_reported_mb": round(rtx_usage.get("total_bytes", 0) / (1024**2), 2),
                "step2_cuda_free_mb": round(free_rtx / (1024**2), 1),
                "step3_back_gl_rtx_reported_bytes": int(rtx_after_back.get("total_bytes", -1)),
                "step3_cuda_free_mb": round(free_gl2 / (1024**2), 1),
                "zero_leak_verified": bool(
                    gl_arr_after_rtx == 0.0 and gbuf_fbo_in_rtx == 0 and int(rtx_after_back.get("total_bytes", -1)) == 0
                ),
                "ram_working_set_mb": {"gl1": round(ram_gl1, 1), "rtx": round(ram_rtx, 1), "gl2": round(ram_gl2, 1)},
                "ram_peak_mb": round(max(peak_ram_gl1, peak_ram_rtx, peak_ram_gl2), 1),
            }
        finally:
            vp.cleanup_gl()
            vp.close()
            app.processEvents()
            gc.collect()

    return out


def main():
    parser = argparse.ArgumentParser(description="USD Composer 2027 Benchmark Suite")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    report: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("[1/5] Startup & Init benchmarks...", flush=True)
    report["startup_and_init"] = bench_1_startup_and_init()
    print("  ->", json.dumps(report["startup_and_init"]), flush=True)

    print("[2/5] Geometry & USD extraction benchmarks...", flush=True)
    report["geometry_and_usd"] = bench_2_geometry_and_usd()
    print("  ->", json.dumps(report["geometry_and_usd"]), flush=True)

    print("[3/5] OpenGL 4.5 1080p & pass breakdown benchmarks...", flush=True)
    report["opengl_1080p"] = bench_3_opengl_1080p()
    print("  ->", json.dumps(report["opengl_1080p"]), flush=True)

    print("[4/5] OptiX 9.1 RTX 1080p & live scrub benchmarks...", flush=True)
    report["optix_rtx_1080p"] = bench_4_optix_rtx_1080p_and_live_scrub()
    print("  ->", json.dumps(report["optix_rtx_1080p"]), flush=True)

    print("[5/5] DDS BC4/BC5/BC7 & Exclusive VRAM/RAM benchmarks...", flush=True)
    report["textures_and_memory"] = bench_5_textures_dds_and_vram_exclusive()
    print("  ->", json.dumps(report["textures_and_memory"]), flush=True)

    report["total_benchmark_s"] = round(time.perf_counter() - t_start, 2)
    print(f"\nBENCHMARK SUITE COMPLETE in {report['total_benchmark_s']}s", flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved JSON report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
