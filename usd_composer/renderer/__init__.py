"""USD Composer OpenGL Renderer package."""

import os as _os

_os.environ.setdefault("PYOPENGL_ERROR_CHECKING", "0")

_THIS_DIR = _os.path.dirname(_os.path.abspath(__file__))
_REPO_ROOT = _os.path.normpath(_os.path.join(_THIS_DIR, "..", ".."))
for _dll_dir in (
    _THIS_DIR,
    _os.path.join(_REPO_ROOT, "third_party", "usd-mdl", "plugin", "usd"),
    _os.path.join(_REPO_ROOT, "third_party", "OpenUSD-SDK", "bin"),
    _os.path.join(_REPO_ROOT, "third_party", "OpenUSD-SDK", "lib"),
):
    if _os.path.isdir(_dll_dir):
        if _dll_dir not in _os.environ.get("PATH", ""):
            _os.environ["PATH"] = _dll_dir + _os.pathsep + _os.environ.get("PATH", "")
        if hasattr(_os, "add_dll_directory"):
            try:
                _os.add_dll_directory(_dll_dir)
            except Exception:
                pass

from usd_composer.renderer.math_culling import (
    compute_normal_matrix,
    extract_frustum_planes,
    is_aabb_in_frustum,
    batch_frustum_cull,
    _compile_shader_program,
)
from usd_composer.renderer.textures import TextureManager
from usd_composer.renderer.geometry import (
    RenderLightInfo,
    RenderLightBatch,
    LightVisualizer,
    GPUMeshBuffers,
    RenderPrimBatch,
    ProceduralMeshGenerator,
)
from usd_composer.renderer.shaders import (
    PBRShader,
    SkyShader,
    WireShader,
    ShadowShader,
    SSAOShader,
    SSAOBlurShader,
    FXAAShader,
    PickingShader,
)
from usd_composer.renderer.prim_extractors import (
    PrimExtractor,
    PrimExtractorRegistry,
    MaterialResolver,
    GprimBatchExtractor,
    PointInstancerExtractor,
    BasisCurvesExtractor,
    PointsExtractor,
)
from usd_composer.renderer.skel import SkelEvaluator
from usd_composer.renderer.pipeline import UsdStageGLRenderer

__all__ = [
    "compute_normal_matrix",
    "extract_frustum_planes",
    "is_aabb_in_frustum",
    "batch_frustum_cull",
    "_compile_shader_program",
    "TextureManager",
    "RenderLightInfo",
    "RenderLightBatch",
    "LightVisualizer",
    "GPUMeshBuffers",
    "RenderPrimBatch",
    "ProceduralMeshGenerator",
    "PBRShader",
    "SkyShader",
    "WireShader",
    "ShadowShader",
    "SSAOShader",
    "SSAOBlurShader",
    "FXAAShader",
    "PickingShader",
    "PrimExtractor",
    "PrimExtractorRegistry",
    "MaterialResolver",
    "GprimBatchExtractor",
    "PointInstancerExtractor",
    "BasisCurvesExtractor",
    "PointsExtractor",
    "SkelEvaluator",
    "UsdStageGLRenderer",
]
