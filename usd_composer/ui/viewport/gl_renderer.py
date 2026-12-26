"""Compatibility re-export shim for usd_composer.renderer.

All renderer implementation now lives under usd_composer/renderer/.
"""

from usd_composer.renderer import (
    compute_normal_matrix,
    extract_frustum_planes,
    is_aabb_in_frustum,
    batch_frustum_cull,
    _compile_shader_program,
    TextureManager,
    RenderLightInfo,
    RenderLightBatch,
    LightVisualizer,
    GPUMeshBuffers,
    RenderPrimBatch,
    ProceduralMeshGenerator,
    PBRShader,
    SkyShader,
    WireShader,
    ShadowShader,
    SSAOShader,
    SSAOBlurShader,
    FXAAShader,
    PickingShader,
    UsdStageGLRenderer,
)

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
    "UsdStageGLRenderer",
]
