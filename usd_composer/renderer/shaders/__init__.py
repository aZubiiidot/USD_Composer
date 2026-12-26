"""GLSL shader wrappers for the USD Composer OpenGL renderer."""

from usd_composer.renderer.shaders.pbr import PBRShader
from usd_composer.renderer.shaders.sky import SkyShader
from usd_composer.renderer.shaders.utility import (
    WireShader,
    ThickLineShader,
    GridLineShader,
    GridTextShader,
    GizmoFlatShader,
    ShadowShader,
    PickingShader,
    PickingThickLineShader,
    SelectionOutlineCompositeShader,
)
from usd_composer.renderer.shaders.postfx import (
    SSAOShader,
    SSAOBlurShader,
    FXAAShader,
    HDRCompositeShader,
    BloomDownsampleShader,
    BloomUpsampleShader,
    GLDisplayPostShader,
    SSSSShader,
    TAAResolveShader,
)
from usd_composer.renderer.shaders.deferred_gbuffer import (
    DeferredGBufferShader,
    SkyGBufferShader,
    HDRTranslucentShader,
    RefractionBackDepthShader,
)
from usd_composer.renderer.shaders.mtlx_gbuffer import (
    MtlxGBufferShader,
    MtlxGBufferShaderManager,
)
from usd_composer.renderer.shaders.clustered_lighting import (
    ClusterBuildComputeShader,
    ClusteredLightingComputeShader,
)
from usd_composer.renderer.shaders.gtao_compute import (
    XeGTAOComputeShader,
    XeGTAODenoiseComputeShader,
)
from usd_composer.renderer.shaders.ssgi_ssr import (
    HiZCopyDepthCS,
    HiZDownsampleCS,
    HiZSSRComputeShader,
    SSRDenoiseComputeShader,
    SSGIComputeShader,
    SSGIDenoiseComputeShader,
    SSGIATrousComputeShader,
)

__all__ = [
    "PBRShader",
    "SkyShader",
    "WireShader",
    "ThickLineShader",
    "GridLineShader",
    "GridTextShader",
    "GizmoFlatShader",
    "ShadowShader",
    "PickingShader",
    "PickingThickLineShader",
    "SelectionOutlineCompositeShader",
    "SSAOShader",
    "SSAOBlurShader",
    "FXAAShader",
    "HDRCompositeShader",
    "BloomDownsampleShader",
    "BloomUpsampleShader",
    "GLDisplayPostShader",
    "SSSSShader",
    "TAAResolveShader",
    "DeferredGBufferShader",
    "MtlxGBufferShader",
    "MtlxGBufferShaderManager",
    "SkyGBufferShader",
    "HDRTranslucentShader",
    "RefractionBackDepthShader",
    "ClusterBuildComputeShader",
    "ClusteredLightingComputeShader",
    "XeGTAOComputeShader",
    "XeGTAODenoiseComputeShader",
    "HiZCopyDepthCS",
    "HiZDownsampleCS",
    "HiZSSRComputeShader",
    "SSGIComputeShader",
    "SSGIDenoiseComputeShader",
    "SSGIATrousComputeShader",
]
