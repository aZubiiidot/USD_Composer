"""Standalone OpenGL USD Stage Renderer pipeline."""

from __future__ import annotations
from dataclasses import replace as _dc_replace
import logging
import os
import sys
import math
import time
import ctypes
import struct
from typing import Optional, List, Tuple, Dict, Set, Any
import numpy as np
os.environ.setdefault("PYOPENGL_ERROR_CHECKING", "0")
import OpenGL
if "OpenGL.GL" not in sys.modules and "OpenGL._configflags" not in sys.modules and OpenGL.ERROR_CHECKING:
    OpenGL.ERROR_CHECKING = False
from OpenGL import GL
from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf, UsdLux, UsdSkel

from usd_composer.core.color_manager import ColorManager
from usd_composer.renderer.material_compiler import MaterialCompiler
from usd_composer.renderer.math_culling import (
    compute_normal_matrix,
    extract_frustum_planes,
    is_aabb_in_frustum,
    batch_frustum_cull,
    is_ortho_projection,
    batch_screen_size_cull,
    batch_ray_aabb_cull,
    unproject_pixel_to_ray,
    _compile_shader_program,
)
from usd_composer.renderer.textures import TextureManager, _current_gl_ctx_id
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
    ThickLineShader,
    ShadowShader,
    SSAOShader,
    SSAOBlurShader,
    FXAAShader,
    PickingShader,
    PickingThickLineShader,
    SelectionOutlineCompositeShader,
    HDRCompositeShader,
    BloomDownsampleShader,
    BloomUpsampleShader,
    GLDisplayPostShader,
    SSSSShader,
    TAAResolveShader,
    DeferredGBufferShader,
    MtlxGBufferShaderManager,
    SkyGBufferShader,
    HDRTranslucentShader,
    RefractionBackDepthShader,
    ClusterBuildComputeShader,
    ClusteredLightingComputeShader,
    XeGTAOComputeShader,
    XeGTAODenoiseComputeShader,
    HiZCopyDepthCS,
    HiZDownsampleCS,
    HiZSSRComputeShader,
    SSRDenoiseComputeShader,
    SSGIComputeShader,
    SSGIDenoiseComputeShader,
    SSGIATrousComputeShader,
)
from usd_composer.renderer.material_ssbo import MaterialSSBOManager, LightSSBOManager
from usd_composer.renderer.ltc_lut import LTCTextureManager
from usd_composer.renderer.gl_shadows import GLShadowMixin
from usd_composer.renderer.gl_postfx import GLPostFXMixin
from usd_composer.renderer.gl_picking import GLPickingMixin
from usd_composer.renderer.prim_extractors import (
    MaterialResolver,
    GprimBatchExtractor,
    PointInstancerExtractor,
    PrimExtractorRegistry,
    collect_hidden_purposes,
    compute_prim_purpose,
    cpp_has_openusd,
    is_purpose_visible,
    openusd_stage_cache_id,
)

try:
    from usd_composer.renderer import usd_composer_native as _NATIVE
except ImportError:
    _NATIVE = None
_LOGGER = logging.getLogger(__name__)


from usd_composer.renderer.skel import SkelEvaluator
from usd_composer.renderer.gl_deformer import GLMeshDeformer
from usd_composer.renderer.gl_culler import GLInstanceCuller
from usd_composer.renderer.scene_index import SceneIndex
from usd_composer.renderer.dirty_tracker import DirtyBits
from usd_composer.renderer.draw_mode import (
    RenderDrawModeWireBatch,
    resolve_prim_draw_mode,
    build_bounds_wire_batch,
    build_origin_wire_batch,
    build_cards_batches,
)


_BUCKET_DESC_PACKER = struct.Struct("<8I")
_IND_DRAW_PACKER = struct.Struct("<8I")
_DIR_META_PACKER = struct.Struct("<4I")
_EMPTY_IND_U32 = np.empty((0, 8), dtype=np.uint32)
_EMPTY_DIR_META_U32 = np.empty((0, 4), dtype=np.uint32)
_EMPTY_DIR_MATS_F32 = np.empty((0, 41), dtype=np.float32)


class UsdStageGLRenderer(GLShadowMixin, GLPostFXMixin, GLPickingMixin):
    """Extracts, caches, and renders a Usd.Stage using pure standalone OpenGL with GLSL PBR."""

    DEFAULT_AO_RADIUS: float = 0.35
    DEFAULT_AO_INTENSITY: float = 1.0
    DEFAULT_AO_BIAS: float = 0.03

    def __init__(self):
        self.batches: List[RenderPrimBatch] = []
        self.scene_lights: List[RenderLightInfo] = []
        self.dome_texture_path: Optional[str] = None
        self.dome_prim_path: Optional[str] = None
        self.dome_intensity: float = 0.0
        self.locally_muted_prims: Set[str] = set()
        self._muted_prefix_tuple: Tuple[str, ...] = ()
        self.dome_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.dome_color_temp_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.dome_texture_format: int = 0  # 0=latlong, 1=mirroredBall, 2=angular
        self.dome_rotation_mat: np.ndarray = np.eye(3, dtype=np.float32)
        self.dome_rotation_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.has_dome_light: bool = False
        self.has_authored_lights: bool = False
        self._lookdev_vram_epoch: int = 0
        self._defer_uncached_dome_ibl: bool = False
        self.lighting_mode: str = "Scene Lights"  # "Scene Lights", "Headlight", "Unlit"
        self.shading_mode: str = "Smooth Shaded"
        self.color_mode: str = "ACES"            # "ACES", "sRGB", "Raw"
        self.vram_residency_mode: str = "exclusive"
        self.show_dome_background: bool = False
        self.show_meshes: bool = True
        self.show_lights: bool = True
        self.show_skeletons: bool = False
        self.show_textures: bool = True
        self.show_bboxes: bool = False
        self.show_selection_highlight: bool = True
        self.enable_ao: bool = False
        self.enable_shadows: bool = False
        self.enable_diffuse: bool = True
        self.enable_specular: bool = True
        self.enable_aa: bool = True
        self.shadow_map_size: int = 2048
        self.shadow_pcf_radius: float = 8.0
        self.shadow_normal_bias: float = 3.0
        self.ao_radius: float = self.DEFAULT_AO_RADIUS
        self.ao_intensity: float = self.DEFAULT_AO_INTENSITY
        self.ao_bias: float = self.DEFAULT_AO_BIAS
        self.ao_mode: str = "XeGTAO"  # "Off" | "SSAO" | "XeGTAO"
        self.ao_half_res: bool = False
        self.enable_specular_occlusion: bool = True
        self.shadow_mode: str = "PCSS"  # "Off" | "PCF" | "PCSS"
        self.enable_ltc_lights: bool = True
        self.enable_ssr: bool = True
        self.ssr_roughness_cutoff: float = 0.65
        self.enable_ssgi: bool = True
        self.ssgi_intensity: float = 1.0
        self.ssgi_half_res: bool = True
        self.enable_ssss: bool = True
        self.ssss_world_scale: float = 0.04
        self.enable_refraction: bool = True
        self.translucent_fast_single_pass: bool = True
        self.aa_mode: str = "TAA"  # "Off" | "MSAA + FXAA" | "TAA"
        self._last_shadow_mode: str = "PCSS"
        self._last_ao_mode: str = "XeGTAO"
        self._last_aa_mode: str = "TAA"
        self.taa_sharpness: float = 0.25
        self.aa_msaa_samples: int = 4
        self.aa_subpixel: float = 0.75
        self.aa_edge_threshold: float = 0.0625
        self.quality_preset: str = "High"  # "Draft" | "Standard" | "High" | "Ultra" | "Custom"
        self.interactive_nav: bool = False
        self.exposure: float = 0.0
        self.enable_bloom: bool = False
        self.bloom_intensity: float = 0.12
        self.bloom_threshold: float = 1.0
        self.render_engine: str = "OpenGL"
        self.subdiv_level: int = 0
        self.auto_subdiv_active: bool = False
        self.enable_displacement: bool = True
        self.displacement_scale: float = 1.0
        self.adaptive_displacement: bool = True
        self.auto_lod_enabled: bool = True
        self.auto_lod_poly_budget: int = 8_000_000
        self.auto_lod_instanced_budget: int = 24_000_000
        self.keep_lod_for_rtx: bool = False
        self._has_auto_subdiv_candidates: bool = False
        self.rtx_vram_guard_active: bool = False
        self.rtx_vram_guard_reason: str = ""
        self.last_dedup_stats: Dict[str, Any] = {}
        self.total_prims: int = 0
        self.total_verts: int = 0
        self.total_faces: int = 0
        self.stage_up_axis: str = "Y"
        self.stage_meters_per_unit: float = 1.0
        self.pbr_shader = PBRShader()
        self.sky_shader = SkyShader()
        self.wire_shader = WireShader()
        self.thick_line_shader = ThickLineShader()
        self.shadow_shader = ShadowShader()
        self.ssao_shader = SSAOShader()
        self.ssao_blur_shader = SSAOBlurShader()
        self.fxaa_shader = FXAAShader()
        self.picking_shader = PickingShader()
        self.picking_thick_line_shader = PickingThickLineShader()
        self.outline_shader = SelectionOutlineCompositeShader()
        self.gbuf_opaque_shader = DeferredGBufferShader(cutout_pass=False)
        self.gbuf_cutout_shader = DeferredGBufferShader(cutout_pass=True)
        self._mtlx_gbuf_manager = MtlxGBufferShaderManager()
        self.enable_mtlx_gbuffer: bool = True
        self.stage_rebuild_count: int = 0
        self.last_mtlx_refresh_ms: float = 0.0
        self.sky_gbuf_shader = SkyGBufferShader()
        self.hdr_translucent_shader = HDRTranslucentShader()
        self.refract_backdepth_shader = RefractionBackDepthShader()
        self.ssss_shader = SSSSShader()
        self.cluster_build_cs = ClusterBuildComputeShader()
        self.clustered_lighting_cs = ClusteredLightingComputeShader()
        self.xegtao_cs = XeGTAOComputeShader()
        self.xegtao_denoise_cs = XeGTAODenoiseComputeShader()
        self.hiz_copy_cs = HiZCopyDepthCS()
        self.hiz_ds_cs = HiZDownsampleCS()
        self.hiz_ssr_cs = HiZSSRComputeShader()
        self.ssr_denoise_cs = SSRDenoiseComputeShader()
        self.ssgi_cs = SSGIComputeShader()
        self.ssgi_denoise_cs = SSGIDenoiseComputeShader()
        self.ssgi_atrous_cs = SSGIATrousComputeShader()
        self.hdr_composite_shader = HDRCompositeShader()
        self.bloom_ds_shader = BloomDownsampleShader()
        self.bloom_up_shader = BloomUpsampleShader()
        self.gl_display_shader = GLDisplayPostShader()
        self.taa_shader = TAAResolveShader()
        self._material_ssbo = MaterialSSBOManager()
        self._light_ssbo = LightSSBOManager()
        self._mat_ssbo_revision: int = -1
        self._mat_ssbo_show_tex: Optional[bool] = None
        self._prev_view_unj: Optional[np.ndarray] = None
        self._prev_proj_unj: Optional[np.ndarray] = None
        self._prev_vp_unj: Optional[np.ndarray] = None
        self._prev_hdr_valid: bool = False
        self._ssgi_hist_valid: bool = False
        self._ssr_hist_valid: bool = False
        self._ssr_frame_idx: int = 0
        self._gtao_frame_idx: int = 0
        self._taa_hist_fbo: int = 0
        self._taa_hist_tex: int = 0
        self._taa_out_fbo: int = 0
        self._taa_out_tex: int = 0
        self._taa_w: int = 0
        self._taa_h: int = 0
        self._taa_hist_valid: bool = False
        self._taa_frame_idx: int = 0
        self._taa_ran_this_frame: bool = False
        self._last_draw_mode: str = "Smooth Shaded"
        self._ldr_overlay_fbo: int = 0
        self._ldr_overlay_tex: int = 0
        self._ldr_overlay_depth_tex: int = 0
        self._ldr_overlay_w: int = 0
        self._ldr_overlay_h: int = 0
        self._overlay_wire_vao: int = 0
        self._overlay_wire_vbo: int = 0
        self._light_overlay_vao: int = 0
        self._light_overlay_vbo: int = 0
        self._light_overlay_cache_sig: Any = None
        self._light_overlay_total_verts: int = 0
        self._light_overlay_unsel_count: int = 0
        self._light_overlay_sel_count: int = 0
        self._light_overlay_centers: Any = None
        self._light_overlay_radii: Any = None
        self._light_overlay_firsts: Any = None
        self._light_overlay_counts: Any = None
        self._light_overlay_is_sel: Any = None
        self._last_light_icon_draw_calls: int = 0
        self._light_pick_vao: int = 0
        self._light_pick_vbo: int = 0
        self._light_pick_cache_sig: Any = None
        self._shadow_slot_light_indices: List[int] = [-1, -1, -1, -1]
        self._shadow_fbo: int = 0
        self._shadow_tex: int = 0
        self._shadow_atlas_alloc_size: int = 0
        self._shadow_cache_sig = None
        self._shadow_cache_result = None
        self._scene_revision: int = 0
        self._xform_revision: int = 0
        self._msaa_fbo: int = 0
        self._msaa_color_rb: int = 0
        self._msaa_depth_rb: int = 0
        self._msaa_w: int = 0
        self._msaa_h: int = 0
        self._msaa_samples_alloc: int = 0
        self._aa_fbo: int = 0
        self._aa_color_tex: int = 0
        self._aa_w: int = 0
        self._aa_h: int = 0
        self._ao_fbo: int = 0
        self._ao_color_tex: int = 0
        self._ao_depth_tex: int = 0
        self._ao_raw_fbo: int = 0
        self._ao_raw_tex: int = 0
        self._ao_blur_fbo: int = 0
        self._ao_blur_tex: int = 0
        self._ao_w: int = 0
        self._ao_h: int = 0
        self._outline_fbo: int = 0
        self._outline_mask_tex: int = 0
        self._outline_w: int = 0
        self._outline_h: int = 0
        self._ssao_quad_vao: int = 0
        self._ssao_quad_vbo: int = 0
        self._pick_wire_vao: int = 0
        self._pick_wire_vbo: int = 0
        self.active_purposes: Set[str] = {"default", "render"}
        self.light_batches: List[RenderLightBatch] = []
        self.draw_mode_wire_batches: List[RenderDrawModeWireBatch] = []
        self.active_camera_path: Optional[str] = None
        self.mesh_cache: Dict[str, Tuple[Any, Tuple]] = {}
        self._gpu_mesh_cache: Dict[str, GPUMeshBuffers] = {}
        self._pending_gpu_deletes: List[GPUMeshBuffers] = []
        self._instance_vbo: int = 0
        self._picking_fbo: int = 0
        self._picking_color_tex: int = 0
        self._picking_depth_rb: int = 0
        self._picking_w: int = 0
        self._picking_h: int = 0
        self._bbox_mins: Optional[np.ndarray] = None
        self._bbox_maxs: Optional[np.ndarray] = None
        self._batch_index_by_path: Dict[str, List[int]] = {}
        self._deforming_mesh_paths: Set[str] = set()
        self._deforming_rest_pts: Dict[str, Any] = {}
        self._deform_frame_cache: Dict[Tuple[str, float, str], Tuple[Any, Any, Any, Any, Any, Any]] = {}
        self._deform_cache_bytes: int = 0
        self._deform_base_pts_cache: Dict[Tuple[str, float], Tuple[np.ndarray, Gf.Vec3d, Gf.Vec3d]] = {}
        self._deform_base_pts_bytes: int = 0
        self._gl_deformer = GLMeshDeformer()
        self._gl_culler = GLInstanceCuller()
        self.use_cpp_gl_batch_draw: bool = True
        self.screen_size_cull_px: float = 2.5
        self.enable_screen_size_culling: bool = True
        self.enable_interactive_fast: bool = True
        self.interactive_fast_mode: str = "Auto"  # "Off" | "Auto" | "Always On"
        self._effective_interactive_nav: bool = False
        self._last_full_high_frame_ms: float = 0.0
        self._high_perf_warmup: int = 2
        self._auto_fast_latched: Optional[bool] = None
        self.shadow_texel_cull_factor: float = 1.5
        self._last_visible_cache: Optional[Dict[str, Any]] = None
        self._active_unmuted_mask_sig: Optional[Tuple[Any, ...]] = None
        self._active_unmuted_mask: Optional[np.ndarray] = None
        self._prev_model_synced_rev: Optional[Tuple[int, int, int]] = None
        self._gbuf_buckets_buf: bytearray = bytearray()
        self._gbuf_ind_buf: bytearray = bytearray()
        self._gbuf_dir_meta_buf: bytearray = bytearray()
        self._static_groups_sig: Optional[Tuple[Any, ...]] = None
        self._static_group_proxies: Dict[Any, Any] = {}
        self._static_group_list: List[Any] = []
        self._static_group_member_set: Set[int] = set()
        self._static_group_bbox_mins: Optional[np.ndarray] = None
        self._static_group_bbox_maxs: Optional[np.ndarray] = None
        self._scene_index = SceneIndex()
        self._has_animated_instancers: bool = False
        self._skel_evaluator = SkelEvaluator(is_muted_fn=self._is_prim_locally_muted)
        self.use_cpp_usd_extract: bool = cpp_has_openusd()
        self._cpp_mesh_map: Optional[Dict[str, Any]] = None
        self._cpp_stage_id: Optional[int] = None
        self._last_stage: Optional[Usd.Stage] = None
        self._last_time_code: float = 0.0
        self._mega_built: bool = False
        self._mega_vao_smooth: int = 0
        self._mega_vao_flat: int = 0
        self._mega_vbos: List[int] = []
        self._mega_groups: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._mega_all_indices: np.ndarray = np.empty((0,), dtype=np.int32)
        self._mega_all_firsts: np.ndarray = np.empty((0,), dtype=np.int32)
        self._mega_all_counts: np.ndarray = np.empty((0,), dtype=np.int32)
        self._mega_tex_opaque_buckets: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._mega_tex_cutout_buckets: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._mega_opaque_set: Set[int] = set()
        self._mega_cutout_set: Set[int] = set()
        self._mega_batch_set: Set[int] = set()
        self._mega_excluded: Set[int] = set()
        self._inst_mega_buckets: Dict[Tuple[bool, int], Dict[str, Any]] = {}
        self._inst_mega_sig: Optional[Tuple[Any, ...]] = None
        self._inst_mega_member_batches: Set[int] = set()
        self._inst_mega_member_sgs: Set[Any] = set()
        self.last_draw_call_stats: Dict[str, Any] = {}
        self._mega_wire_built: bool = False
        self._mega_wire_vao: int = 0
        self._mega_wire_vbo: int = 0
        self._mega_wire_batch_set: Set[int] = set()
        self._mega_wire_ranges: Dict[int, Tuple[int, int]] = {}
        self._mega_points_built: bool = False
        self._mega_points_vao: int = 0
        self._mega_points_vbo: int = 0
        self._mega_points_batch_set: Set[int] = set()
        self._mega_points_ranges: Dict[int, Tuple[int, int]] = {}
        self._bbox_vao: int = 0
        self._bbox_vbo: int = 0
        self._pending_mega_deletes: List[Tuple[List[int], List[int]]] = []

        # Precompute sky sphere vertices for Dome background
        rings, sectors, r = 16, 32, 50.0
        s_verts = []
        for i in range(rings):
            t1, t2 = i * math.pi / rings, (i + 1) * math.pi / rings
            for j in range(sectors):
                p1, p2 = j * 2.0 * math.pi / sectors, (j + 1) * 2.0 * math.pi / sectors
                def pt(th, ph):
                    return [math.sin(th) * math.cos(ph) * r, math.cos(th) * r, math.sin(th) * math.sin(ph) * r]
                v1, v2, v3, v4 = pt(t1, p1), pt(t2, p1), pt(t2, p2), pt(t1, p2)
                s_verts.extend([v1, v2, v3, v1, v3, v4])
        self.sky_sphere_verts = np.array(s_verts, dtype=np.float32)

    def apply_quality_preset(self, preset: str):
        """Apply a named OpenGL Lookdev/Draft quality preset cleanly."""
        p = str(preset or "High")
        if p == "Draft":
            self.quality_preset = "Draft"
            self.enable_shadows = False
            self.shadow_mode = "Off"
            self.enable_ao = False
            self.ao_mode = "Off"
            self.enable_ltc_lights = False
            self.enable_ssr = False
            self.enable_ssgi = False
            self.enable_refraction = False
            self.enable_ssss = False
            self.enable_bloom = False
            self.enable_aa = True
            self.aa_mode = "MSAA + FXAA"
            self.aa_msaa_samples = 4
        elif p == "Standard":
            self.quality_preset = "Standard"
            self.enable_shadows = True
            self.shadow_mode = "PCF"
            self.shadow_map_size = 2048
            self.enable_ao = True
            self.ao_mode = "XeGTAO"
            self.ao_half_res = True
            self.enable_specular_occlusion = True
            self.enable_ltc_lights = True
            self.enable_ssr = False
            self.enable_ssgi = False
            self.enable_refraction = True
            self.enable_ssss = False
            self.enable_bloom = False
            self.enable_aa = True
            self.aa_mode = "TAA"
        elif p == "Ultra":
            self.quality_preset = "Ultra"
            self.enable_shadows = True
            self.shadow_mode = "PCSS"
            self.shadow_map_size = 4096
            self.enable_ao = True
            self.ao_mode = "XeGTAO"
            self.ao_half_res = False
            self.enable_specular_occlusion = True
            self.enable_ltc_lights = True
            self.enable_ssr = True
            self.enable_ssgi = True
            self.ssgi_half_res = False
            self.enable_refraction = True
            self.enable_ssss = True
            self.enable_bloom = False
            self.enable_aa = True
            self.aa_mode = "TAA"
        else:
            self.quality_preset = "High"
            self.enable_shadows = True
            self.shadow_mode = "PCSS"
            self.shadow_map_size = 2048
            self.enable_ao = True
            self.ao_mode = "XeGTAO"
            self.ao_half_res = False
            self.enable_specular_occlusion = True
            self.enable_ltc_lights = True
            self.enable_ssr = True
            self.enable_ssgi = True
            self.ssgi_half_res = True
            self.enable_refraction = True
            self.enable_ssss = True
            self.enable_bloom = False
            self.enable_aa = True
            self.aa_mode = "TAA"
        self.reset_taa_history()

    def get_visible_stats(self) -> Tuple[int, int, int]:
        prims = 0
        verts = 0
        faces = 0
        for b in self.batches:
            if b.purpose in self.active_purposes:
                n_inst = getattr(b, "instance_count", 1)
                prims += n_inst
                verts += b.vertex_count * n_inst
                faces += b.face_count * n_inst
        for dw in self.draw_mode_wire_batches:
            if dw.purpose in self.active_purposes:
                prims += 1
        return prims, verts, faces

    @property
    def dome_rotation_y(self) -> float:
        return self.dome_rotation_euler[1]

    @dome_rotation_y.setter
    def dome_rotation_y(self, val: float):
        self.set_dome_rotation_euler((self.dome_rotation_euler[0], float(val), self.dome_rotation_euler[2]))

    def set_dome_rotation_euler(self, euler_deg: Tuple[float, float, float]):
        rx, ry, rz = float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2])
        self.dome_rotation_euler = (rx, ry, rz)
        rot_gf = (
            Gf.Rotation(Gf.Vec3d.XAxis(), rx)
            * Gf.Rotation(Gf.Vec3d.YAxis(), ry)
            * Gf.Rotation(Gf.Vec3d.ZAxis(), rz)
        )
        m3 = Gf.Matrix3d(rot_gf)
        self.dome_rotation_mat = np.array(m3.GetInverse(), dtype=np.float32)

    def set_dome_rotation_matrix_from_world(self, mat: np.ndarray):
        rot_3x3 = np.array(mat[:3, :3], dtype=np.float32)
        for c in range(3):
            norm = float(np.linalg.norm(rot_3x3[:, c]))
            if norm > 1e-6:
                rot_3x3[:, c] /= norm
        self.dome_rotation_mat = np.array(rot_3x3.T, dtype=np.float32)
        m = rot_3x3.T
        sy = math.sqrt(m[0, 0] * m[0, 0] + m[1, 0] * m[1, 0])
        if sy > 1e-6:
            rx = math.atan2(m[2, 1], m[2, 2])
            ry = math.atan2(-m[2, 0], sy)
            rz = math.atan2(m[1, 0], m[0, 0])
        else:
            rx = math.atan2(-m[1, 2], m[1, 1])
            ry = math.atan2(-m[2, 0], sy)
            rz = 0.0
        self.dome_rotation_euler = (math.degrees(rx), math.degrees(ry), math.degrees(rz))

    def clear(self, clear_gpu_cache: bool = True):
        self.batches.clear()
        self.light_batches.clear()
        self.draw_mode_wire_batches.clear()
        self.scene_lights.clear()
        self._bbox_mins = None
        self._bbox_maxs = None
        self._batch_index_by_path.clear()
        self._deforming_mesh_paths.clear()
        self._deforming_rest_pts.clear()
        self._deform_frame_cache.clear()
        self._deform_cache_bytes = 0
        self._deform_base_pts_cache.clear()
        self._deform_base_pts_bytes = 0
        self._gl_deformer.clear()
        self._reset_static_group_culling_state()
        self._scene_index.clear()
        self._has_animated_instancers: bool = False
        self._has_auto_subdiv_candidates = False
        self._skel_evaluator.clear()
        self.invalidate_mega_vbo()
        if clear_gpu_cache or len(self._gpu_mesh_cache) > 2500:
            self._pending_gpu_deletes.extend(self._gpu_mesh_cache.values())
            self._gpu_mesh_cache.clear()
        self.dome_texture_path = None
        self.dome_prim_path = None
        self.dome_intensity = 0.0
        self.dome_color = (1.0, 1.0, 1.0)
        self.dome_color_temp_tint = (1.0, 1.0, 1.0)
        self.dome_texture_format = 0
        self.dome_rotation_mat = np.eye(3, dtype=np.float32)
        self.dome_rotation_euler = (0.0, 0.0, 0.0)
        self.has_dome_light = False
        self.has_authored_lights = False
        self.total_prims = 0
        self.total_verts = 0
        self.total_faces = 0
        self._scene_revision = getattr(self, "_scene_revision", 0) + 1
        self._mat_ssbo_revision = -1
        self._mat_ssbo_show_tex = None
        self._prev_view_unj = None
        self._prev_proj_unj = None
        self._prev_vp_unj = None
        self._prev_hdr_valid = False
        self._ssgi_hist_valid = False
        self._ssr_hist_valid = False
        self._light_overlay_cache_sig = None
        self._light_pick_cache_sig = None
        self._shadow_slot_light_indices = [-1, -1, -1, -1]
        if clear_gpu_cache:
            self._material_ssbo.clear()
            self._light_ssbo.clear()
            self._mtlx_gbuf_manager.clear()
            self._delete_wire_overlay_buffers()
            self._delete_aux_gl_buffers()
            self._gl_deformer.dispose_gl()
            self._gl_culler.dispose_gl()
            self._flush_pending_gpu_deletes()
        self.invalidate_shadow_cache()

    def _delete_aux_gl_buffers(self):
        """Deletes shared LookDev auxiliary VAOs, VBOs, picking FBO/RBO/tex, and clears native batch dispatch cache."""
        vaos = []
        for vao_attr in ("_ssao_quad_vao", "_sky_vao", "_bbox_vao"):
            v = int(getattr(self, vao_attr, 0) or 0)
            if v:
                vaos.append(v)
                setattr(self, vao_attr, 0)
        if vaos:
            try:
                GL.glDeleteVertexArrays(len(vaos), vaos)
            except Exception as _exc:
                _LOGGER.debug("glDeleteVertexArrays aux cleanup failed: %s", _exc)
        vbos = []
        for vbo_attr in ("_ssao_quad_vbo", "_sky_vbo", "_bbox_vbo", "_instance_vbo"):
            v = int(getattr(self, vbo_attr, 0) or 0)
            if v:
                vbos.append(v)
                setattr(self, vbo_attr, 0)
        if vbos:
            try:
                GL.glDeleteBuffers(len(vbos), vbos)
            except Exception as _exc:
                _LOGGER.debug("glDeleteBuffers aux cleanup failed: %s", _exc)
        if hasattr(self, "_cleanup_picking_fbo_handles"):
            self._cleanup_picking_fbo_handles()
        if hasattr(self, "_cleanup_shadow_atlas_handles"):
            self._cleanup_shadow_atlas_handles()
        if _NATIVE is not None and hasattr(_NATIVE, "clear_gl_batch_dispatch_cache"):
            try:
                _NATIVE.clear_gl_batch_dispatch_cache()
            except Exception as _exc:
                _LOGGER.debug("clear_gl_batch_dispatch_cache failed: %s", _exc)

    def _delete_wire_overlay_buffers(self):
        for vbo_attr in ("_overlay_wire_vbo", "_light_overlay_vbo", "_pick_wire_vbo", "_light_pick_vbo"):
            vbo = int(getattr(self, vbo_attr, 0) or 0)
            if vbo:
                try:
                    GL.glDeleteBuffers(1, [vbo])
                except Exception as _exc:
                    _LOGGER.debug("glDeleteBuffers wire overlay cleanup failed: %s", _exc)
                setattr(self, vbo_attr, 0)
        for vao_attr in ("_overlay_wire_vao", "_light_overlay_vao", "_pick_wire_vao", "_light_pick_vao"):
            vao = int(getattr(self, vao_attr, 0) or 0)
            if vao:
                try:
                    GL.glDeleteVertexArrays(1, [vao])
                except Exception as _exc:
                    _LOGGER.debug("glDeleteVertexArrays wire overlay cleanup failed: %s", _exc)
                setattr(self, vao_attr, 0)
        self._light_overlay_cache_sig = None
        self._light_pick_cache_sig = None

    def invalidate_material_ssbo(self, clear_gpu: bool = True):
        """Invalidate cached MaterialSSBO signature and optionally delete GPU texture arrays & SSBO."""
        self._mat_ssbo_sig = None
        self._mat_ssbo_revision = -1
        self._mat_ssbo_show_tex = None
        if clear_gpu and hasattr(self, "_material_ssbo") and self._material_ssbo is not None:
            self._material_ssbo.clear()

    def release_lookdev_vram(self, release_arrays: bool = True, ctx_token: Optional[int] = None):
        """Releases heavy OpenGL LookDev FBOs, shadow atlas, MegaVBO/VAO/VBOs, culler, and texture arrays."""
        self._lookdev_vram_epoch = int(getattr(self, "_lookdev_vram_epoch", 0)) + 1
        self.release_lookdev_buffers()
        self.reset_temporal_history(reset_hdr=True)
        if getattr(self, "_shadow_fbo", 0):
            try:
                GL.glDeleteFramebuffers(1, [int(self._shadow_fbo)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteFramebuffers shadow cleanup failed: %s", _exc)
            self._shadow_fbo = 0
        if getattr(self, "_shadow_tex", 0):
            try:
                GL.glDeleteTextures([int(self._shadow_tex)])
            except Exception as _exc:
                _LOGGER.debug("glDeleteTextures shadow cleanup failed: %s", _exc)
            self._shadow_tex = 0
        self._shadow_atlas_alloc_size = 0
        self.invalidate_shadow_cache()

        self.invalidate_mega_vbo()
        if self._gpu_mesh_cache:
            self._pending_gpu_deletes.extend(self._gpu_mesh_cache.values())
            self._gpu_mesh_cache.clear()
        self._flush_pending_gpu_deletes()
        self._reset_static_group_culling_state()
        self.invalidate_material_ssbo(clear_gpu=True)
        self._mtlx_gbuf_manager.clear_context(ctx_token)
        self._light_ssbo.clear()
        self._delete_wire_overlay_buffers()
        self._delete_aux_gl_buffers()
        self._flush_pending_gpu_deletes()
        if release_arrays:
            TextureManager.clear_context_arrays(ctx_token)

    def cleanup_gl(self):
        """Full idempotent teardown of all OpenGL FBOs, buffers, culler/deformer state, and shader programs."""
        self.release_lookdev_vram(release_arrays=True)
        self.clear(clear_gpu_cache=True)
        self._gl_culler.dispose_gl()
        self._gl_deformer.dispose_gl()
        for sh_attr in (
            "pbr_shader",
            "sky_shader",
            "wire_shader",
            "thick_line_shader",
            "shadow_shader",
            "ssao_shader",
            "ssao_blur_shader",
            "fxaa_shader",
            "picking_shader",
            "picking_thick_line_shader",
            "outline_shader",
            "gbuf_opaque_shader",
            "gbuf_cutout_shader",
            "sky_gbuf_shader",
            "hdr_translucent_shader",
            "refract_backdepth_shader",
            "ssss_shader",
            "cluster_build_cs",
            "clustered_lighting_cs",
            "xegtao_cs",
            "xegtao_denoise_cs",
            "hiz_copy_cs",
            "hiz_ds_cs",
            "hiz_ssr_cs",
            "ssr_denoise_cs",
            "ssgi_cs",
            "ssgi_denoise_cs",
            "ssgi_atrous_cs",
            "hdr_composite_shader",
            "bloom_ds_shader",
            "bloom_up_shader",
            "gl_display_shader",
            "taa_shader",
        ):
            sh = getattr(self, sh_attr, None)
            if sh is not None and hasattr(sh, "dispose_gl"):
                sh.dispose_gl()
        self._flush_pending_gpu_deletes()
        self._mtlx_gbuf_manager.clear()
        if _NATIVE is not None and hasattr(_NATIVE, "clear_gl_batch_dispatch_cache"):
            try:
                _NATIVE.clear_gl_batch_dispatch_cache()
            except Exception as _exc:
                _LOGGER.debug("clear_gl_batch_dispatch_cache cleanup_gl failed: %s", _exc)

    def _reset_static_group_culling_state(self):
        self._gl_culler.clear()
        self._last_visible_cache = None
        self._active_unmuted_mask_sig = None
        self._active_unmuted_mask = None
        self._prev_model_synced_rev = None
        self._static_groups_sig = None
        self._static_group_proxies.clear()
        self._static_group_list.clear()
        self._static_group_member_set.clear()
        self._static_group_bbox_mins = None
        self._static_group_bbox_maxs = None

    def _get_active_unmuted_mask(self) -> np.ndarray:
        """Returns cached boolean mask (len(batches),) filtering active_purposes and locally_muted_prims."""
        sig = (
            int(getattr(self, "_scene_revision", 0)),
            frozenset(self.active_purposes),
            frozenset(self.locally_muted_prims),
            len(self.batches),
        )
        if sig == getattr(self, "_active_unmuted_mask_sig", None) and self._active_unmuted_mask is not None:
            return self._active_unmuted_mask
        active_purp = self.active_purposes
        is_muted = self._is_batch_locally_muted
        mask = np.fromiter(
            ((b.purpose in active_purp) and (not is_muted(b)) for b in self.batches),
            dtype=bool,
            count=len(self.batches),
        )
        self._active_unmuted_mask_sig = sig
        self._active_unmuted_mask = mask
        return mask

    def set_active_purposes(self, purposes: Set[str]):
        self.active_purposes = set(purposes) if purposes else {"default"}
        self.invalidate_shadow_cache()

    def set_locally_muted_prims(self, muted: Set[str]):
        cleaned = {p.rstrip("/") or "/" for p in (muted or set()) if p}
        if cleaned != self.locally_muted_prims:
            self.locally_muted_prims = cleaned
            self._muted_prefix_tuple = tuple((p.rstrip("/") + "/") for p in cleaned if p != "/")
            self._deform_frame_cache.clear()
            self._deform_cache_bytes = 0
            self._deform_base_pts_cache.clear()
            self._deform_base_pts_bytes = 0
            self.invalidate_mega_vbo()
            if self._deforming_mesh_paths and self._last_stage is not None:
                self.refresh_from_stage_at_time(self._last_stage, self._last_time_code)

    def _is_prim_locally_muted(self, prim_path: Optional[str]) -> bool:
        if not prim_path or not self.locally_muted_prims:
            return False
        if prim_path in self.locally_muted_prims or "/" in self.locally_muted_prims:
            return True
        return bool(self._muted_prefix_tuple and prim_path.startswith(self._muted_prefix_tuple))

    def _is_batch_locally_muted(self, batch: RenderPrimBatch) -> bool:
        if self._is_prim_locally_muted(batch.prim_path):
            return True
        if batch.prototype_path and self._is_prim_locally_muted(batch.prototype_path):
            return True
        return False

    def _get_effective_lights(self, ignore_lighting_mode: bool = False) -> Tuple[List[RenderLightInfo], bool, bool, float]:
        """Returns (effective_lights, has_authored, dome_active, dome_ibl_scale) respecting local mutes & DomeLight peaks."""
        if not ignore_lighting_mode and self.lighting_mode == "Default Lights":
            return [], False, False, 1.0
        eff_lights = [sl for sl in self.scene_lights if not self._is_prim_locally_muted(sl.prim_path)]
        dome_active = bool(
            self.has_dome_light
            and not self._is_prim_locally_muted(self.dome_prim_path)
        )
        ibl_scale = 1.0
        if dome_active and self.dome_texture_path and self.dome_intensity > 1e-6:
            fmt = int(getattr(self, "dome_texture_format", 0) or 0)
            if getattr(self, "_defer_uncached_dome_ibl", False):
                peaks, ibl_scale = TextureManager.peek_dome_peaks(
                    self.dome_texture_path,
                    dome_format=fmt,
                )
            else:
                peaks, ibl_scale = TextureManager.get_dome_peaks(
                    self.dome_texture_path,
                    dome_format=fmt,
                )
            if peaks:
                dome_to_world = self.dome_rotation_mat
                virt_lights: List[RenderLightInfo] = []
                for local_dir, p_col, p_mult in peaks:
                    w_to_l = dome_to_world @ np.array(local_dir, dtype=np.float32)
                    nrm = float(np.linalg.norm(w_to_l))
                    if nrm > 1e-6:
                        w_to_l = w_to_l / nrm
                    emit_dir = (-float(w_to_l[0]), -float(w_to_l[1]), -float(w_to_l[2]))
                    col = (
                        p_col[0] * self.dome_color[0],
                        p_col[1] * self.dome_color[1],
                        p_col[2] * self.dome_color[2],
                    )
                    virt_lights.append(
                        RenderLightInfo(
                            light_type=0,
                            position=(0.0, 0.0, 0.0),
                            direction=emit_dir,
                            color=col,
                            intensity=float(self.dome_intensity * p_mult),
                            prim_path=self.dome_prim_path or "__dome_virtual__",
                            is_dome_virtual=True,
                        )
                    )
                eff_lights = virt_lights + eff_lights
        has_authored = bool(eff_lights or dome_active)
        return eff_lights, has_authored, dome_active, float(ibl_scale)

    def get_render_mode_lights(self) -> Tuple[List[RenderLightInfo], bool, bool, float]:
        """Returns authored scene lights & dome ignoring OpenGL L-menu overrides."""
        return self._get_effective_lights(ignore_lighting_mode=True)

    @staticmethod
    def _read_lux_attr(prim: Usd.Prim, tc: Usd.TimeCode, attr_name: str, default: Any = None) -> Any:
        """Reads OpenUSD UsdLux `inputs:<name>` with fallback to legacy unprefixed `<name>` and schema default."""
        a_in = prim.GetAttribute(f"inputs:{attr_name}")
        if a_in and a_in.HasAuthoredValue():
            val = a_in.Get(tc)
            if val is not None:
                return val
        a_leg = prim.GetAttribute(attr_name)
        if a_leg and a_leg.HasValue():
            val = a_leg.Get(tc)
            if val is not None:
                return val
        if a_in and a_in.HasValue():
            val = a_in.Get(tc)
            if val is not None:
                return val
        return default

    @staticmethod
    def _compute_lux_raw_area_scale(
        l_type: int,
        size: Tuple[float, float],
        is_norm: bool,
        mpu: float,
        treat_as_point: bool = False,
        treat_as_line: bool = False,
    ) -> float:
        """Computes physical area / solid-angle / metersPerUnit multiplier unifying GL LTC, GL Analytic & OptiX."""
        mpu_eff = max(1e-4, min(100.0, float(mpu)))
        if l_type == 0:
            ang_deg = max(float(size[0]), 0.0)
            if is_norm or ang_deg <= 1e-4:
                return 1.0
            omega = 2.0 * math.pi * (1.0 - math.cos(0.5 * math.radians(min(ang_deg, 180.0))))
            omega_sun = 2.0 * math.pi * (1.0 - math.cos(0.5 * math.radians(0.53)))
            return max(omega / max(omega_sun, 1e-9), 1e-4)
        if is_norm:
            return 1.0 / (mpu_eff * mpu_eff)
        if l_type == 1:
            if treat_as_point or size[0] <= 1e-6:
                return 1.0 / (mpu_eff * mpu_eff)
            area = 4.0 * math.pi * (size[0] ** 2)
        elif l_type == 2:
            area = size[0] * size[1]
        elif l_type == 3:
            area = math.pi * (size[0] ** 2)
        elif l_type == 4:
            r_emit = (0.005 / mpu_eff) if (treat_as_line or size[0] <= 1e-6) else size[0]
            area = 2.0 * math.pi * r_emit * max(size[1], 1e-4)
        else:
            area = 1.0
        return max(area, 1e-6)

    def _extract_lux_world_xform_and_dims(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache: UsdGeom.XformCache,
        l_type: int,
    ) -> Tuple[np.ndarray, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float], float, bool, bool]:
        mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        pos = (float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
        r_vec = (float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2]))
        sx = float(np.linalg.norm(r_vec))
        right_vec = (r_vec[0] / sx, r_vec[1] / sx, r_vec[2] / sx) if sx > 1e-6 else (1.0, 0.0, 0.0)
        u_vec = (float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2]))
        sy = float(np.linalg.norm(u_vec))
        up_vec = (u_vec[0] / sy, u_vec[1] / sy, u_vec[2] / sy) if sy > 1e-6 else (0.0, 1.0, 0.0)
        d_vec = (-float(mat[2, 0]), -float(mat[2, 1]), -float(mat[2, 2]))
        sz = float(np.linalg.norm(d_vec))
        dir_vec = (d_vec[0] / sz, d_vec[1] / sz, d_vec[2] / sz) if sz > 1e-6 else (0.0, 0.0, -1.0)
        sx_eff, sy_eff, sz_eff = max(sx, 1e-6), max(sy, 1e-6), max(sz, 1e-6)

        treat_pt = False
        treat_line = False
        size = (1.0, 1.0)
        radius = 0.0
        if l_type == 0:
            ang = float(self._read_lux_attr(prim, tc, "angle", 0.53) or 0.53)
            size = (ang, 0.0)
            radius = ang
        elif l_type == 1:
            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.5) or 0.5)
            treat_pt = bool(self._read_lux_attr(prim, tc, "treatAsPoint", False))
            s_sph = (sx_eff * sy_eff * sz_eff) ** (1.0 / 3.0)
            r_w = 0.0 if treat_pt else (r_loc * s_sph)
            size = (r_w, 0.0)
            radius = r_w
        elif l_type == 2:
            w_loc = float(self._read_lux_attr(prim, tc, "width", 1.0) or 1.0)
            h_loc = float(self._read_lux_attr(prim, tc, "height", 1.0) or 1.0)
            w_w, h_w = w_loc * sx_eff, h_loc * sy_eff
            size = (w_w, h_w)
            radius = 0.5 * max(w_w, h_w)
        elif l_type == 3:
            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.5) or 0.5)
            r_w = r_loc * math.sqrt(sx_eff * sy_eff)
            size = (r_w, 0.0)
            radius = r_w
        elif l_type == 4:
            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.1) or 0.1)
            l_loc = float(self._read_lux_attr(prim, tc, "length", 1.0) or 1.0)
            treat_line = bool(self._read_lux_attr(prim, tc, "treatAsLine", False))
            l_w = l_loc * sx_eff
            r_w = 0.0 if treat_line else (r_loc * math.sqrt(sy_eff * sz_eff))
            size = (r_w, l_w)
            radius = r_w
        return mat, pos, right_vec, up_vec, dir_vec, size, radius, treat_pt, treat_line

    def _parse_light_prim(self, prim: Usd.Prim, tc: Usd.TimeCode, xform_cache: UsdGeom.XformCache, stage: Optional[Usd.Stage]) -> bool:
        """Extracts a DomeLight, PortalLight wireframe, or UsdLux light prim into scene_lights / light_batches."""
        if prim.IsA(UsdLux.DomeLight):
            self.has_dome_light = True
            self.has_authored_lights = True
            self.dome_prim_path = prim.GetPath().pathString
            tex_val = self._read_lux_attr(prim, tc, "texture:file", None)
            if tex_val:
                raw = tex_val.resolvedPath if hasattr(tex_val, "resolvedPath") and tex_val.resolvedPath else str(tex_val)
                if raw:
                    self.dome_texture_path = self._resolve_asset_path(stage, raw)
            fmt_raw = str(self._read_lux_attr(prim, tc, "texture:format", "latlong") or "latlong").strip().lower()
            if fmt_raw == "mirroredball":
                self.dome_texture_format = 1
            elif fmt_raw == "angular":
                self.dome_texture_format = 2
            else:
                self.dome_texture_format = 0
            intens_v = self._read_lux_attr(prim, tc, "intensity", 1.0)
            intens = float(intens_v) if intens_v is not None else 1.0
            exp = float(self._read_lux_attr(prim, tc, "exposure", 0.0) or 0.0)
            self.dome_intensity = intens * (2.0 ** exp)
            col = self._read_lux_attr(prim, tc, "color", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0)
            col_vec = [float(col[0]), float(col[1]), float(col[2])]
            ct_tint = (1.0, 1.0, 1.0)
            try:
                if bool(self._read_lux_attr(prim, tc, "enableColorTemperature", False)):
                    ct_val = float(self._read_lux_attr(prim, tc, "colorTemperature", 6500.0) or 6500.0)
                    bb = UsdLux.BlackbodyTemperatureAsRgb(ct_val)
                    ct_tint = (float(bb[0]), float(bb[1]), float(bb[2]))
                    col_vec = [col_vec[0] * ct_tint[0], col_vec[1] * ct_tint[1], col_vec[2] * ct_tint[2]]
            except Exception:
                ct_tint = (1.0, 1.0, 1.0)
            self.dome_color_temp_tint = ct_tint
            self.dome_color = (col_vec[0], col_vec[1], col_vec[2])

            mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            if mat.shape == (4, 4):
                self.set_dome_rotation_matrix_from_world(mat)
            wire = LightVisualizer.make_dome_light(1.0)
            pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
            self.light_batches.append(RenderLightBatch(
                prim_path=prim.GetPath().pathString,
                transform_matrix=mat,
                wire_lines=wire,
                light_type="DomeLight",
                color=self.dome_color,
                world_pos=pos,
            ))
            return True

        if prim.IsA(UsdLux.PortalLight):
            # PortalLight is a DomeLight guide in UsdLux specs — never emit independent scene light
            w_p = float(self._read_lux_attr(prim, tc, "width", 1.0) or 1.0)
            h_p = float(self._read_lux_attr(prim, tc, "height", 1.0) or 1.0)
            mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
            self.light_batches.append(RenderLightBatch(
                prim_path=prim.GetPath().pathString,
                transform_matrix=mat,
                wire_lines=LightVisualizer.make_rect_light(w_p, h_p),
                light_type="PortalLight",
                color=(0.35, 0.85, 0.95),
                world_pos=pos,
            ))
            return True

        l_type = None
        wire = None
        if prim.IsA(UsdLux.DistantLight):
            l_type = 0
            wire = LightVisualizer.make_distant_light(0.8)
        elif prim.IsA(UsdLux.SphereLight):
            l_type = 1
            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.5) or 0.5)
            treat_pt = bool(self._read_lux_attr(prim, tc, "treatAsPoint", False))
            wire = LightVisualizer.make_sphere_light(0.05 if treat_pt else r_loc)
        elif prim.IsA(UsdLux.RectLight):
            l_type = 2
            w_loc = float(self._read_lux_attr(prim, tc, "width", 1.0) or 1.0)
            h_loc = float(self._read_lux_attr(prim, tc, "height", 1.0) or 1.0)
            wire = LightVisualizer.make_rect_light(w_loc, h_loc)
        elif prim.IsA(UsdLux.DiskLight):
            l_type = 3
            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.5) or 0.5)
            wire = LightVisualizer.make_disk_light(r_loc)
        elif prim.IsA(UsdLux.CylinderLight):
            l_type = 4
            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.1) or 0.1)
            l_loc = float(self._read_lux_attr(prim, tc, "length", 1.0) or 1.0)
            treat_line = bool(self._read_lux_attr(prim, tc, "treatAsLine", False))
            wire = LightVisualizer.make_cylinder_light(0.015 if treat_line else r_loc, l_loc)

        if l_type is None:
            return False

        self.has_authored_lights = True
        mat, pos, right_vec, up_vec, dir_vec, size, radius, treat_pt, treat_line = self._extract_lux_world_xform_and_dims(
            prim, tc, xform_cache, l_type
        )
        i_val = self._read_lux_attr(prim, tc, "intensity", 1.0)
        intens = float(i_val) if i_val is not None else 1.0
        e_val = self._read_lux_attr(prim, tc, "exposure", 0.0)
        exp = float(e_val) if e_val is not None else 0.0
        is_norm = bool(self._read_lux_attr(prim, tc, "normalize", False))
        mpu = float(getattr(self, "stage_meters_per_unit", 1.0))
        raw_area_scale = self._compute_lux_raw_area_scale(l_type, size, is_norm, mpu, treat_pt, treat_line)
        eff_intens = (intens * (2.0 ** exp)) * raw_area_scale

        col = self._read_lux_attr(prim, tc, "color", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0)
        col_vec = [float(col[0]), float(col[1]), float(col[2])]
        ct_tint = (1.0, 1.0, 1.0)
        try:
            if bool(self._read_lux_attr(prim, tc, "enableColorTemperature", False)):
                ct_val = float(self._read_lux_attr(prim, tc, "colorTemperature", 6500.0) or 6500.0)
                bb = UsdLux.BlackbodyTemperatureAsRgb(ct_val)
                ct_tint = (float(bb[0]), float(bb[1]), float(bb[2]))
                col_vec = [col_vec[0] * ct_tint[0], col_vec[1] * ct_tint[1], col_vec[2] * ct_tint[2]]
        except Exception:
            ct_tint = (1.0, 1.0, 1.0)
        col_tuple = (col_vec[0], col_vec[1], col_vec[2])

        d_raw = self._read_lux_attr(prim, tc, "diffuse", 1.0)
        s_raw = self._read_lux_attr(prim, tc, "specular", 1.0)
        diff_mult = float(d_raw) if d_raw is not None else 1.0
        spec_mult = float(s_raw) if s_raw is not None else 1.0

        cast_shadows = bool(self._read_lux_attr(prim, tc, "shadow:enable", True))
        sc_raw = self._read_lux_attr(prim, tc, "shadow:color", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
        shadow_color = (float(sc_raw[0]), float(sc_raw[1]), float(sc_raw[2]))

        ca_raw = self._read_lux_attr(prim, tc, "shaping:cone:angle", 180.0)
        cone_angle = float(ca_raw) if ca_raw is not None else 180.0
        cs_raw = self._read_lux_attr(prim, tc, "shaping:cone:softness", 0.0)
        cone_softness = float(cs_raw) if cs_raw is not None else 0.0
        cf_raw = self._read_lux_attr(prim, tc, "shaping:focus", 0.0)
        cone_focus = max(0.0, float(cf_raw) if cf_raw is not None else 0.0)
        cft_raw = self._read_lux_attr(prim, tc, "shaping:focusTint", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
        cone_focus_tint = (float(cft_raw[0]), float(cft_raw[1]), float(cft_raw[2]))

        ies_file = None
        ies_val = self._read_lux_attr(prim, tc, "shaping:ies:file", None)
        if ies_val:
            ies_raw = ies_val.resolvedPath if hasattr(ies_val, "resolvedPath") and ies_val.resolvedPath else str(ies_val)
            if ies_raw:
                ies_file = self._resolve_asset_path(stage, ies_raw)

        tex_file = None
        if l_type == 2:
            rt_val = self._read_lux_attr(prim, tc, "texture:file", None)
            if rt_val:
                rt_raw = rt_val.resolvedPath if hasattr(rt_val, "resolvedPath") and rt_val.resolvedPath else str(rt_val)
                if rt_raw:
                    tex_file = self._resolve_asset_path(stage, rt_raw)

        self.scene_lights.append(
            RenderLightInfo(
                light_type=l_type,
                position=pos,
                direction=dir_vec,
                color=col_tuple,
                intensity=eff_intens,
                prim_path=prim.GetPath().pathString,
                right=right_vec,
                up=up_vec,
                size=size,
                radius=radius,
                cast_shadows=cast_shadows,
                shadow_color=shadow_color,
                cone_angle=cone_angle,
                cone_softness=cone_softness,
                cone_focus=cone_focus,
                cone_focus_tint=cone_focus_tint,
                diffuse=diff_mult,
                specular=spec_mult,
                texture_file=tex_file,
                ies_file=ies_file,
                treat_as_point=treat_pt,
                treat_as_line=treat_line,
                is_normalized=is_norm,
                raw_area_scale=raw_area_scale,
                color_temp_tint=ct_tint,
            )
        )

        if wire is not None:
            self.light_batches.append(RenderLightBatch(
                prim_path=prim.GetPath().pathString,
                transform_matrix=mat,
                wire_lines=wire,
                light_type=prim.GetTypeName(),
                color=col_tuple,
                world_pos=Gf.Vec3d(pos[0], pos[1], pos[2]),
            ))
        return True

    def refresh_lights_from_stage(self, stage: Optional[Usd.Stage], time_code: float = 0.0) -> bool:
        """Incrementally refreshes lights and dome settings in-place without rebuilding mesh geometry."""
        if stage is None:
            return False
        tc = Usd.TimeCode(time_code)
        try:
            has_authored_mpu = bool(
                hasattr(UsdGeom, "StageHasAuthoredMetersPerUnit")
                and UsdGeom.StageHasAuthoredMetersPerUnit(stage)
            )
            self.stage_meters_per_unit = (
                max(1e-4, min(100.0, float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)))
                if has_authored_mpu
                else 1.0
            )
        except Exception:
            self.stage_meters_per_unit = 1.0
        xform_cache = UsdGeom.XformCache(tc)
        self.scene_lights.clear()
        self.light_batches = [
            lb for lb in self.light_batches if lb.light_type in ("Camera", "Skeleton")
        ]
        self.dome_texture_path = None
        self.dome_prim_path = None
        self.dome_intensity = 0.0
        self.dome_color = (1.0, 1.0, 1.0)
        self.dome_color_temp_tint = (1.0, 1.0, 1.0)
        self.dome_texture_format = 0
        self.dome_rotation_mat = np.eye(3, dtype=np.float32)
        self.dome_rotation_euler = (0.0, 0.0, 0.0)
        self.has_dome_light = False
        self.has_authored_lights = False
        prim_range = iter(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
        for prim in prim_range:
            if not prim.IsActive():
                continue
            if prim.IsA(UsdGeom.Imageable):
                try:
                    if UsdGeom.Imageable(prim).ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                        prim_range.PruneChildren()
                        continue
                except Exception as _exc:
                    _LOGGER.debug("Light refresh visibility check failed on %s: %s", prim.GetPath(), _exc)
            self._parse_light_prim(prim, tc, xform_cache, stage)
        self._xform_revision = getattr(self, "_xform_revision", 0) + 1
        self.invalidate_shadow_cache()
        return True

    def try_adopt_light_only_stage(
        self,
        prev_stage: Optional[Usd.Stage],
        new_stage: Optional[Usd.Stage],
        time_code: float = 0.0,
    ) -> bool:
        """Adopts new_stage in-place when prev_stage -> new_stage differs only in UsdLux lights/containers."""
        if prev_stage is None or new_stage is None:
            return False
        try:
            from usd_composer.renderer.stage_diff import stages_differ_only_in_lights

            if not stages_differ_only_in_lights(
                prev_stage,
                new_stage,
                time_code=float(time_code),
                last_time_code=float(getattr(self, "_last_time_code", 0.0)),
            ):
                return False
        except Exception as _exc:
            _LOGGER.debug("stages_differ_only_in_lights failed: %s", _exc)
            return False
        self._last_stage = new_stage
        self._last_time_code = float(time_code)
        return self.refresh_lights_from_stage(new_stage, time_code)

    def try_incremental_stage_update(
        self, stage: Optional[Usd.Stage], time_code: float, dirty_bits: DirtyBits
    ) -> str:
        """Applies targeted incremental updates for DirtyBits; returns 'noop', 'incremental', or 'rebuild_needed'."""
        if stage is None or not self.batches:
            return "rebuild_needed"
        if dirty_bits == DirtyBits.NONE:
            return "noop"
        if dirty_bits & (DirtyBits.RESYNC | DirtyBits.TOPOLOGY | DirtyBits.MATERIAL | DirtyBits.VISIBILITY):
            return "rebuild_needed"
        if dirty_bits & DirtyBits.LIGHT:
            if not self.refresh_lights_from_stage(stage, time_code):
                return "rebuild_needed"
        if dirty_bits & DirtyBits.POINTS:
            if not self.refresh_from_stage_at_time(stage, time_code):
                return "rebuild_needed"
        elif dirty_bits & DirtyBits.XFORM:
            if not self.refresh_transforms_from_stage(stage, time_code):
                return "rebuild_needed"
        return "incremental"

    def _collect_muted_anim_paths(self, stage: Optional[Usd.Stage]) -> List[str]:
        if stage is None or not self.locally_muted_prims:
            return []
        muted: List[str] = []
        try:
            for p in stage.Traverse():
                if p.IsA(UsdSkel.Animation):
                    ps = p.GetPath().pathString
                    if self._is_prim_locally_muted(ps):
                        muted.append(ps)
        except Exception as _exc:
            _LOGGER.debug("Muted animation traversal failed: %s", _exc)
        return muted

    @staticmethod
    def _read_stage_meters_per_unit(stage: Optional[Usd.Stage]) -> float:
        if stage is None:
            return 1.0
        try:
            has_authored_mpu = bool(
                hasattr(UsdGeom, "StageHasAuthoredMetersPerUnit")
                and UsdGeom.StageHasAuthoredMetersPerUnit(stage)
            )
            if has_authored_mpu:
                return max(1e-4, min(100.0, float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)))
        except Exception as _exc:
            _LOGGER.debug("Stage metersPerUnit lookup failed: %s", _exc)
        return 1.0

    def rebuild_from_stage(self, stage: Optional[Usd.Stage], time_code: float = 0.0):
        self.clear(clear_gpu_cache=False)
        self.stage_rebuild_count += 1
        self._last_stage = stage
        self._last_time_code = float(time_code)
        self.stage_meters_per_unit = self._read_stage_meters_per_unit(stage)
        GprimBatchExtractor.default_subdiv_level = int(getattr(self, "subdiv_level", 0))
        GprimBatchExtractor.default_auto_subdiv_active = bool(getattr(self, "auto_subdiv_active", False))
        GprimBatchExtractor.default_enable_displacement = bool(getattr(self, "enable_displacement", True))
        GprimBatchExtractor.default_displacement_scale = float(getattr(self, "displacement_scale", 1.0))
        GprimBatchExtractor.default_adaptive_displacement = bool(getattr(self, "adaptive_displacement", True))
        GprimBatchExtractor.default_stage_meters_per_unit = float(self.stage_meters_per_unit)
        self._material_resolve_cache: Dict[str, Tuple[Tuple[float, float, float], float, float, Optional[str], Optional[str], Optional[str], Optional[str]]] = {}
        self._stage_material_resolver = MaterialResolver(material_cache=self._material_resolve_cache)
        self._stage_gprim_extractor: Optional[GprimBatchExtractor] = None
        self.last_dedup_stats = {}
        if not stage:
            return
        tc = Usd.TimeCode(time_code)
        eff_auto_lod = bool(getattr(self, "auto_lod_enabled", True)) and (
            str(getattr(self, "render_engine", "OpenGL")) != "RTX"
            or bool(getattr(self, "keep_lod_for_rtx", False))
        )
        lod_budget = max(100_000, int(getattr(self, "auto_lod_poly_budget", 8_000_000) or 8_000_000))
        lod_inst_budget = max(100_000, int(getattr(self, "auto_lod_instanced_budget", 24_000_000) or 24_000_000))
        if self.use_cpp_usd_extract and cpp_has_openusd() and _NATIVE is not None:
            tc_cpp = float("nan") if tc.IsDefault() else float(tc.GetValue())
            muted_anims = self._collect_muted_anim_paths(stage)
            try:
                with openusd_stage_cache_id(stage) as stage_id:
                    cpp_res = _NATIVE.usd_extract_stage_meshes(
                        int(stage_id),
                        tc_cpp,
                        [],
                        muted_anims,
                        True,
                        int(GprimBatchExtractor.default_subdiv_level),
                        bool(GprimBatchExtractor.default_auto_subdiv_active),
                        True,
                        bool(eff_auto_lod),
                        int(lod_budget),
                        25_000,
                        int(lod_inst_budget),
                    )
                    GprimBatchExtractor.default_auto_subdiv_budget_ok = bool(cpp_res.get("auto_budget_ok", True))
                    self.last_dedup_stats = dict(cpp_res.get("stats") or {})
                    self._cpp_mesh_map = cpp_res.get("meshes")
                    self._cpp_stage_id = int(stage_id)
                    try:
                        self._rebuild_from_stage_body(stage, tc)
                    finally:
                        self._cpp_mesh_map = None
                        self._cpp_stage_id = None
                        self._stage_gprim_extractor = None
                    return
            except Exception:
                self._cpp_mesh_map = None
                self._cpp_stage_id = None
                self._stage_gprim_extractor = None

        auto_budget_ok = True
        if GprimBatchExtractor.default_auto_subdiv_active and GprimBatchExtractor.default_subdiv_level < 0:
            cage_faces = 0
            for p_sub in stage.Traverse():
                if p_sub.IsA(UsdGeom.Mesh):
                    cnt_attr = UsdGeom.Mesh(p_sub).GetFaceVertexCountsAttr()
                    if cnt_attr and cnt_attr.HasValue():
                        c_arr = cnt_attr.Get(Usd.TimeCode(time_code))
                        if c_arr:
                            cage_faces += len(c_arr)
                            if cage_faces > 150000:
                                auto_budget_ok = False
                                break
        GprimBatchExtractor.default_auto_subdiv_budget_ok = auto_budget_ok
        self._rebuild_from_stage_body(stage, tc)

    def _rebuild_from_stage_body(self, stage: Usd.Stage, tc: Usd.TimeCode):
        try:
            self.stage_up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y")
        except Exception:
            self.stage_up_axis = "Y"
        try:
            has_authored_mpu = bool(
                hasattr(UsdGeom, "StageHasAuthoredMetersPerUnit")
                and UsdGeom.StageHasAuthoredMetersPerUnit(stage)
            )
            self.stage_meters_per_unit = (
                max(1e-4, min(100.0, float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)))
                if has_authored_mpu
                else 1.0
            )
        except Exception:
            self.stage_meters_per_unit = 1.0

        xform_cache = UsdGeom.XformCache(tc)
        bbox_cache = UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render, UsdGeom.Tokens.guide])

        prim_range = iter(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
        for prim in prim_range:
            if not prim.IsActive():
                continue

            if prim.IsA(UsdGeom.Imageable):
                try:
                    if UsdGeom.Imageable(prim).ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                        prim_range.PruneChildren()
                        continue
                except Exception as _exc:
                    _LOGGER.debug("Stage rebuild visibility check failed on %s: %s", prim.GetPath(), _exc)

            # 0. GeomModelAPI Draw Mode override (bounds, origin, cards)
            dm_mode = resolve_prim_draw_mode(prim, tc)
            if dm_mode is not None:
                dm_purpose = "default"
                if prim.IsA(UsdGeom.Imageable):
                    try:
                        dm_purpose = str(UsdGeom.Imageable(prim).ComputePurpose() or "default")
                    except Exception:
                        dm_purpose = "default"
                mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
                aligned = bbox_cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                if dm_mode == "origin":
                    bmin = aligned.GetMin() if not aligned.IsEmpty() else None
                    bmax = aligned.GetMax() if not aligned.IsEmpty() else None
                    self.draw_mode_wire_batches.append(
                        build_origin_wire_batch(prim, tc, bmin, bmax, mat, dm_purpose, self.compute_world_aabb)
                    )
                    self.total_prims += 1
                    prim_range.PruneChildren()
                    continue
                if not aligned.IsEmpty():
                    bmin, bmax = aligned.GetMin(), aligned.GetMax()
                    if dm_mode == "bounds":
                        self.draw_mode_wire_batches.append(
                            build_bounds_wire_batch(prim, tc, bmin, bmax, mat, dm_purpose, self.compute_world_aabb)
                        )
                        self.total_prims += 1
                        prim_range.PruneChildren()
                        continue
                    if dm_mode == "cards":
                        card_batches = build_cards_batches(
                            prim, tc, bmin, bmax, mat, dm_purpose, stage,
                            self._resolve_asset_path, self.compute_world_aabb,
                        )
                        if card_batches:
                            self.total_prims += 1
                            for cb in card_batches:
                                idx = len(self.batches)
                                self.batches.append(cb)
                                self._batch_index_by_path.setdefault(cb.prim_path, []).append(idx)
                                self.total_verts += cb.vertex_count
                                self.total_faces += cb.face_count
                        prim_range.PruneChildren()
                        continue

            # 0.5 USD Native Instancing (instanceable references -> shared PrototypePool)
            if prim.IsInstance():
                proto = prim.GetPrototype()
                if proto and proto.IsValid():
                    proto_key = proto.GetPath().pathString
                    inst_purpose = compute_prim_purpose(prim)
                    hidden_purposes = collect_hidden_purposes(prim, tc)
                    if not self._scene_index.has_prototype(proto_key):
                        proto_world = np.array(xform_cache.GetLocalToWorldTransform(proto), dtype=np.float64)
                        try:
                            proto_world_inv = np.linalg.inv(proto_world)
                        except Exception:
                            proto_world_inv = np.eye(4, dtype=np.float64)
                        templates = []
                        proto_range = iter(Usd.PrimRange(proto, Usd.TraverseInstanceProxies()))
                        for sub_prim in proto_range:
                            if not sub_prim.IsActive():
                                continue
                            if sub_prim.IsA(UsdGeom.Imageable):
                                sub_img = UsdGeom.Imageable(sub_prim)
                                if sub_img.ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                                    proto_range.PruneChildren()
                                    continue
                            if not sub_prim.IsA(UsdGeom.Gprim):
                                continue
                            sub_purpose = compute_prim_purpose(sub_prim)
                            if not is_purpose_visible(sub_prim, sub_purpose, tc):
                                continue
                            cpp_lookup_path = None
                            if self._cpp_mesh_map is not None:
                                try:
                                    rel = sub_prim.GetPath().MakeRelativePath(proto.GetPath())
                                    cpp_lookup_path = prim.GetPath().AppendPath(rel).pathString
                                except Exception:
                                    cpp_lookup_path = None
                            tmpl = self._extract_gprim_batch(
                                sub_prim, tc, xform_cache, bbox_cache, stage, sub_purpose,
                                cpp_prim_path=cpp_lookup_path,
                            )
                            if tmpl is None or len(tmpl.vertices) == 0:
                                continue
                            sub_world = np.array(xform_cache.GetLocalToWorldTransform(sub_prim), dtype=np.float64)
                            rel_mat = sub_world @ proto_world_inv
                            templates.append((tmpl, rel_mat))
                        self._scene_index.register_prototype(proto_key, templates)
                    inst_mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float32)
                    self._scene_index.add_native_instance(
                        proto_key=proto_key,
                        purpose=inst_purpose,
                        mat_override_key="",
                        inst_prim_path=prim.GetPath().pathString,
                        world_mat=inst_mat,
                        hidden_purposes=hidden_purposes,
                    )
                    prim_range.PruneChildren()
                    continue

            # 1. Parse UsdLux Lights
            if self._parse_light_prim(prim, tc, xform_cache, stage):
                continue

            # 1.5 Parse UsdGeom Cameras
            if prim.IsA(UsdGeom.Camera):
                cam_geom = UsdGeom.Camera(prim)
                fl = float(cam_geom.GetFocalLengthAttr().Get(tc) or 50.0)
                hap = float(cam_geom.GetHorizontalApertureAttr().Get(tc) or 20.955)
                vap = float(cam_geom.GetVerticalApertureAttr().Get(tc) or 15.2908)
                wire = LightVisualizer.make_camera_frustum(fl, hap, vap, sz=0.6)
                mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
                pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
                self.light_batches.append(RenderLightBatch(
                    prim_path=prim.GetPath().pathString,
                    transform_matrix=mat,
                    wire_lines=wire,
                    light_type="Camera",
                    color=(0.35, 0.82, 0.95),
                    world_pos=pos,
                ))
                continue

            if prim.IsA(UsdSkel.Skeleton):
                skel_wire = self._skel_evaluator.build_skeleton_wireframe(prim, tc)
                if skel_wire is not None and len(skel_wire) > 0:
                    mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
                    pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
                    self.light_batches.append(RenderLightBatch(
                        prim_path=prim.GetPath().pathString,
                        transform_matrix=mat,
                        wire_lines=skel_wire,
                        light_type="Skeleton",
                        color=(1.0, 0.85, 0.2),
                        world_pos=pos,
                    ))
                continue

            # 2. Geometry Prim Processing (PointInstancer & Gprim)
            if prim.IsA(UsdGeom.PointInstancer):
                img = UsdGeom.Imageable(prim)
                prim_purpose = "default"
                if img:
                    if img.ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                        prim_range.PruneChildren()
                        continue
                    try:
                        prim_purpose = str(img.ComputePurpose() or "default")
                    except Exception:
                        prim_purpose = "default"
                gprim_ext = GprimBatchExtractor(
                    self._get_material_resolver(),
                    self.mesh_cache,
                    compute_world_aabb_fn=self.compute_world_aabb,
                    subdiv_level=self.subdiv_level,
                    enable_displacement=self.enable_displacement,
                    displacement_scale=self.displacement_scale,
                    adaptive_displacement=self.adaptive_displacement,
                    cpp_meshes=self._cpp_mesh_map,
                    stage_meters_per_unit=self.stage_meters_per_unit,
                )
                pi_ext = PointInstancerExtractor(gprim_ext, stage_id=self._cpp_stage_id)
                try:
                    pi_api = UsdGeom.PointInstancer(prim)
                    if (
                        pi_api.GetPositionsAttr().GetNumTimeSamples() > 1
                        or pi_api.GetOrientationsAttr().GetNumTimeSamples() > 1
                        or pi_api.GetScalesAttr().GetNumTimeSamples() > 1
                        or pi_api.GetProtoIndicesAttr().GetNumTimeSamples() > 1
                    ):
                        self._has_animated_instancers = True
                except Exception as _exc:
                    _LOGGER.debug("PointInstancer animation detection failed on %s: %s", prim.GetPath(), _exc)
                inst_batches = pi_ext.extract_batches(prim, tc, xform_cache, bbox_cache, stage, prim_purpose)
                if getattr(gprim_ext, "_has_auto_subdiv_candidates", False):
                    self._has_auto_subdiv_candidates = True
                for b in inst_batches:
                    idx = len(self.batches)
                    self.batches.append(b)
                    self._batch_index_by_path.setdefault(b.prim_path, []).append(idx)
                    n_inst = getattr(b, "instance_count", 1)
                    self.total_prims += n_inst
                    self.total_verts += b.vertex_count * n_inst
                    self.total_faces += b.face_count * n_inst
                prim_range.PruneChildren()
                continue

            if not prim.IsA(UsdGeom.Gprim):
                continue

            img = UsdGeom.Imageable(prim)
            prim_purpose = "default"
            if img:
                if img.ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                    continue
                prim_purpose = compute_prim_purpose(prim)
                if not is_purpose_visible(prim, prim_purpose, tc):
                    continue

            batch = self._extract_gprim_batch(prim, tc, xform_cache, bbox_cache, stage, prim_purpose)
            if batch is not None and len(batch.vertices) > 0:
                idx = len(self.batches)
                self.batches.append(batch)
                self._batch_index_by_path.setdefault(batch.prim_path, []).append(idx)
                if prim.IsA(UsdGeom.Mesh):
                    try:
                        cpp_m = self._cpp_mesh_map.get(batch.prim_path) if self._cpp_mesh_map else None
                        if cpp_m is not None:
                            if cpp_m.get("has_points_time_samples") or cpp_m.get("is_skinned"):
                                self._deforming_mesh_paths.add(batch.prim_path)
                        elif (
                            UsdGeom.Mesh(prim).GetPointsAttr().GetNumTimeSamples() > 1
                            or self._skel_evaluator.is_skinned_mesh(prim)
                        ):
                            self._deforming_mesh_paths.add(batch.prim_path)
                    except Exception as _exc:
                        _LOGGER.debug("Deforming mesh detection failed on %s: %s", batch.prim_path, _exc)
                self.total_prims += 1
                self.total_verts += batch.vertex_count
                self.total_faces += batch.face_count

        for nb in self._scene_index.build_native_instance_batches():
            idx = len(self.batches)
            self.batches.append(nb)
            self._batch_index_by_path.setdefault(nb.prim_path, []).append(idx)
            if nb.instance_prim_paths:
                for ip in nb.instance_prim_paths:
                    if ip != nb.prim_path:
                        self._batch_index_by_path.setdefault(ip, []).append(idx)
            n_inst = getattr(nb, "instance_count", 1)
            self.total_prims += n_inst
            self.total_verts += nb.vertex_count * n_inst
            self.total_faces += nb.face_count * n_inst

        if self.batches:
            ext_cur = getattr(self, "_stage_gprim_extractor", None)
            if ext_cur is not None and getattr(ext_cur, "_has_auto_subdiv_candidates", False):
                self._has_auto_subdiv_candidates = True
            self._bbox_mins = np.array(
                [[float(b.world_bbox_min[0]), float(b.world_bbox_min[1]), float(b.world_bbox_min[2])] for b in self.batches],
                dtype=np.float32,
            )
            self._bbox_maxs = np.array(
                [[float(b.world_bbox_max[0]), float(b.world_bbox_max[1]), float(b.world_bbox_max[2])] for b in self.batches],
                dtype=np.float32,
            )

    def update_camera_batch(self, cam_path: str, mat: Optional[np.ndarray] = None, fl: Optional[float] = None, hap: Optional[float] = None, vap: Optional[float] = None):
        """Updates camera visualizer transform or frustum wireframe in-place without rebuilding geometry batches."""
        for lb in self.light_batches:
            if lb.prim_path == cam_path and lb.light_type == "Camera":
                if mat is not None:
                    lb.transform_matrix = mat
                    lb.world_pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
                if fl is not None or hap is not None or vap is not None:
                    c_fl = fl if fl is not None else 50.0
                    c_hap = hap if hap is not None else 20.955
                    c_vap = vap if vap is not None else 11.787
                    lb.wire_lines = LightVisualizer.make_camera_frustum(c_fl, c_hap, c_vap, sz=0.6)
                self._light_overlay_cache_sig = None
                self._light_pick_cache_sig = None
                break


    def _get_material_resolver(self) -> MaterialResolver:
        cache = getattr(self, "_material_resolve_cache", None)
        res = getattr(self, "_stage_material_resolver", None)
        if res is not None and getattr(res, "_material_resolve_cache", None) is cache:
            return res
        res = MaterialResolver(material_cache=cache)
        self._stage_material_resolver = res
        return res

    def _resolve_asset_path(self, stage: Optional[Usd.Stage], asset_path_str: str) -> str:
        return self._get_material_resolver()._resolve_asset_path(stage, asset_path_str)

    def _find_texture_file(
        self,
        shader_in: Optional[UsdShade.Input],
        tc: Usd.TimeCode,
        stage: Optional[Usd.Stage],
        visited: Optional[Set[str]] = None,
    ) -> Optional[str]:
        return self._get_material_resolver()._find_texture_file(shader_in, tc, stage, visited)

    def _resolve_material_and_textures(
        self, prim: Usd.Prim, tc: Usd.TimeCode, stage: Optional[Usd.Stage]
    ) -> Tuple[Tuple[float, float, float], float, float, Optional[str], Optional[str], Optional[str], Optional[str]]:
        return self._get_material_resolver()._resolve_material_and_textures(prim, tc, stage)

    def _get_gprim_extractor(self) -> GprimBatchExtractor:
        ext = getattr(self, "_stage_gprim_extractor", None)
        cur_mpu = float(getattr(self, "stage_meters_per_unit", 1.0))
        if (
            ext is not None
            and ext._cpp_meshes is self._cpp_mesh_map
            and abs(float(getattr(ext, "stage_meters_per_unit", 1.0)) - cur_mpu) < 1e-6
        ):
            return ext
        ext = GprimBatchExtractor(
            self._get_material_resolver(),
            self.mesh_cache,
            compute_world_aabb_fn=self.compute_world_aabb,
            skel_evaluator=self._skel_evaluator,
            subdiv_level=self.subdiv_level,
            enable_displacement=self.enable_displacement,
            displacement_scale=self.displacement_scale,
            adaptive_displacement=self.adaptive_displacement,
            cpp_meshes=self._cpp_mesh_map,
            stage_meters_per_unit=cur_mpu,
        )
        self._stage_gprim_extractor = ext
        return ext

    def _extract_gprim_batch(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        xform_cache,
        bbox_cache,
        stage: Optional[Usd.Stage],
        prim_purpose: str = "default",
        cpp_prim_path: Optional[str] = None,
    ) -> Optional[RenderPrimBatch]:
        return self._get_gprim_extractor()._extract_gprim_batch(
            prim, tc, xform_cache, bbox_cache, stage, prim_purpose, cpp_prim_path=cpp_prim_path
        )

    def update_deforming_mesh(
        self,
        prim_path: str,
        vertices: np.ndarray,
        smooth_normals: Optional[np.ndarray] = None,
        flat_normals: Optional[np.ndarray] = None,
        wire_vertices: Optional[np.ndarray] = None,
        local_bbox_min: Optional[Gf.Vec3d] = None,
        local_bbox_max: Optional[Gf.Vec3d] = None,
        tangents: Optional[np.ndarray] = None,
        tangent_signs: Optional[np.ndarray] = None,
    ) -> bool:
        """Updates a time-sampled / deforming mesh's vertices and normals in-place without full stage rebuild."""
        indices = self._batch_index_by_path.get(prim_path)
        if not indices or vertices is None:
            return False
        pts_arr = np.asarray(vertices, dtype=np.float32)
        for idx in indices:
            if idx >= len(self.batches):
                continue
            batch = self.batches[idx]
            if batch.vertices is None or pts_arr.shape != batch.vertices.shape:
                return False
            batch.vertices = pts_arr
            if smooth_normals is not None and batch.smooth_normals is not None:
                sn = np.asarray(smooth_normals, dtype=np.float32)
                if sn.shape == batch.smooth_normals.shape:
                    batch.smooth_normals = sn
            if flat_normals is not None and batch.flat_normals is not None:
                fn = np.asarray(flat_normals, dtype=np.float32)
                if fn.shape == batch.flat_normals.shape:
                    batch.flat_normals = fn
            if tangents is not None and batch.tangents is not None:
                tn = np.asarray(tangents, dtype=np.float32)
                if tn.shape == batch.tangents.shape:
                    batch.tangents = tn
                    if tangent_signs is not None and len(tangent_signs) == len(tn):
                        batch.tangent_signs = np.asarray(tangent_signs, dtype=np.float32)
            if wire_vertices is not None and batch.wire_vertices is not None:
                wv = np.asarray(wire_vertices, dtype=np.float32)
                if wv.shape == batch.wire_vertices.shape:
                    batch.wire_vertices = wv
            if local_bbox_min is not None and local_bbox_max is not None:
                batch.local_bbox_min = local_bbox_min
                batch.local_bbox_max = local_bbox_max
                if batch.transform_matrix is not None:
                    batch.world_bbox_min, batch.world_bbox_max = self.compute_world_aabb(
                        local_bbox_min, local_bbox_max, batch.transform_matrix
                    )
                    if self._bbox_mins is not None and idx < len(self._bbox_mins):
                        self._bbox_mins[idx] = (float(batch.world_bbox_min[0]), float(batch.world_bbox_min[1]), float(batch.world_bbox_min[2]))
                        self._bbox_maxs[idx] = (float(batch.world_bbox_max[0]), float(batch.world_bbox_max[1]), float(batch.world_bbox_max[2]))
            if idx in self._mega_batch_set:
                self._mega_excluded.add(idx)
            batch._gpu_deform_dirty_cpu = False
            if batch.gpu_buffers is not None and batch.gpu_buffers.uploaded:
                ok = batch.gpu_buffers.update_positions_normals(
                    batch.vertices,
                    batch.smooth_normals,
                    batch.flat_normals,
                    batch.wire_vertices,
                    tangents=batch.tangents if tangents is not None else None,
                    tangent_signs=batch.tangent_signs if tangents is not None else None,
                )
                if not ok:
                    self._pending_gpu_deletes.append(batch.gpu_buffers)
                    batch.gpu_buffers = None
        self._xform_revision = getattr(self, "_xform_revision", 0) + 1
        self.invalidate_shadow_cache()
        return True

    def sync_gpu_deformed_batches_to_cpu(self, stage: Optional[Usd.Stage], time_code: float) -> bool:
        """Synchronizes CPU batch arrays from the GPU-deformed pose before CPU BVH builds."""
        if stage is None or not self._deforming_mesh_paths:
            return True
        if not any(getattr(b, "_gpu_deform_dirty_cpu", False) for b in self.batches):
            return True
        return self.refresh_from_stage_at_time(stage, time_code, prefer_gpu_deform=False)

    def _get_deforming_base_points(
        self, prim: Usd.Prim, batch0: RenderPrimBatch, p_path: str, time_code: float, tc: Usd.TimeCode
    ) -> Optional[Tuple[np.ndarray, Gf.Vec3d, Gf.Vec3d]]:
        b_key = (p_path, float(time_code))
        cached_base = self._deform_base_pts_cache.get(b_key)
        if cached_base is not None:
            return cached_base
        mesh = UsdGeom.Mesh(prim)
        raw_pts = self._deforming_rest_pts.get(p_path)
        if raw_pts is None:
            pts_attr = mesh.GetPointsAttr()
            raw_pts = pts_attr.Get(tc)
            if pts_attr.GetNumTimeSamples() <= 1 and raw_pts is not None:
                self._deforming_rest_pts[p_path] = raw_pts
        if not raw_pts:
            return None
        if batch0.skel_path is not None:
            pts = self._skel_evaluator.compute_skinned_points(prim, tc, raw_pts)
            if pts is None:
                pts = raw_pts
        else:
            pts = raw_pts
        pts_np = np.ascontiguousarray(pts, dtype=np.float32)
        p_min = np.min(pts_np, axis=0)
        p_max = np.max(pts_np, axis=0)
        l_min = Gf.Vec3d(float(p_min[0]), float(p_min[1]), float(p_min[2]))
        l_max = Gf.Vec3d(float(p_max[0]), float(p_max[1]), float(p_max[2]))
        if self._deform_base_pts_bytes + pts_np.nbytes <= 268_435_456:  # 256 MB base pose cache
            self._deform_base_pts_cache[b_key] = (pts_np, l_min, l_max)
            self._deform_base_pts_bytes += pts_np.nbytes
        return pts_np, l_min, l_max

    def refresh_from_stage_at_time(
        self, stage: Usd.Stage, time_code: float = 0.0, prefer_gpu_deform: bool = False
    ) -> bool:
        """Fast-path for timeline scrubbing/playback: updates animated transforms and deforming meshes in-place."""
        self._last_stage = stage
        self._last_time_code = float(time_code)
        if not self.refresh_transforms_from_stage(stage, time_code):
            return False
        if not self._deforming_mesh_paths:
            return True
        tc = Usd.TimeCode(time_code)
        xform_cache = None
        bbox_cache = None
        mode = getattr(self, "_last_draw_mode", "Smooth Shaded")
        need_wire = "Wireframe" in mode
        need_flat = mode.startswith("Flat")
        need_smooth = not need_flat and mode != "Wireframe"
        sub_lvl = int(self.subdiv_level)
        eff_subdiv_active = (sub_lvl > 0) or (sub_lvl < 0 and bool(getattr(self, "auto_subdiv_active", False)))
        want_gpu = bool(prefer_gpu_deform)
        use_gpu_deform = want_gpu and self._gl_deformer.ensure_compiled()
        gpu_updated = False
        if (
            self.use_cpp_usd_extract
            and cpp_has_openusd()
            and _NATIVE is not None
            and len(self._deforming_mesh_paths) > 0
        ):
            missing_deform = [
                dp for dp in self._deforming_mesh_paths
                if (dp, float(time_code)) not in self._deform_base_pts_cache
            ]
            if missing_deform:
                try:
                    tc_cpp = float("nan") if tc.IsDefault() else float(tc.GetValue())
                    muted_anims = self._collect_muted_anim_paths(stage)
                    with openusd_stage_cache_id(stage) as stage_id:
                        skel_pts_map = _NATIVE.usd_extract_skinned_points(
                            int(stage_id), missing_deform, tc_cpp, muted_anims
                        )
                    for dp, (pts_np, mn_t, mx_t) in skel_pts_map.items():
                        if self._deform_base_pts_bytes + pts_np.nbytes <= 268_435_456:
                            self._deform_base_pts_cache[(dp, float(time_code))] = (
                                pts_np,
                                Gf.Vec3d(float(mn_t[0]), float(mn_t[1]), float(mn_t[2])),
                                Gf.Vec3d(float(mx_t[0]), float(mx_t[1]), float(mx_t[2])),
                            )
                            self._deform_base_pts_bytes += pts_np.nbytes
                except Exception as _exc:
                    _LOGGER.debug("Pre-populating deformed base points cache failed: %s", _exc)
        for p_path in list(self._deforming_mesh_paths):
            prim = stage.GetPrimAtPath(Sdf.Path(p_path))
            if not prim.IsValid() or not prim.IsActive():
                return False
            indices = self._batch_index_by_path.get(p_path)
            batch0 = self.batches[indices[0]] if indices and indices[0] < len(self.batches) else None
            topo_steps = getattr(batch0, "_deform_topo_steps", None) if batch0 is not None else None
            subdiv_scheme = (
                str(UsdGeom.Mesh(prim).GetSubdivisionSchemeAttr().Get() or "catmullClark")
                if prim.IsA(UsdGeom.Mesh)
                else "none"
            )
            batch_subdiv_active = eff_subdiv_active and (subdiv_scheme != "none")
            can_fast_gather = (
                batch0 is not None
                and batch0._tri_idx is not None
                and batch0._wire_idx is not None
                and (not batch_subdiv_active or (topo_steps is not None and len(topo_steps) > 0))
                and not (self.enable_displacement and getattr(batch0, "_deform_has_disp", False))
            )

            base_res = None
            if can_fast_gather and use_gpu_deform and indices:
                base_res = self._get_deforming_base_points(prim, batch0, p_path, time_code, tc)
                if base_res is None:
                    return False
                pts_np_base, l_min, l_max = base_res
                all_gpu_ok = True
                for idx in indices:
                    if idx >= len(self.batches):
                        continue
                    b = self.batches[idx]
                    buf = self._ensure_batch_gpu_buffers(b)
                    if buf is None or not self._gl_deformer.deform_batch(b, pts_np_base, need_wire=need_wire):
                        all_gpu_ok = False
                        break
                    b.local_bbox_min = l_min
                    b.local_bbox_max = l_max
                    if b.transform_matrix is not None:
                        m = b.transform_matrix
                        cx = 0.5 * (float(l_min[0]) + float(l_max[0]))
                        cy = 0.5 * (float(l_min[1]) + float(l_max[1]))
                        cz = 0.5 * (float(l_min[2]) + float(l_max[2]))
                        ex = 0.5 * (float(l_max[0]) - float(l_min[0]))
                        ey = 0.5 * (float(l_max[1]) - float(l_min[1]))
                        ez = 0.5 * (float(l_max[2]) - float(l_min[2]))
                        wcx = cx * float(m[0, 0]) + cy * float(m[1, 0]) + cz * float(m[2, 0]) + float(m[3, 0])
                        wcy = cx * float(m[0, 1]) + cy * float(m[1, 1]) + cz * float(m[2, 1]) + float(m[3, 1])
                        wcz = cx * float(m[0, 2]) + cy * float(m[1, 2]) + cz * float(m[2, 2]) + float(m[3, 2])
                        wex = abs(float(m[0, 0])) * ex + abs(float(m[1, 0])) * ey + abs(float(m[2, 0])) * ez
                        wey = abs(float(m[0, 1])) * ex + abs(float(m[1, 1])) * ey + abs(float(m[2, 1])) * ez
                        wez = abs(float(m[0, 2])) * ex + abs(float(m[1, 2])) * ey + abs(float(m[2, 2])) * ez
                        b.world_bbox_min = Gf.Vec3d(wcx - wex, wcy - wey, wcz - wez)
                        b.world_bbox_max = Gf.Vec3d(wcx + wex, wcy + wey, wcz + wez)
                        if self._bbox_mins is not None and idx < len(self._bbox_mins):
                            self._bbox_mins[idx] = (wcx - wex, wcy - wey, wcz - wez)
                            self._bbox_maxs[idx] = (wcx + wex, wcy + wey, wcz + wez)
                    if idx in self._mega_batch_set:
                        self._mega_excluded.add(idx)
                    b._gpu_deform_dirty_cpu = True
                if all_gpu_ok:
                    gpu_updated = True
                    continue

            mode_key = "W" if need_wire else ("F" if need_flat else "S")
            f_key = (p_path, float(time_code), mode_key, 1 if eff_subdiv_active else 0)
            cached_frame = self._deform_frame_cache.get(f_key)
            if cached_frame is not None:
                verts, smooth_norms, flat_norms, wire_verts, l_min, l_max = cached_frame
                if not self.update_deforming_mesh(
                    p_path,
                    verts,
                    smooth_normals=smooth_norms,
                    flat_normals=flat_norms,
                    wire_vertices=wire_verts,
                    local_bbox_min=l_min,
                    local_bbox_max=l_max,
                ):
                    return False
                continue

            if can_fast_gather:
                if base_res is None:
                    base_res = self._get_deforming_base_points(prim, batch0, p_path, time_code, tc)
                if base_res is None:
                    return False
                pts_np, l_min, l_max = base_res
                if eff_subdiv_active and topo_steps:
                    pts_np = GprimBatchExtractor.apply_subdiv_topo_positions(pts_np, topo_steps)
                if int(np.max(batch0._tri_idx)) < len(pts_np):
                    tri_idx = batch0._tri_idx
                    verts = pts_np[tri_idx]
                    wire_verts = pts_np[batch0._wire_idx] if need_wire else None

                    flat_norms = None
                    smooth_norms = None
                    if need_flat or need_smooth:
                        tris = verts.reshape(-1, 3, 3)
                        e1 = tris[:, 1] - tris[:, 0]
                        e2 = tris[:, 2] - tris[:, 0]
                        fn = np.empty_like(e1)
                        fn[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
                        fn[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
                        fn[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                        if getattr(batch0, "_deform_is_lh", False):
                            fn = -fn
                        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
                        fn_len[fn_len < 1e-8] = 1.0
                        fn /= fn_len
                        fn3 = np.repeat(fn, 3, axis=0)
                        if need_flat:
                            flat_norms = fn3
                        if need_smooth:
                            n_pts = len(pts_np)
                            v_norms = np.column_stack([
                                np.bincount(tri_idx, weights=fn3[:, 0], minlength=n_pts),
                                np.bincount(tri_idx, weights=fn3[:, 1], minlength=n_pts),
                                np.bincount(tri_idx, weights=fn3[:, 2], minlength=n_pts),
                            ]).astype(np.float32)
                            vn_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
                            vn_len[vn_len < 1e-8] = 1.0
                            v_norms /= vn_len
                            smooth_norms = v_norms[tri_idx]

                    item_bytes = verts.nbytes + (smooth_norms.nbytes if smooth_norms is not None else 0) + (flat_norms.nbytes if flat_norms is not None else 0)
                    if self._deform_cache_bytes + item_bytes <= 402_653_184:  # 384 MB playback cache
                        self._deform_frame_cache[f_key] = (verts, smooth_norms, flat_norms, wire_verts, l_min, l_max)
                        self._deform_cache_bytes += item_bytes
                    if not self.update_deforming_mesh(
                        p_path,
                        verts,
                        smooth_normals=smooth_norms,
                        flat_normals=flat_norms,
                        wire_vertices=wire_verts,
                        local_bbox_min=l_min,
                        local_bbox_max=l_max,
                    ):
                        return False
                    continue

            if xform_cache is None:
                xform_cache = UsdGeom.XformCache(tc)
                bbox_cache = UsdGeom.BBoxCache(tc, includedPurposes=[UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
            fresh = self._extract_gprim_batch(prim, tc, xform_cache, bbox_cache, stage)
            if fresh is None:
                return False
            item_bytes = fresh.vertices.nbytes + (fresh.smooth_normals.nbytes if fresh.smooth_normals is not None else 0) + (fresh.flat_normals.nbytes if fresh.flat_normals is not None else 0)
            if self._deform_cache_bytes + item_bytes <= 402_653_184:
                self._deform_frame_cache[f_key] = (
                    fresh.vertices,
                    fresh.smooth_normals,
                    fresh.flat_normals,
                    fresh.wire_vertices if need_wire else None,
                    fresh.local_bbox_min,
                    fresh.local_bbox_max,
                )
                self._deform_cache_bytes += item_bytes
            if not self.update_deforming_mesh(
                p_path,
                fresh.vertices,
                smooth_normals=fresh.smooth_normals,
                flat_normals=fresh.flat_normals,
                wire_vertices=fresh.wire_vertices,
                local_bbox_min=fresh.local_bbox_min,
                local_bbox_max=fresh.local_bbox_max,
                tangents=fresh.tangents,
                tangent_signs=getattr(fresh, "tangent_signs", None),
            ):
                return False
        if gpu_updated:
            self._xform_revision = getattr(self, "_xform_revision", 0) + 1
            self.invalidate_shadow_cache()
        return True

    _IDENTITY_4X4_F32 = np.eye(4, dtype=np.float32).ravel()
    _IDENTITY_3X3_F32 = np.eye(3, dtype=np.float32).ravel()


    @staticmethod
    def _collect_group_matrices(group: List[RenderPrimBatch]) -> Optional[np.ndarray]:
        if len(group) == 1 and getattr(group[0], "instance_matrices", None) is None:
            return None
        chunks = [
            b.instance_matrices
            if getattr(b, "instance_matrices", None) is not None
            else np.asarray(b.transform_matrix, dtype=np.float32).reshape(1, 4, 4)
            for b in group
        ]
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    @staticmethod
    def _is_batch_translucent(batch: RenderPrimBatch) -> bool:
        if bool(getattr(batch, "alpha_cutout", False)):
            return False
        opacity = float(getattr(batch, "opacity", 1.0))
        trans = float(getattr(batch, "transmission", 0.0))
        if opacity < 0.99 or trans > 0.01:
            return True
        if bool(getattr(batch, "opacity_tex_path", None)):
            return True
        return False

    def _is_batch_mtlx_gbuf(self, batch: RenderPrimBatch) -> bool:
        """Returns True if batch should be drawn via per-topology MaterialX GLSL G-Buffer shader."""
        if not getattr(self, "enable_mtlx_gbuffer", True) or not self.show_textures:
            return False
        if self._is_batch_translucent(batch):
            return False
        if bool(getattr(batch, "udim_tiles", None)):
            return False
        mat_ir = getattr(batch, "material_ir", None)
        if mat_ir is None:
            return False
        topo_hash = str(getattr(mat_ir, "mtlx_topology_hash", "") or "")
        mtlx_xml = str(getattr(mat_ir, "mtlx_xml", "") or "")
        if not topo_hash or not mtlx_xml:
            return False
        tex_map = getattr(mat_ir, "mtlx_texture_paths", None)
        if tex_map:
            for tinfo in tex_map.values():
                if not tinfo:
                    continue
                if tinfo.get("udim_tiles"):
                    return False
                raw_s = str(tinfo.get("raw") or "")
                path_s = str(tinfo.get("path") or "")
                if "<udim>" in raw_s.lower() or "%(udim)" in raw_s.lower() or "<udim>" in path_s.lower() or "%(udim)" in path_s.lower():
                    return False
        ctx_tok = _current_gl_ctx_id()
        if ctx_tok:
            is_cut = bool(getattr(batch, "alpha_cutout", False) or getattr(batch, "opacity_tex_path", None))
            if self._mtlx_gbuf_manager.is_failed(ctx_tok, topo_hash, is_cut):
                return False
        return True

    def _describe_mtlx_gl_fallback(
        self,
        batch: RenderPrimBatch,
        mat_ir: Any,
        ctx_tok: int,
        is_cut: bool,
    ) -> Optional[str]:
        if mat_ir is None:
            return None
        if not getattr(self, "enable_mtlx_gbuffer", True):
            return "MaterialX GBuffer ShaderGen disabled; using Deferred PBR GL fallback"
        if not self.show_textures:
            return None
        if self._is_batch_translucent(batch):
            return "Translucent MaterialX uses HDRTranslucent GL fallback"
        if bool(getattr(batch, "udim_tiles", None)):
            return "UDIM MaterialX textures use Deferred PBR GL fallback"
        tex_map = getattr(mat_ir, "mtlx_texture_paths", None)
        if tex_map:
            for tinfo in tex_map.values():
                if not tinfo:
                    continue
                raw_s = str(tinfo.get("raw") or "").lower()
                path_s = str(tinfo.get("path") or "").lower()
                if tinfo.get("udim_tiles") or "<udim>" in raw_s or "%(udim)" in raw_s or "<udim>" in path_s or "%(udim)" in path_s:
                    return "UDIM MaterialX textures use Deferred PBR GL fallback"
        topo_hash = str(getattr(mat_ir, "mtlx_topology_hash", "") or "")
        if topo_hash and self._mtlx_gbuf_manager.is_failed(ctx_tok, topo_hash, is_cut):
            err = self._mtlx_gbuf_manager.get_error(ctx_tok, topo_hash, is_cut) or "GLSL compile failed"
            return f"MaterialX GLSL ShaderGen fallback: {err}"
        return None

    def _draw_pbr_batch_groups(
        self,
        groups,
        is_flat: bool,
        state: dict,
        two_pass_cull: bool = False,
        frustum_planes: Optional[np.ndarray] = None,
    ) -> None:
        """Draws batched/instanced RenderPrimBatch groups through PBRShader with redundant-state caching."""
        sh = self.pbr_shader
        group_list = list(groups)
        indirect_map: Dict[int, Tuple[int, int]] = {}
        if frustum_planes is not None and hasattr(GL, "glDrawArraysIndirect"):
            batch_begun = False
            for g in group_list:
                if len(g) == 1:
                    rep_g = g[0]
                    im = getattr(rep_g, "instance_matrices", None)
                    gb = rep_g.gpu_buffers
                    if im is not None and len(im) >= 32 and gb is not None:
                        if not batch_begun:
                            if not self._gl_culler.begin_cull_batch(frustum_planes, min_px_radius=0.0):
                                break
                            batch_begun = True
                        res = self._gl_culler.dispatch_cull(rep_g, gb.vertex_count)
                        if res is not None:
                            indirect_map[id(rep_g)] = res
            if batch_begun:
                self._gl_culler.finish_cull_batch()
                GL.glUseProgram(sh.program)

        for group in group_list:
            rep = group[0]
            gpu_buf = rep.gpu_buffers
            if gpu_buf is None:
                continue

            if rep.base_color != state["base_color"]:
                GL.glUniform3f(sh.loc_base_color, *rep.base_color)
                state["base_color"] = rep.base_color
            if rep.roughness != state["roughness"]:
                GL.glUniform1f(sh.loc_roughness, rep.roughness)
                state["roughness"] = rep.roughness
            if rep.metallic != state["metallic"]:
                GL.glUniform1f(sh.loc_metallic, rep.metallic)
                state["metallic"] = rep.metallic

            op_v = float(getattr(rep, "opacity", 1.0))
            tr_v = float(getattr(rep, "transmission", 0.0))
            tc_v = tuple(getattr(rep, "transmission_color", (1.0, 1.0, 1.0)))
            ior_v = float(getattr(rep, "ior", 1.5))
            sss_v = float(getattr(rep, "subsurface", 0.0))
            sc_v = tuple(getattr(rep, "subsurface_color", rep.base_color))

            if sh.loc_opacity != -1 and op_v != state["opacity"]:
                GL.glUniform1f(sh.loc_opacity, op_v)
                state["opacity"] = op_v
            if sh.loc_transmission != -1 and tr_v != state["transmission"]:
                GL.glUniform1f(sh.loc_transmission, tr_v)
                state["transmission"] = tr_v
            if sh.loc_transmission_color != -1 and tc_v != state["trans_color"]:
                GL.glUniform3f(sh.loc_transmission_color, float(tc_v[0]), float(tc_v[1]), float(tc_v[2]))
                state["trans_color"] = tc_v
            if sh.loc_ior != -1 and ior_v != state["ior"]:
                GL.glUniform1f(sh.loc_ior, ior_v)
                state["ior"] = ior_v
            if sh.loc_subsurface != -1 and sss_v != state["subsurface"]:
                GL.glUniform1f(sh.loc_subsurface, sss_v)
                state["subsurface"] = sss_v
            if sh.loc_subsurface_color != -1 and sc_v != state["sss_color"]:
                GL.glUniform3f(sh.loc_subsurface_color, float(sc_v[0]), float(sc_v[1]), float(sc_v[2]))
                state["sss_color"] = sc_v

            diff_id = (TextureManager.get_texture(rep.diffuse_tex_path) or 0) if (self.show_textures and rep.diffuse_tex_path) else 0
            norm_id = (TextureManager.get_texture(rep.normal_tex_path) or 0) if (self.show_textures and rep.normal_tex_path) else 0
            rough_id = (TextureManager.get_texture(rep.roughness_tex_path) or 0) if (self.show_textures and rep.roughness_tex_path) else 0
            metal_id = (TextureManager.get_texture(rep.metallic_tex_path) or 0) if (self.show_textures and rep.metallic_tex_path) else 0
            op_tex_path = getattr(rep, "opacity_tex_path", None)
            opacity_id = (TextureManager.get_texture(op_tex_path) or 0) if (self.show_textures and op_tex_path) else 0

            if diff_id != state["diff_id"]:
                if diff_id:
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, diff_id)
                    GL.glUniform1i(sh.loc_has_diffuse, 1)
                else:
                    GL.glUniform1i(sh.loc_has_diffuse, 0)
                state["diff_id"] = diff_id
            if diff_id:
                srgb_i = 1 if rep.diffuse_is_srgb else 0
                if srgb_i != state["srgb"]:
                    GL.glUniform1i(sh.loc_diffuse_is_srgb, srgb_i)
                    state["srgb"] = srgb_i
                if rep.diffuse_colorspace != state["cs"]:
                    GL.glUniform1i(sh.loc_diffuse_colorspace, rep.diffuse_colorspace)
                    state["cs"] = rep.diffuse_colorspace

            if norm_id != state["norm_id"]:
                if norm_id:
                    GL.glActiveTexture(GL.GL_TEXTURE1)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, norm_id)
                    GL.glUniform1i(sh.loc_has_normal, 1)
                else:
                    GL.glUniform1i(sh.loc_has_normal, 0)
                state["norm_id"] = norm_id

            if rough_id != state["rough_id"]:
                if rough_id:
                    GL.glActiveTexture(GL.GL_TEXTURE2)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, rough_id)
                    GL.glUniform1i(sh.loc_has_roughness, 1)
                else:
                    GL.glUniform1i(sh.loc_has_roughness, 0)
                state["rough_id"] = rough_id

            if metal_id != state["metal_id"]:
                if metal_id:
                    GL.glActiveTexture(GL.GL_TEXTURE3)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, metal_id)
                    GL.glUniform1i(sh.loc_has_metallic, 1)
                else:
                    GL.glUniform1i(sh.loc_has_metallic, 0)
                state["metal_id"] = metal_id

            if opacity_id != state["opacity_id"]:
                if sh.loc_has_opacity != -1:
                    if opacity_id:
                        GL.glActiveTexture(GL.GL_TEXTURE7)
                        GL.glBindTexture(GL.GL_TEXTURE_2D, opacity_id)
                        GL.glUniform1i(sh.loc_has_opacity, 1)
                    else:
                        GL.glUniform1i(sh.loc_has_opacity, 0)
                state["opacity_id"] = opacity_id

            if getattr(sh, "loc_normal_scale", -1) != -1:
                GL.glUniform1f(sh.loc_normal_scale, float(getattr(rep, "normal_scale", 1.0)))
            if getattr(sh, "loc_base_remap", -1) != -1:
                GL.glUniform4f(sh.loc_base_remap, *getattr(rep, "base_remap", (0.0, 1.0, 0.0, 1.0)))
            if getattr(sh, "loc_base_gamma", -1) != -1:
                GL.glUniform1f(sh.loc_base_gamma, float(getattr(rep, "base_gamma", 1.0)))
            if getattr(sh, "loc_rough_remap", -1) != -1:
                GL.glUniform4f(sh.loc_rough_remap, *getattr(rep, "rough_remap", (0.0, 1.0, 0.0, 1.0)))
            if getattr(sh, "loc_rough_gamma", -1) != -1:
                GL.glUniform1f(sh.loc_rough_gamma, float(getattr(rep, "rough_gamma", 1.0)))
            if getattr(sh, "loc_rough_gamma_encode", -1) != -1:
                GL.glUniform1i(sh.loc_rough_gamma_encode, 1 if getattr(rep, "rough_gamma_encode", False) else 0)
            if getattr(sh, "loc_rough_is_srgb", -1) != -1:
                GL.glUniform1i(sh.loc_rough_is_srgb, 1 if getattr(rep, "rough_is_srgb", False) else 0)

            ac_i = 1 if rep.alpha_cutout else 0
            if sh.loc_alpha_cutout != -1 and ac_i != state["alpha_cutout"]:
                GL.glUniform1i(sh.loc_alpha_cutout, ac_i)
                state["alpha_cutout"] = ac_i

            vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
            if vao != state["vao"]:
                GL.glBindVertexArray(vao)
                state["vao"] = vao

            def _emit_draw():
                ind = indirect_map.get(id(rep)) if len(group) == 1 else None
                if ind is not None:
                    culled_vbo, cmd_buf = ind
                    GL.glUniform1i(sh.loc_use_instancing, 1)
                    self._bind_instance_vbo_handle(culled_vbo)
                    GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, cmd_buf)
                    GL.glDrawArraysIndirect(GL.GL_TRIANGLES, None)
                    GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, 0)
                    self._unbind_instance_attribs()
                    return
                inst_mats = self._collect_group_matrices(group)
                if inst_mats is not None and len(inst_mats) > 0:
                    GL.glUniform1i(sh.loc_use_instancing, 1)
                    self._bind_instance_vbo(inst_mats)
                    GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(inst_mats))
                    self._unbind_instance_attribs()
                else:
                    GL.glUniform1i(sh.loc_use_instancing, 0)
                    m_f32 = rep._model_f32 if rep._model_f32 is not None else rep.transform_matrix.astype(np.float32).flatten()
                    n_f32 = rep._norm_f32 if rep._norm_f32 is not None else (
                        rep.normal_matrix.flatten() if rep.normal_matrix is not None else compute_normal_matrix(rep.transform_matrix).flatten()
                    )
                    GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, m_f32)
                    GL.glUniformMatrix3fv(sh.loc_norm_mat, 1, GL.GL_FALSE, n_f32)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)

            if two_pass_cull:
                # Two-pass back-then-front draw ensures double-sided & curved glass blends back faces before front faces
                GL.glEnable(GL.GL_CULL_FACE)
                GL.glFrontFace(GL.GL_CW if bool(getattr(rep, "is_cw", False)) else GL.GL_CCW)
                GL.glCullFace(GL.GL_FRONT)
                _emit_draw()
                GL.glCullFace(GL.GL_BACK)
                _emit_draw()
                GL.glFrontFace(GL.GL_CCW)
                GL.glDisable(GL.GL_CULL_FACE)
            else:
                _emit_draw()

    def _flush_pending_gpu_deletes(self):
        if self._pending_gpu_deletes:
            for buf in self._pending_gpu_deletes:
                buf.dispose()
            self._pending_gpu_deletes.clear()
        if self._pending_mega_deletes:
            for vaos, vbos in self._pending_mega_deletes:
                try:
                    if vaos:
                        GL.glDeleteVertexArrays(len(vaos), vaos)
                    if vbos:
                        GL.glDeleteBuffers(len(vbos), vbos)
                except Exception as _exc:
                    _LOGGER.debug("Pending mega VBO delete failed: %s", _exc)
            self._pending_mega_deletes.clear()

    def _ensure_material_ssbo(self) -> int:
        # Include lightweight mutable scalar signature so direct batch property edits (e.g. rough_gamma, roughness) invalidate SSBO
        prop_sig = (
            self._scene_revision,
            bool(self.show_textures),
            len(self.batches),
            tuple(
                (
                    b.roughness,
                    b.metallic,
                    b.rough_gamma,
                    b.base_gamma,
                    b.base_color,
                    b.coat_weight,
                    b.coat_roughness,
                    b.specular_weight,
                    b.emission_weight,
                    b.emission_color,
                    getattr(b, "emission_tex_path", None),
                )
                for b in self.batches
            ) if len(self.batches) <= 1024 else self._xform_revision,
        )
        if getattr(self, "_mat_ssbo_sig", None) != prop_sig:
            if self._mat_ssbo_show_tex is not None and self._mat_ssbo_show_tex != bool(self.show_textures):
                self.invalidate_mega_vbo()
            self._material_ssbo.build_and_upload(self.batches, show_textures=self.show_textures)
            self._mat_ssbo_revision = self._scene_revision
            self._mat_ssbo_show_tex = bool(self.show_textures)
            self._mat_ssbo_sig = prop_sig
        return self._material_ssbo._ssbo

    def _ensure_mega_vbo(self):
        """Bakes unique static untextured & bucketed textured batches into a world-space Mega-VBO/VAO for glMultiDrawArrays."""
        if self._mega_built:
            return
        self._mega_built = True
        geom_counts: Dict[str, int] = {}
        for b in self.batches:
            gk = getattr(b, "geom_key", None)
            if gk:
                geom_counts[gk] = geom_counts.get(gk, 0) + 1
        eligible_indices = []
        baked_vert_budget = 0
        max_baked_verts = 8_000_000
        for i, b in enumerate(self.batches):
            if (
                i in self._mega_excluded
                or getattr(b, "instance_matrices", None) is not None
                or b.prim_path in self._deforming_mesh_paths
                or self._is_batch_locally_muted(b)
                or self._is_batch_translucent(b)
                or self._is_batch_mtlx_gbuf(b)
            ):
                continue
            vc_i = int(len(b.vertices))
            if vc_i <= 0 or vc_i > 120000:
                continue
            if geom_counts.get(getattr(b, "geom_key", ""), 0) > 1:
                continue
            if baked_vert_budget + vc_i > max_baked_verts:
                continue
            eligible_indices.append(i)
            baked_vert_budget += vc_i
        if len(eligible_indices) < 4:
            return
        try:
            self._ensure_material_ssbo()
            pos_list, sn_list, fn_list, uv_list, tan_list, col_list, mat_id_list = [], [], [], [], [], [], []
            group_buckets: Dict[Tuple[float, float], Tuple[List[int], List[int], List[int]]] = {}
            all_indices, all_firsts, all_counts = [], [], []
            tex_opaque_tmp: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
            tex_cutout_tmp: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
            cursor = 0
            for idx in eligible_indices:
                b = self.batches[idx]
                m4 = b.transform_matrix.astype(np.float32)
                nm = b.normal_matrix if b.normal_matrix is not None else compute_normal_matrix(m4)

                v_w = np.ascontiguousarray(b.vertices @ m4[:3, :3] + m4[3, :3], dtype=np.float32)
                sn_w = b.smooth_normals @ nm
                sn_len = np.linalg.norm(sn_w, axis=1, keepdims=True)
                sn_len[sn_len < 1e-8] = 1.0
                sn_w = np.ascontiguousarray(sn_w / sn_len, dtype=np.float32)

                fn_w = b.flat_normals @ nm
                fn_len = np.linalg.norm(fn_w, axis=1, keepdims=True)
                fn_len[fn_len < 1e-8] = 1.0
                fn_w = np.ascontiguousarray(fn_w / fn_len, dtype=np.float32)

                tan_w = b.tangents @ nm
                tan_len = np.linalg.norm(tan_w, axis=1, keepdims=True)
                tan_len[tan_len < 1e-8] = 1.0
                tan_w = np.ascontiguousarray(tan_w / tan_len, dtype=np.float32)
                signs = (
                    np.asarray(b.tangent_signs, dtype=np.float32).reshape(-1, 1)
                    if getattr(b, "tangent_signs", None) is not None and len(b.tangent_signs) == len(tan_w)
                    else np.ones((len(tan_w), 1), dtype=np.float32)
                )
                tan4_w = np.ascontiguousarray(np.hstack([tan_w, signs]), dtype=np.float32)

                vc = int(len(v_w))
                b_cols = getattr(b, "colors", None)
                if b_cols is not None and len(b_cols) == vc:
                    col_w = np.ascontiguousarray(b_cols, dtype=np.float32)
                else:
                    col_w = np.ones((vc, 3), dtype=np.float32)

                mid = int(self._material_ssbo.batch_mat_ids[idx]) if idx < len(self._material_ssbo.batch_mat_ids) else 0
                bid = int(self._material_ssbo.batch_bucket_ids[idx]) if idx < len(self._material_ssbo.batch_bucket_ids) else 0
                pos_list.append(v_w)
                sn_list.append(sn_w)
                fn_list.append(fn_w)
                uv_list.append(np.ascontiguousarray(b.uvs, dtype=np.float32))
                tan_list.append(tan4_w)
                col_list.append(col_w)
                mat_id_list.append(np.full((vc,), mid, dtype=np.uint32))

                has_tex = bool(
                    b.diffuse_tex_path
                    or b.normal_tex_path
                    or b.roughness_tex_path
                    or b.metallic_tex_path
                    or getattr(b, "opacity_tex_path", None)
                    or getattr(b, "emission_tex_path", None)
                )
                is_cut = bool(getattr(b, "alpha_cutout", False) or getattr(b, "opacity_tex_path", None))

                if is_cut:
                    t_inds, t_firsts, t_counts = tex_cutout_tmp.setdefault(bid, ([], [], []))
                    t_inds.append(idx)
                    t_firsts.append(cursor)
                    t_counts.append(vc)
                    self._mega_cutout_set.add(idx)
                else:
                    rm_key = (round(float(b.roughness), 4), round(float(b.metallic), 4))
                    b_inds, f_list, c_list = group_buckets.setdefault(rm_key, ([], [], []))
                    b_inds.append(idx)
                    f_list.append(cursor)
                    c_list.append(vc)
                    self._mega_opaque_set.add(idx)
                    if has_tex:
                        t_inds, t_firsts, t_counts = tex_opaque_tmp.setdefault(bid, ([], [], []))
                        t_inds.append(idx)
                        t_firsts.append(cursor)
                        t_counts.append(vc)
                    else:
                        all_indices.append(idx)
                        all_firsts.append(cursor)
                        all_counts.append(vc)

                self._mega_batch_set.add(idx)
                cursor += vc

            vbo_pos = GPUMeshBuffers._upload_vbo(np.vstack(pos_list))
            vbo_sn = GPUMeshBuffers._upload_vbo(np.vstack(sn_list))
            vbo_fn = GPUMeshBuffers._upload_vbo(np.vstack(fn_list))
            vbo_uv = GPUMeshBuffers._upload_vbo(np.vstack(uv_list))
            vbo_tan = GPUMeshBuffers._upload_vbo(np.vstack(tan_list))
            vbo_col = GPUMeshBuffers._upload_vbo(np.vstack(col_list))
            mid_arr = np.ascontiguousarray(np.concatenate(mat_id_list), dtype=np.uint32)
            vbo_mid = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_mid)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, mid_arr.nbytes, mid_arr, GL.GL_STATIC_DRAW)
            self._mega_vbos = [vbo_pos, vbo_sn, vbo_fn, vbo_uv, vbo_tan, vbo_col, vbo_mid]

            for attr_name, norm_vbo in (("_mega_vao_smooth", vbo_sn), ("_mega_vao_flat", vbo_fn)):
                vao = int(GL.glGenVertexArrays(1))
                GL.glBindVertexArray(vao)
                for loc, vbo, comps in (
                    (0, vbo_pos, 3),
                    (1, norm_vbo, 3),
                    (2, vbo_uv, 2),
                    (3, vbo_tan, 4),
                    (4, vbo_col, 3),
                ):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
                    GL.glEnableVertexAttribArray(loc)
                    GL.glVertexAttribPointer(loc, comps, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_mid)
                GL.glEnableVertexAttribArray(14)
                GL.glVertexAttribIPointer(14, 1, GL.GL_UNSIGNED_INT, 0, None)
                setattr(self, attr_name, vao)

            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

            for rm_key, (b_inds, f_list, c_list) in group_buckets.items():
                self._mega_groups[rm_key] = (
                    np.asarray(b_inds, dtype=np.int32),
                    np.asarray(f_list, dtype=np.int32),
                    np.asarray(c_list, dtype=np.int32),
                )
            for bid, (t_inds, t_f, t_c) in tex_opaque_tmp.items():
                self._mega_tex_opaque_buckets[bid] = (
                    np.asarray(t_inds, dtype=np.int32),
                    np.asarray(t_f, dtype=np.int32),
                    np.asarray(t_c, dtype=np.int32),
                )
            for bid, (t_inds, t_f, t_c) in tex_cutout_tmp.items():
                self._mega_tex_cutout_buckets[bid] = (
                    np.asarray(t_inds, dtype=np.int32),
                    np.asarray(t_f, dtype=np.int32),
                    np.asarray(t_c, dtype=np.int32),
                )
            self._mega_all_indices = np.asarray(all_indices, dtype=np.int32)
            self._mega_all_firsts = np.asarray(all_firsts, dtype=np.int32)
            self._mega_all_counts = np.asarray(all_counts, dtype=np.int32)
        except Exception as e:
            print(f"[MegaVBO Warning]: {e}")
            self._mega_batch_set.clear()
            self._mega_opaque_set.clear()
            self._mega_cutout_set.clear()
            self._mega_groups.clear()
            self._mega_tex_opaque_buckets.clear()
            self._mega_tex_cutout_buckets.clear()
            self._mega_all_indices = np.empty((0,), dtype=np.int32)
            self._mega_all_firsts = np.empty((0,), dtype=np.int32)
            self._mega_all_counts = np.empty((0,), dtype=np.int32)

    def _ensure_mega_wire_vbo(self):
        """Bakes all static batch wireframes into a single world-space Mega-Wire-VBO/VAO for glMultiDrawArrays."""
        if self._mega_wire_built:
            return
        self._mega_wire_built = True
        eligible = [
            (i, b) for i, b in enumerate(self.batches)
            if i not in self._mega_excluded and getattr(b, "instance_matrices", None) is None and len(b.wire_vertices) > 0
        ]
        if not eligible:
            return
        try:
            chunks = []
            cursor = 0
            for idx, b in eligible:
                m4 = b.transform_matrix.astype(np.float32)
                w_verts = np.ascontiguousarray(b.wire_vertices @ m4[:3, :3] + m4[3, :3], dtype=np.float32)
                cnt = len(w_verts)
                chunks.append(w_verts)
                self._mega_wire_ranges[idx] = (cursor, cnt)
                self._mega_wire_batch_set.add(idx)
                cursor += cnt

            self._mega_wire_vbo = GPUMeshBuffers._upload_vbo(np.vstack(chunks))
            vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._mega_wire_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._mega_wire_vao = vao
        except Exception as e:
            print(f"[MegaWireVBO Warning]: {e}")
            self._mega_wire_batch_set.clear()
            self._mega_wire_ranges.clear()

    def _ensure_mega_points_vbo(self):
        """Bakes all static batch vertices into a single world-space Mega-Points-VBO/VAO for glMultiDrawArrays."""
        if self._mega_points_built:
            return
        self._mega_points_built = True
        eligible = [
            (i, b) for i, b in enumerate(self.batches)
            if i not in self._mega_excluded and getattr(b, "instance_matrices", None) is None and len(b.vertices) > 0
        ]
        if not eligible:
            return
        try:
            chunks = []
            cursor = 0
            for idx, b in eligible:
                m4 = b.transform_matrix.astype(np.float32)
                p_verts = np.ascontiguousarray(b.vertices @ m4[:3, :3] + m4[3, :3], dtype=np.float32)
                cnt = len(p_verts)
                chunks.append(p_verts)
                self._mega_points_ranges[idx] = (cursor, cnt)
                self._mega_points_batch_set.add(idx)
                cursor += cnt

            self._mega_points_vbo = GPUMeshBuffers._upload_vbo(np.vstack(chunks))
            vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._mega_points_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._mega_points_vao = vao
        except Exception as e:
            print(f"[MegaPointsVBO Warning]: {e}")
            self._mega_points_batch_set.clear()
            self._mega_points_ranges.clear()

    def _draw_bboxes_batched(
        self,
        aabbs: List[Tuple[Gf.Vec3d, Gf.Vec3d]],
        proj_arr: np.ndarray,
        view_arr: np.ndarray,
        color: Tuple[float, float, float],
        line_width: float = 1.5,
    ):
        """Draws N axis-aligned bounding boxes in a single VBO glDrawArrays(GL_LINES) call."""
        if not aabbs:
            return
        if not self.wire_shader.is_valid:
            for bmin, bmax in aabbs:
                self._draw_wire_box(bmin, bmax, color)
            return

        mins = np.array([[float(mn[0]), float(mn[1]), float(mn[2])] for mn, _ in aabbs], dtype=np.float32)
        maxs = np.array([[float(mx[0]), float(mx[1]), float(mx[2])] for _, mx in aabbs], dtype=np.float32)
        valid = (np.abs(mins).max(axis=1) <= 1e15) & (np.abs(maxs).max(axis=1) <= 1e15)
        if not np.any(valid):
            return
        mins = mins[valid]
        maxs = maxs[valid]
        n = len(mins)

        # Build 24 line vertices per box (12 edges * 2 endpoints) vectorized
        x0, y0, z0 = mins[:, 0], mins[:, 1], mins[:, 2]
        x1, y1, z1 = maxs[:, 0], maxs[:, 1], maxs[:, 2]
        verts = np.empty((n, 24, 3), dtype=np.float32)
        # 4 edges along X
        verts[:, 0:8:2, 0] = x0[:, None]; verts[:, 1:8:2, 0] = x1[:, None]
        verts[:, [0, 1, 2, 3], 1] = y0[:, None]; verts[:, [4, 5, 6, 7], 1] = y1[:, None]
        verts[:, [0, 1, 4, 5], 2] = z0[:, None]; verts[:, [2, 3, 6, 7], 2] = z1[:, None]
        # 4 edges along Y
        verts[:, 8:16:2, 1] = y0[:, None]; verts[:, 9:16:2, 1] = y1[:, None]
        verts[:, [8, 9, 10, 11], 0] = x0[:, None]; verts[:, [12, 13, 14, 15], 0] = x1[:, None]
        verts[:, [8, 9, 12, 13], 2] = z0[:, None]; verts[:, [10, 11, 14, 15], 2] = z1[:, None]
        # 4 edges along Z
        verts[:, 16:24:2, 2] = z0[:, None]; verts[:, 17:24:2, 2] = z1[:, None]
        verts[:, [16, 17, 18, 19], 0] = x0[:, None]; verts[:, [20, 21, 22, 23], 0] = x1[:, None]
        verts[:, [16, 17, 20, 21], 1] = y0[:, None]; verts[:, [18, 19, 22, 23], 1] = y1[:, None]
        flat_verts = np.ascontiguousarray(verts.reshape(-1, 3), dtype=np.float32)

        if not self._bbox_vao:
            self._bbox_vao = int(GL.glGenVertexArrays(1))
            self._bbox_vbo = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(self._bbox_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._bbox_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        else:
            GL.glBindVertexArray(self._bbox_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._bbox_vbo)

        GL.glBufferData(GL.GL_ARRAY_BUFFER, flat_verts.nbytes, flat_verts, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

        ident = np.eye(4, dtype=np.float32).ravel()
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        vp_w, vp_h = max(1, int(vp[2])), max(1, int(vp[3]))
        GL.glLineWidth(1.0)
        if line_width > 1.05 and self.thick_line_shader.is_valid:
            tsh = self.thick_line_shader
            GL.glUseProgram(tsh.program)
            GL.glUniformMatrix4fv(tsh.loc_view, 1, GL.GL_FALSE, view_arr)
            GL.glUniformMatrix4fv(tsh.loc_proj, 1, GL.GL_FALSE, proj_arr)
            GL.glUniform1i(tsh.loc_use_instancing, 0)
            GL.glUniformMatrix4fv(tsh.loc_model, 1, GL.GL_FALSE, ident)
            GL.glUniform1f(tsh.loc_depth_bias, 0.00012)
            GL.glUniform2f(tsh.loc_viewport_size, float(vp_w), float(vp_h))
            GL.glUniform1f(tsh.loc_line_width, float(line_width))
            GL.glUniform4f(tsh.loc_color, float(color[0]), float(color[1]), float(color[2]), 1.0)
            GL.glDrawArrays(GL.GL_LINES, 0, len(flat_verts))
        else:
            GL.glUseProgram(self.wire_shader.program)
            GL.glUniformMatrix4fv(self.wire_shader.loc_view, 1, GL.GL_FALSE, view_arr)
            GL.glUniformMatrix4fv(self.wire_shader.loc_proj, 1, GL.GL_FALSE, proj_arr)
            GL.glUniform1i(self.wire_shader.loc_use_instancing, 0)
            GL.glUniformMatrix4fv(self.wire_shader.loc_model, 1, GL.GL_FALSE, ident)
            GL.glUniform3f(self.wire_shader.loc_color, *color)
            GL.glDrawArrays(GL.GL_LINES, 0, len(flat_verts))
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    def _ensure_batch_gpu_buffers(self, batch: RenderPrimBatch) -> Optional[GPUMeshBuffers]:
        if batch.gpu_buffers is not None and batch.gpu_buffers.uploaded:
            return batch.gpu_buffers
        key = batch.geom_key or batch.prim_path
        cached = self._gpu_mesh_cache.get(key)
        if cached is not None and cached.uploaded:
            batch.gpu_buffers = cached
            return cached
        buf = GPUMeshBuffers()
        if buf.upload(
            batch.vertices,
            batch.smooth_normals,
            batch.flat_normals,
            batch.uvs,
            batch.tangents,
            batch.colors,
            batch.wire_vertices,
            tangent_signs=getattr(batch, "tangent_signs", None),
        ):
            self._gpu_mesh_cache[key] = buf
            batch.gpu_buffers = buf
            return buf
        return None

    @staticmethod
    def _bind_instance_vbo_handle(vbo_handle: int):
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_handle)
        stride = 64
        for col in range(4):
            loc = 5 + col
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(col * 16))
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def _bind_instance_vbo(self, matrices: np.ndarray):
        if not self._instance_vbo:
            self._instance_vbo = int(GL.glGenBuffers(1))
        arr = np.ascontiguousarray(matrices, dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._instance_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STREAM_DRAW)
        self._bind_instance_vbo_handle(self._instance_vbo)

    @staticmethod
    def _unbind_instance_attribs():
        for col in range(4):
            loc = 5 + col
            GL.glVertexAttribDivisor(loc, 0)
            GL.glDisableVertexAttribArray(loc)

    @staticmethod
    def _bind_mat4_attrib_handle(vbo_handle: int, base_loc: int):
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_handle)
        stride = 64
        for col in range(4):
            loc = base_loc + col
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(col * 16))
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    @staticmethod
    def _unbind_mat4_attrib_handle(base_loc: int):
        for col in range(4):
            loc = base_loc + col
            GL.glVertexAttribDivisor(loc, 0)
            GL.glDisableVertexAttribArray(loc)

    def _ensure_sky_vao(self):
        if not getattr(self, "_sky_vao", 0):
            sky_arr = np.ascontiguousarray(self.sky_sphere_verts, dtype=np.float32)
            sky_vbo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, sky_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, sky_arr.nbytes, sky_arr, GL.GL_STATIC_DRAW)
            sky_vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(sky_vao)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._sky_vbo = sky_vbo
            self._sky_vao = sky_vao

    def _deferred_shaders_init(self):
        for sh in (
            self.gbuf_opaque_shader,
            self.gbuf_cutout_shader,
            self.sky_gbuf_shader,
            self.hdr_translucent_shader,
            self.refract_backdepth_shader,
            self.ssss_shader,
            self.cluster_build_cs,
            self.clustered_lighting_cs,
            self.hdr_composite_shader,
            self.bloom_ds_shader,
            self.bloom_up_shader,
            self.gl_display_shader,
        ):
            sh.init_gl()
        if self.enable_shadows:
            self.shadow_shader.init_gl()

    def _get_lookdev_lights_and_ibl(self):
        """Returns (eff_lights, eff_authored, dome_active, dome_bundle) calibrated with zero double-counting."""
        if self.lighting_mode == "Default Lights":
            return [], False, False, None
        eff_lights = [sl for sl in self.scene_lights if not self._is_prim_locally_muted(sl.prim_path)]
        dome_active = bool(
            self.has_dome_light
            and not self._is_prim_locally_muted(self.dome_prim_path)
        )
        dome_bundle = None
        if dome_active and self.dome_texture_path and self.dome_intensity > 1e-6:
            cm = ColorManager.get_instance()
            dome_cs = cm.resolve_file_colorspace(self.dome_texture_path)
            fmt = int(getattr(self, "dome_texture_format", 0) or 0)
            if getattr(self, "_defer_uncached_dome_ibl", False):
                dome_bundle = TextureManager.peek_dome_ibl_bundle(
                    self.dome_texture_path,
                    dome_cs,
                    subtract_sun=bool(self.enable_shadows),
                    dome_format=fmt,
                )
            else:
                dome_bundle = TextureManager.get_dome_ibl_bundle(
                    self.dome_texture_path,
                    dome_cs,
                    subtract_sun=bool(self.enable_shadows),
                    dome_format=fmt,
                )
            if dome_bundle is not None and dome_bundle.get("virtual_sun") is not None:
                local_dir, sun_col, sun_intens = dome_bundle["virtual_sun"]
                w_to_l = self.dome_rotation_mat @ np.array(local_dir, dtype=np.float32)
                nrm = float(np.linalg.norm(w_to_l))
                if nrm > 1e-6:
                    w_to_l = w_to_l / nrm
                emit_dir = (-float(w_to_l[0]), -float(w_to_l[1]), -float(w_to_l[2]))
                col = (
                    sun_col[0] * self.dome_color[0],
                    sun_col[1] * self.dome_color[1],
                    sun_col[2] * self.dome_color[2],
                )
                virt_sun = RenderLightInfo(
                    light_type=0,
                    position=(0.0, 0.0, 0.0),
                    direction=emit_dir,
                    color=col,
                    intensity=float(self.dome_intensity * sun_intens),
                    prim_path=self.dome_prim_path or "__dome_virtual__",
                    is_dome_virtual=True,
                )
                eff_lights = [virt_sun] + eff_lights
        eff_lights = eff_lights[:self._light_ssbo.MAX_LIGHTS]
        eff_authored = bool(eff_lights or dome_active)
        return eff_lights, eff_authored, dome_active, dome_bundle

    def _ensure_persistent_static_groups(
        self,
        mega_active: bool,
        mega_set: Set[int],
        mega_excl: Set[int],
    ):
        """Builds & caches static instanced group transforms once per scene/xform revision (no per-frame np.stack)."""
        sg_sig = (
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            int(getattr(self, "_mat_ssbo_revision", -1)),
            frozenset(self.active_purposes),
            frozenset(self.locally_muted_prims),
            bool(mega_active),
            len(mega_set),
            len(mega_excl),
            len(self.batches),
        )
        if sg_sig == getattr(self, "_static_groups_sig", None):
            return

        mat_ids = self._material_ssbo.batch_mat_ids
        bucket_ids = self._material_ssbo.batch_bucket_ids
        active_purp = self.active_purposes
        raw_groups: Dict[Tuple[bool, int, int, int], List[Tuple[int, RenderPrimBatch, GPUMeshBuffers]]] = {}

        for idx, batch in enumerate(self.batches):
            if batch.purpose not in active_purp or self._is_batch_locally_muted(batch):
                continue
            if self._is_batch_translucent(batch) or self._is_batch_mtlx_gbuf(batch):
                continue
            if mega_active and idx in mega_set and idx not in mega_excl:
                continue
            im = getattr(batch, "instance_matrices", None)
            if im is not None and len(im) > 0:
                continue
            if batch.prim_path in self._deforming_mesh_paths:
                continue
            gpu_buf = self._ensure_batch_gpu_buffers(batch)
            if gpu_buf is None:
                continue
            is_cut = bool(getattr(batch, "alpha_cutout", False) or getattr(batch, "opacity_tex_path", None))
            mid = int(mat_ids[idx]) if idx < len(mat_ids) else 0
            bid = int(bucket_ids[idx]) if idx < len(bucket_ids) else 0
            raw_groups.setdefault((is_cut, bid, id(gpu_buf), mid), []).append((idx, batch, gpu_buf))

        old_proxies = self._static_group_proxies
        new_proxies: Dict[Any, Any] = {}
        new_list: List[Any] = []
        member_set: Set[int] = set()
        mins_list: List[np.ndarray] = []
        maxs_list: List[np.ndarray] = []
        rev_token = (sg_sig[0], sg_sig[1])

        class _StaticGroupProxy:
            __slots__ = (
                "cull_key", "bucket_id", "is_cutout", "mat_id", "gpu_buf",
                "vertex_count", "instance_matrices", "prev_instance_matrices",
                "local_bbox_min", "local_bbox_max", "local_center_ext",
                "member_indices", "rev_token",
            )

        for (is_cut, bid, gbuf_id, mid), group in raw_groups.items():
            if len(group) <= 1:
                continue
            cull_key = ("sg", bool(is_cut), int(bid), int(gbuf_id), int(mid))
            proxy = old_proxies.get(cull_key)
            if proxy is None:
                proxy = _StaticGroupProxy()
                proxy.cull_key = cull_key
            proxy.bucket_id = int(bid)
            proxy.is_cutout = bool(is_cut)
            proxy.mat_id = int(mid)
            gpu_buf = group[0][2]
            proxy.gpu_buf = gpu_buf
            proxy.vertex_count = int(gpu_buf.vertex_count)
            proxy.instance_matrices = np.stack(
                [np.asarray(b.transform_matrix, dtype=np.float32) for _, b, _ in group],
                axis=0,
            )
            proxy.prev_instance_matrices = np.stack(
                [
                    np.asarray(b._prev_model_f32, dtype=np.float32).reshape(4, 4)
                    if getattr(b, "_prev_model_f32", None) is not None
                    else np.asarray(b.transform_matrix, dtype=np.float32)
                    for _, b, _ in group
                ],
                axis=0,
            )
            rep_b = group[0][1]
            lmin = rep_b.local_bbox_min
            lmax = rep_b.local_bbox_max
            proxy.local_bbox_min = lmin
            proxy.local_bbox_max = lmax
            proxy.local_center_ext = (
                0.5 * (float(lmin[0]) + float(lmax[0])),
                0.5 * (float(lmin[1]) + float(lmax[1])),
                0.5 * (float(lmin[2]) + float(lmax[2])),
                0.5 * (float(lmax[0]) - float(lmin[0])),
                0.5 * (float(lmax[1]) - float(lmin[1])),
                0.5 * (float(lmax[2]) - float(lmin[2])),
            )
            m_idxs = frozenset(int(i) for i, _, _ in group)
            proxy.member_indices = m_idxs
            proxy.rev_token = rev_token
            member_set.update(m_idxs)

            g_mins = np.array(
                [[float(b.world_bbox_min[0]), float(b.world_bbox_min[1]), float(b.world_bbox_min[2])] for _, b, _ in group],
                dtype=np.float32,
            )
            g_maxs = np.array(
                [[float(b.world_bbox_max[0]), float(b.world_bbox_max[1]), float(b.world_bbox_max[2])] for _, b, _ in group],
                dtype=np.float32,
            )
            mins_list.append(g_mins.min(axis=0))
            maxs_list.append(g_maxs.max(axis=0))
            new_proxies[cull_key] = proxy
            new_list.append(proxy)

        self._gl_culler.prune_tuple_prefix("sg", set(new_proxies.keys()))
        self._static_group_proxies = new_proxies
        self._static_group_list = new_list
        self._static_group_member_set = member_set
        if mins_list:
            self._static_group_bbox_mins = np.stack(mins_list, axis=0)
            self._static_group_bbox_maxs = np.stack(maxs_list, axis=0)
        else:
            self._static_group_bbox_mins = None
            self._static_group_bbox_maxs = None
        self._static_groups_sig = sg_sig

    def _ensure_inst_mega_buckets(
        self,
        mega_active: bool,
        mega_set: Set[int],
        mega_excl: Set[int],
    ) -> None:
        """Packs >=4 non-deforming instanced prototypes per (is_cutout, bucket_id) into MultiDrawIndirect buckets."""
        if not hasattr(GL, "glMultiDrawArraysIndirect") or not self._gl_culler.ensure_packed_compiled():
            if self._inst_mega_buckets:
                self.invalidate_inst_mega_buckets()
                self._flush_pending_gpu_deletes()
            return
        sig = (
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            int(getattr(self, "_mat_ssbo_revision", -1)),
            frozenset(self.active_purposes),
            frozenset(self.locally_muted_prims),
            bool(self.show_textures),
            bool(mega_active),
            len(mega_set),
            len(mega_excl),
            len(self.batches),
        )
        if sig == getattr(self, "_inst_mega_sig", None):
            return

        self.invalidate_inst_mega_buckets()
        self._flush_pending_gpu_deletes()
        self._inst_mega_sig = sig

        mat_ids = self._material_ssbo.batch_mat_ids
        bucket_ids = self._material_ssbo.batch_bucket_ids
        active_purp = self.active_purposes

        # Group candidate indirect items by (is_cutout, bucket_id)
        grouped: Dict[Tuple[bool, int], List[Tuple[str, Any, Any, int, frozenset]]] = {}
        for idx, batch in enumerate(self.batches):
            if batch.purpose not in active_purp or self._is_batch_locally_muted(batch):
                continue
            if self._is_batch_translucent(batch) or self._is_batch_mtlx_gbuf(batch):
                continue
            if batch.prim_path in self._deforming_mesh_paths:
                continue
            if mega_active and idx in mega_set and idx not in mega_excl:
                continue
            im = getattr(batch, "instance_matrices", None)
            if im is None or len(im) == 0:
                continue
            if batch.vertices is None or len(batch.vertices) == 0:
                continue
            is_cut = bool(getattr(batch, "alpha_cutout", False) or getattr(batch, "opacity_tex_path", None))
            mid = int(mat_ids[idx]) if idx < len(mat_ids) else 0
            bid = int(bucket_ids[idx]) if idx < len(bucket_ids) else 0
            grouped.setdefault((is_cut, bid), []).append(("batch", id(batch), batch, mid, frozenset((int(idx),))))

        for sg in (self._static_group_list or ()):
            if sg.vertex_count <= 0 or sg.instance_matrices is None or len(sg.instance_matrices) == 0:
                continue
            grouped.setdefault((bool(sg.is_cutout), int(sg.bucket_id)), []).append(
                ("sg", sg.cull_key, sg, int(sg.mat_id), frozenset(sg.member_indices))
            )

        max_packed_verts = 8_000_000
        for bkey, items in grouped.items():
            if len(items) < 4:
                continue
            est_verts = 0
            valid_items = []
            for kind, key_id, obj, mid, mem_idxs in items:
                if kind == "batch":
                    vc = int(len(obj.vertices))
                    pos = np.asarray(obj.vertices, dtype=np.float32)
                    sn = np.asarray(obj.smooth_normals, dtype=np.float32)
                    fn = np.asarray(obj.flat_normals, dtype=np.float32)
                    uv = np.asarray(obj.uvs, dtype=np.float32)
                    tan_raw = np.asarray(obj.tangents, dtype=np.float32)
                    if tan_raw.ndim == 2 and tan_raw.shape[1] == 4:
                        tan4 = tan_raw
                    else:
                        t_signs = (
                            np.asarray(obj.tangent_signs, dtype=np.float32).reshape(-1, 1)
                            if getattr(obj, "tangent_signs", None) is not None and len(obj.tangent_signs) == vc
                            else np.ones((vc, 1), dtype=np.float32)
                        )
                        tan4 = np.hstack([tan_raw[:, :3], t_signs]).astype(np.float32)
                    b_cols = getattr(obj, "colors", None)
                    col = np.asarray(b_cols, dtype=np.float32) if (b_cols is not None and len(b_cols) == vc) else np.ones((vc, 3), dtype=np.float32)
                    mats = np.asarray(obj.instance_matrices, dtype=np.float32).reshape(-1, 4, 4)
                    pm_src = getattr(obj, "prev_instance_matrices", None)
                    pmats = np.asarray(pm_src, dtype=np.float32).reshape(-1, 4, 4) if (pm_src is not None and len(pm_src) == len(mats)) else mats
                else:
                    if not mem_idxs:
                        continue
                    rep_b = self.batches[next(iter(mem_idxs))]
                    vc = int(len(rep_b.vertices))
                    if vc <= 0:
                        continue
                    pos = np.asarray(rep_b.vertices, dtype=np.float32)
                    sn = np.asarray(rep_b.smooth_normals, dtype=np.float32)
                    fn = np.asarray(rep_b.flat_normals, dtype=np.float32)
                    uv = np.asarray(rep_b.uvs, dtype=np.float32)
                    tan_raw = np.asarray(rep_b.tangents, dtype=np.float32)
                    if tan_raw.ndim == 2 and tan_raw.shape[1] == 4:
                        tan4 = tan_raw
                    else:
                        t_signs = (
                            np.asarray(rep_b.tangent_signs, dtype=np.float32).reshape(-1, 1)
                            if getattr(rep_b, "tangent_signs", None) is not None and len(rep_b.tangent_signs) == vc
                            else np.ones((vc, 1), dtype=np.float32)
                        )
                        tan4 = np.hstack([tan_raw[:, :3], t_signs]).astype(np.float32)
                    b_cols = getattr(rep_b, "colors", None)
                    col = np.asarray(b_cols, dtype=np.float32) if (b_cols is not None and len(b_cols) == vc) else np.ones((vc, 3), dtype=np.float32)
                    mats = np.asarray(obj.instance_matrices, dtype=np.float32).reshape(-1, 4, 4)
                    pm_src = getattr(obj, "prev_instance_matrices", None)
                    pmats = np.asarray(pm_src, dtype=np.float32).reshape(-1, 4, 4) if (pm_src is not None and len(pm_src) == len(mats)) else mats
                if est_verts + vc > max_packed_verts:
                    continue
                est_verts += vc
                lmin = obj.local_bbox_min
                lmax = obj.local_bbox_max
                ce = getattr(obj, "local_center_ext", None)
                if ce is None:
                    ce = (
                        0.5 * (float(lmin[0]) + float(lmax[0])),
                        0.5 * (float(lmin[1]) + float(lmax[1])),
                        0.5 * (float(lmin[2]) + float(lmax[2])),
                        0.5 * (float(lmax[0]) - float(lmin[0])),
                        0.5 * (float(lmax[1]) - float(lmin[1])),
                        0.5 * (float(lmax[2]) - float(lmin[2])),
                    )
                valid_items.append((kind, key_id, mem_idxs, pos, sn, fn, uv, tan4, col, mid, vc, mats, pmats, ce))

            if len(valid_items) < 4:
                continue

            try:
                pos_l, sn_l, fn_l, uv_l, tan_l, col_l, mid_l = [], [], [], [], [], [], []
                mats_l, pmats_l, it_l, task_specs, member_idx_sets = [], [], [], [], []
                v_cursor = 0
                i_cursor = 0
                for cmd_i, (kind, key_id, mem_idxs, pos, sn, fn, uv, tan4, col, mid, vc, mats, pmats, (cx, cy, cz, ex, ey, ez)) in enumerate(valid_items):
                    n_i = int(len(mats))
                    pos_l.append(pos)
                    sn_l.append(sn)
                    fn_l.append(fn)
                    uv_l.append(uv)
                    tan_l.append(tan4)
                    col_l.append(col)
                    mid_l.append(np.full((vc,), mid, dtype=np.uint32))
                    mats_l.append(mats)
                    pmats_l.append(pmats)
                    it_l.append(np.full((n_i,), cmd_i, dtype=np.uint32))
                    task_specs.append({
                        "vert_count": vc,
                        "first": v_cursor,
                        "src_off": i_cursor,
                        "dst_base": i_cursor,
                        "n_inst": n_i,
                        "cx": cx,
                        "cy": cy,
                        "cz": cz,
                        "ex": ex,
                        "ey": ey,
                        "ez": ez,
                    })
                    member_idx_sets.append(mem_idxs)
                    v_cursor += vc
                    i_cursor += n_i

                cull_key = ("inst_mega", bkey[0], bkey[1])
                cull_entry = self._gl_culler.create_packed_bucket(
                    cull_key,
                    np.concatenate(mats_l, axis=0),
                    np.concatenate(pmats_l, axis=0),
                    task_specs,
                    np.concatenate(it_l),
                )
                if cull_entry is None:
                    continue

                vbo_pos = GPUMeshBuffers._upload_vbo(np.vstack(pos_l))
                vbo_sn = GPUMeshBuffers._upload_vbo(np.vstack(sn_l))
                vbo_fn = GPUMeshBuffers._upload_vbo(np.vstack(fn_l))
                vbo_uv = GPUMeshBuffers._upload_vbo(np.vstack(uv_l))
                vbo_tan = GPUMeshBuffers._upload_vbo(np.vstack(tan_l))
                vbo_col = GPUMeshBuffers._upload_vbo(np.vstack(col_l))
                mid_arr = np.ascontiguousarray(np.concatenate(mid_l), dtype=np.uint32)
                vbo_mid = int(GL.glGenBuffers(1))
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_mid)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, mid_arr.nbytes, mid_arr, GL.GL_STATIC_DRAW)
                vbos = [vbo_pos, vbo_sn, vbo_fn, vbo_uv, vbo_tan, vbo_col, vbo_mid]

                dst_vbo = int(cull_entry["dst_vbo"])
                dst_prev_vbo = int(cull_entry["dst_prev_vbo"])
                vaos = []
                for norm_vbo in (vbo_sn, vbo_fn):
                    vao = int(GL.glGenVertexArrays(1))
                    GL.glBindVertexArray(vao)
                    for loc, vbo, comps in (
                        (0, vbo_pos, 3),
                        (1, norm_vbo, 3),
                        (2, vbo_uv, 2),
                        (3, vbo_tan, 4),
                        (4, vbo_col, 3),
                    ):
                        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
                        GL.glEnableVertexAttribArray(loc)
                        GL.glVertexAttribPointer(loc, comps, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_mid)
                    GL.glEnableVertexAttribArray(14)
                    GL.glVertexAttribIPointer(14, 1, GL.GL_UNSIGNED_INT, 0, None)
                    for base_loc, mat_vbo in ((5, dst_vbo), (10, dst_prev_vbo)):
                        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, mat_vbo)
                        for col_i in range(4):
                            aloc = base_loc + col_i
                            GL.glEnableVertexAttribArray(aloc)
                            GL.glVertexAttribPointer(aloc, 4, GL.GL_FLOAT, GL.GL_FALSE, 64, ctypes.c_void_p(col_i * 16))
                            GL.glVertexAttribDivisor(aloc, 1)
                    vaos.append(vao)
                GL.glBindVertexArray(0)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

                self._inst_mega_buckets[bkey] = {
                    "cull_key": cull_key,
                    "vao_smooth": vaos[0],
                    "vao_flat": vaos[1],
                    "vbos": vbos,
                    "cmd_buf": int(cull_entry["cmd_buf"]),
                    "n_cmds": len(valid_items),
                    "member_idx_sets": member_idx_sets,
                }
                for kind, key_id, *_ in valid_items:
                    if kind == "batch":
                        self._inst_mega_member_batches.add(key_id)
                    else:
                        self._inst_mega_member_sgs.add(key_id)
            except Exception as exc:
                _LOGGER.debug("InstancedMegaBucket build failed on %s: %s", bkey, exc)

    def _draw_indirect_instance_entry(
        self,
        sh,
        culled_vbo: int,
        cmd_buf: int,
        prev_vbo: int = 0,
    ) -> None:
        GL.glUniform1i(sh.loc_use_instancing, 1)
        self._bind_instance_vbo_handle(culled_vbo)
        if prev_vbo and sh.loc_use_prev_instancing != -1:
            self._bind_mat4_attrib_handle(prev_vbo, 10)
            GL.glUniform1i(sh.loc_use_prev_instancing, 1)
        elif sh.loc_use_prev_instancing != -1:
            GL.glUniform1i(sh.loc_use_prev_instancing, 0)
        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, cmd_buf)
        GL.glDrawArraysIndirect(GL.GL_TRIANGLES, None)
        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, 0)
        self._unbind_instance_attribs()
        if prev_vbo and sh.loc_use_prev_instancing != -1:
            self._unbind_mat4_attrib_handle(10)

    def _draw_gbuffer_bucket_pass(
        self,
        sh,
        buckets_dict: Dict[int, List[Tuple[int, RenderPrimBatch, int]]],
        is_flat: bool,
        frustum_planes: np.ndarray,
        indirect_map: Optional[Dict[Any, Tuple[int, int]]] = None,
        static_buckets_dict: Optional[Dict[int, List[Any]]] = None,
    ) -> Tuple[int, int]:
        if not buckets_dict and not static_buckets_dict:
            return 0, 0
        inst_calls = 0
        dir_calls = 0
        tex_arrays = self._material_ssbo.bucket_tex_arrays
        norm_arrays = getattr(self._material_ssbo, "bucket_norm_arrays", ())
        scalar_arrays = getattr(self._material_ssbo, "bucket_scalar_arrays", ())
        static_buckets = static_buckets_dict or {}
        all_bids = set(buckets_dict.keys()) | set(static_buckets.keys())

        use_cpp_draw = bool(
            getattr(self, "use_cpp_gl_batch_draw", True)
            and _NATIVE is not None
            and hasattr(_NATIVE, "gl_batch_draw_gbuf")
            and sh is not None
        )
        if use_cpp_draw:
            show_tex = bool(self.show_textures)
            has_deform = bool(self._deforming_mesh_paths)
            loc_prev_pos = sh.loc_use_prev_pos
            loc_prev_inst = sh.loc_use_prev_instancing
            culler_cache_get = self._gl_culler._cache.get
            ensure_gpu = self._ensure_batch_gpu_buffers

            bucket_rows = []
            ind_rows = []
            dir_meta_rows = []
            dir_mats_list: List[np.ndarray] = []
            fb_buckets: Dict[int, List[Tuple[int, RenderPrimBatch, int]]] = {}
            fb_static_buckets: Dict[int, List[Any]] = {}

            for bucket_id in all_bids:
                items = buckets_dict.get(bucket_id, ())
                sg_items = static_buckets.get(bucket_id, ())
                tex_arr_id = int(tex_arrays[bucket_id]) if (bucket_id < len(tex_arrays) and show_tex) else 0
                norm_arr_id = int(norm_arrays[bucket_id]) if (bucket_id < len(norm_arrays) and show_tex) else 0
                scalar_arr_id = int(scalar_arrays[bucket_id]) if (bucket_id < len(scalar_arrays) and show_tex) else 0

                ind_start = len(ind_rows)
                dir_start = len(dir_meta_rows)

                for sg in sg_items:
                    gpu_buf = sg.gpu_buf
                    vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                    if not vao:
                        continue
                    culler = indirect_map.get(sg.cull_key) if indirect_map is not None else None
                    if culler is not None:
                        culled_vbo, cmd_buf = culler
                        c_entry = culler_cache_get(sg.cull_key)
                        prev_vbo = int(c_entry["dst_prev_vbo"]) if (c_entry is not None and loc_prev_inst != -1) else 0
                        ind_rows.append((int(vao), int(sg.mat_id), 0, int(culled_vbo), int(cmd_buf), prev_vbo))
                    else:
                        fb_static_buckets.setdefault(bucket_id, []).append(sg)

                for idx, batch, mat_id in items:
                    gpu_buf = ensure_gpu(batch)
                    if gpu_buf is None:
                        continue
                    vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                    if not vao:
                        continue
                    has_prev_pos = (
                        loc_prev_pos != -1
                        and has_deform
                        and (batch.prim_path in self._deforming_mesh_paths)
                        and bool(gpu_buf.vbo_prev_pos)
                    )
                    if has_prev_pos:
                        fb_buckets.setdefault(bucket_id, []).append((idx, batch, mat_id))
                        continue
                    im = getattr(batch, "instance_matrices", None)
                    if im is not None and len(im) > 0:
                        culler = indirect_map.get(id(batch)) if indirect_map is not None else None
                        if culler is not None:
                            culled_vbo, cmd_buf = culler
                            c_entry = culler_cache_get(id(batch))
                            prev_vbo = int(c_entry["dst_prev_vbo"]) if (c_entry is not None and loc_prev_inst != -1) else 0
                            ind_rows.append((int(vao), int(mat_id), int(idx + 1), int(culled_vbo), int(cmd_buf), prev_vbo))
                        else:
                            fb_buckets.setdefault(bucket_id, []).append((idx, batch, mat_id))
                    else:
                        m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                        pm_f32 = getattr(batch, "_prev_model_f32", None)
                        if pm_f32 is None:
                            pm_f32 = m_f32
                        n_f32 = batch._norm_f32 if batch._norm_f32 is not None else (
                            batch.normal_matrix.ravel() if batch.normal_matrix is not None else compute_normal_matrix(batch.transform_matrix).ravel()
                        )
                        pack_key = (id(m_f32), id(pm_f32), id(n_f32))
                        pack = getattr(batch, "_gbuf_pack_f32", None)
                        if pack is None or getattr(batch, "_gbuf_pack_key", None) != pack_key:
                            pack = np.empty(41, dtype=np.float32)
                            pack[:16] = m_f32
                            pack[16:32] = pm_f32
                            pack[32:41] = n_f32
                            batch._gbuf_pack_f32 = pack
                            batch._gbuf_pack_key = pack_key
                        dir_meta_rows.append((int(vao), int(mat_id), int(idx + 1), int(gpu_buf.vertex_count)))
                        dir_mats_list.append(pack)

                ind_count = len(ind_rows) - ind_start
                dir_count = len(dir_meta_rows) - dir_start
                if ind_count > 0 or dir_count > 0:
                    bucket_rows.append((tex_arr_id, norm_arr_id, scalar_arr_id, ind_start, ind_count, dir_start, dir_count))

            if bucket_rows:
                n_b = len(bucket_rows)
                b_bytes = n_b * 32
                if len(self._gbuf_buckets_buf) < b_bytes:
                    self._gbuf_buckets_buf = bytearray(b_bytes)
                b_pack = _BUCKET_DESC_PACKER.pack_into
                b_buf = self._gbuf_buckets_buf
                for bi, row in enumerate(bucket_rows):
                    b_pack(b_buf, bi * 32, row[0], row[1], row[2], row[3], row[4], row[5], row[6], 0)
                buckets_u32 = np.frombuffer(b_buf, dtype=np.uint32, count=n_b * 8).reshape(n_b, 8)

                if ind_rows:
                    n_i = len(ind_rows)
                    i_bytes = n_i * 32
                    if len(self._gbuf_ind_buf) < i_bytes:
                        self._gbuf_ind_buf = bytearray(i_bytes)
                    i_pack = _IND_DRAW_PACKER.pack_into
                    i_buf = self._gbuf_ind_buf
                    for ii, row in enumerate(ind_rows):
                        i_pack(i_buf, ii * 32, row[0], row[1], row[2], row[3], row[4], row[5], 0, 0)
                    ind_u32 = np.frombuffer(i_buf, dtype=np.uint32, count=n_i * 8).reshape(n_i, 8)
                else:
                    ind_u32 = _EMPTY_IND_U32

                if dir_meta_rows:
                    n_d = len(dir_meta_rows)
                    d_bytes = n_d * 16
                    if len(self._gbuf_dir_meta_buf) < d_bytes:
                        self._gbuf_dir_meta_buf = bytearray(d_bytes)
                    d_pack = _DIR_META_PACKER.pack_into
                    d_buf = self._gbuf_dir_meta_buf
                    for di, row in enumerate(dir_meta_rows):
                        d_pack(d_buf, di * 16, row[0], row[1], row[2], row[3])
                    dir_meta_u32 = np.frombuffer(d_buf, dtype=np.uint32, count=n_d * 4).reshape(n_d, 4)
                    dir_mats_f32 = np.stack(dir_mats_list, axis=0)
                else:
                    dir_meta_u32 = _EMPTY_DIR_META_U32
                    dir_mats_f32 = _EMPTY_DIR_MATS_F32

                locs_tup = (
                    int(sh.loc_use_vertex_mat_id),
                    int(sh.loc_has_tex_array),
                    int(getattr(sh, "loc_has_norm_array", -1)),
                    int(getattr(sh, "loc_has_scalar_array", -1)),
                    int(sh.loc_material_id),
                    int(sh.loc_pick_id),
                    int(sh.loc_use_prev_pos),
                    int(sh.loc_use_instancing),
                    int(sh.loc_use_prev_instancing),
                    int(sh.loc_model),
                    int(sh.loc_prev_model),
                    int(sh.loc_norm_mat),
                )
                executed, c_inst, c_dir = _NATIVE.gl_batch_draw_gbuf(
                    locs_tup, buckets_u32, ind_u32, dir_meta_u32, dir_mats_f32
                )
                if executed:
                    inst_calls += int(c_inst)
                    dir_calls += int(c_dir)
                    self._last_gbuf_draw_used_native = True
                    if not fb_buckets and not fb_static_buckets:
                        return inst_calls, dir_calls
                    buckets_dict = fb_buckets
                    static_buckets = fb_static_buckets
                    all_bids = set(buckets_dict.keys()) | set(static_buckets.keys())
                else:
                    self._last_gbuf_draw_used_native = False
            elif fb_buckets or fb_static_buckets:
                self._last_gbuf_draw_used_native = True
                buckets_dict = fb_buckets
                static_buckets = fb_static_buckets
                all_bids = set(buckets_dict.keys()) | set(static_buckets.keys())
            else:
                return 0, 0
        else:
            self._last_gbuf_draw_used_native = False

        GL.glUniform1i(sh.loc_use_vertex_mat_id, 0)
        for bucket_id in all_bids:
            items = buckets_dict.get(bucket_id, ())
            sg_items = static_buckets.get(bucket_id, ())
            tex_arr_id = int(tex_arrays[bucket_id]) if (bucket_id < len(tex_arrays) and self.show_textures) else 0
            norm_arr_id = int(norm_arrays[bucket_id]) if (bucket_id < len(norm_arrays) and self.show_textures) else 0
            scalar_arr_id = int(scalar_arrays[bucket_id]) if (bucket_id < len(scalar_arrays) and self.show_textures) else 0
            if tex_arr_id:
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_arr_id)
                GL.glUniform1i(sh.loc_has_tex_array, 1)
            else:
                GL.glUniform1i(sh.loc_has_tex_array, 0)
            if getattr(sh, "loc_has_norm_array", -1) != -1:
                if norm_arr_id:
                    GL.glActiveTexture(GL.GL_TEXTURE6)
                    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, norm_arr_id)
                    GL.glUniform1i(sh.loc_has_norm_array, 1)
                else:
                    GL.glUniform1i(sh.loc_has_norm_array, 0)
            if getattr(sh, "loc_has_scalar_array", -1) != -1:
                if scalar_arr_id:
                    GL.glActiveTexture(GL.GL_TEXTURE7)
                    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, scalar_arr_id)
                    GL.glUniform1i(sh.loc_has_scalar_array, 1)
                else:
                    GL.glUniform1i(sh.loc_has_scalar_array, 0)

            for sg in sg_items:
                gpu_buf = sg.gpu_buf
                vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                if not vao:
                    continue
                GL.glBindVertexArray(vao)
                GL.glUniform1ui(sh.loc_material_id, int(sg.mat_id))
                if sh.loc_pick_id != -1:
                    GL.glUniform1ui(sh.loc_pick_id, 0)
                if sh.loc_use_prev_pos != -1:
                    GL.glUniform1i(sh.loc_use_prev_pos, 0)
                culler = indirect_map.get(sg.cull_key) if indirect_map is not None else None
                if culler is not None:
                    culled_vbo, cmd_buf = culler
                    prev_vbo = self._gl_culler.get_prev_matrices_vbo(sg, cache_key=sg.cull_key)
                    self._draw_indirect_instance_entry(sh, culled_vbo, cmd_buf, prev_vbo=prev_vbo)
                else:
                    GL.glUniform1i(sh.loc_use_instancing, 1)
                    if sh.loc_use_prev_instancing != -1:
                        GL.glUniform1i(sh.loc_use_prev_instancing, 0)
                    self._bind_instance_vbo(sg.instance_matrices)
                    GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(sg.instance_matrices))
                    self._unbind_instance_attribs()
                inst_calls += 1

            for idx, batch, mat_id in items:
                gpu_buf = self._ensure_batch_gpu_buffers(batch)
                if gpu_buf is None:
                    continue
                vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                if not vao:
                    continue
                GL.glBindVertexArray(vao)
                GL.glUniform1ui(sh.loc_material_id, int(mat_id))
                if sh.loc_pick_id != -1:
                    GL.glUniform1ui(sh.loc_pick_id, int(idx + 1))

                has_prev_pos = (
                    sh.loc_use_prev_pos != -1
                    and batch.prim_path in self._deforming_mesh_paths
                    and bool(gpu_buf.vbo_prev_pos)
                )
                if has_prev_pos:
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, gpu_buf.vbo_prev_pos)
                    GL.glEnableVertexAttribArray(9)
                    GL.glVertexAttribPointer(9, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                    GL.glUniform1i(sh.loc_use_prev_pos, 1)
                elif sh.loc_use_prev_pos != -1:
                    GL.glUniform1i(sh.loc_use_prev_pos, 0)

                if getattr(batch, "instance_matrices", None) is not None and len(batch.instance_matrices) > 0:
                    culler = indirect_map.get(id(batch)) if indirect_map is not None else None
                    if culler is None and indirect_map is None:
                        culler = self._gl_culler.cull_and_prepare(batch, gpu_buf.vertex_count, frustum_planes)
                        GL.glUseProgram(sh.program)
                        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._material_ssbo._ssbo)
                        if getattr(self._material_ssbo, "udim_ssbo", 0):
                            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._material_ssbo.udim_ssbo)
                        GL.glBindVertexArray(vao)
                    if culler is not None:
                        culled_vbo, cmd_buf = culler
                        prev_vbo = self._gl_culler.get_prev_matrices_vbo(batch)
                        self._draw_indirect_instance_entry(sh, culled_vbo, cmd_buf, prev_vbo=prev_vbo)
                        inst_calls += 1
                    else:
                        GL.glUniform1i(sh.loc_use_instancing, 1)
                        if sh.loc_use_prev_instancing != -1:
                            GL.glUniform1i(sh.loc_use_prev_instancing, 0)
                        self._bind_instance_vbo(batch.instance_matrices)
                        GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(batch.instance_matrices))
                        inst_calls += 1
                        self._unbind_instance_attribs()
                else:
                    GL.glUniform1i(sh.loc_use_instancing, 0)
                    if sh.loc_use_prev_instancing != -1:
                        GL.glUniform1i(sh.loc_use_prev_instancing, 0)
                    m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                    pm_f32 = getattr(batch, "_prev_model_f32", None)
                    if pm_f32 is None:
                        pm_f32 = m_f32
                    n_f32 = batch._norm_f32 if batch._norm_f32 is not None else (
                        batch.normal_matrix.ravel() if batch.normal_matrix is not None else compute_normal_matrix(batch.transform_matrix).ravel()
                    )
                    GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, m_f32)
                    if sh.loc_prev_model != -1:
                        GL.glUniformMatrix4fv(sh.loc_prev_model, 1, GL.GL_FALSE, pm_f32)
                    GL.glUniformMatrix3fv(sh.loc_norm_mat, 1, GL.GL_FALSE, n_f32)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)
                    dir_calls += 1

                if has_prev_pos:
                    GL.glDisableVertexAttribArray(9)
        return inst_calls, dir_calls

    def _resolve_effective_interactive_nav(self, batches_list: Optional[List[Any]] = None) -> bool:
        """Resolve whether interactive navigation simplification should activate this frame.

        In ``"Auto"`` mode, lightweight LookDev scenes keep full High quality (PCSS,
        XeGTAO, LTC, Hi-Z SSR, SSGI, Refraction) during camera navigation, simplifying
        only on heavy scenes (>4M drawn triangles or >33 ms last full High frame).
        """
        if not bool(getattr(self, "interactive_nav", False)):
            self._auto_fast_latched = None
            self._effective_interactive_nav = False
            return False

        mode = str(getattr(self, "interactive_fast_mode", "Auto") or "Auto")
        if (not bool(getattr(self, "enable_interactive_fast", True))) or mode == "Off":
            self._effective_interactive_nav = False
            return False
        if mode == "Always On":
            self._effective_interactive_nav = True
            return True

        # "Auto" mode: latch per navigation gesture so quality never flickers mid-drag
        latched = getattr(self, "_auto_fast_latched", None)
        if latched is not None:
            self._effective_interactive_nav = bool(latched)
            return self._effective_interactive_nav

        heavy = float(getattr(self, "_last_full_high_frame_ms", 0.0)) > 33.0
        if not heavy:
            src = batches_list if batches_list is not None else self.batches
            tri_total = 0
            for item in src:
                b = item[0] if isinstance(item, tuple) else item
                vc = int(getattr(b, "vertex_count", 0) or 0)
                inst = getattr(b, "instance_matrices", None)
                n_inst = len(inst) if inst is not None and len(inst) > 0 else 1
                tri_total += (vc * n_inst) // 3
                if tri_total > 4_000_000:
                    heavy = True
                    break
        self._auto_fast_latched = bool(heavy)
        self._effective_interactive_nav = bool(heavy)
        return self._effective_interactive_nav

    def _draw_mtlx_gbuffer_pass(
        self,
        mtlx_groups: Dict[Tuple[str, bool], List[Tuple[int, RenderPrimBatch, int, Any]]],
        is_flat: bool,
        frustum_planes: np.ndarray,
        indirect_map: Optional[Dict[Any, Tuple[int, int]]],
        view_arr: np.ndarray,
        prev_view_arr: np.ndarray,
        proj_arr: np.ndarray,
        proj_arr_unj: np.ndarray,
        prev_proj_arr: np.ndarray,
        eye_arr: np.ndarray,
        l_mode_int: int,
    ) -> Tuple[int, int]:
        """Draws per-topology MaterialX GLSL G-Buffer shaders grouped by (topology_hash, is_cutout)."""
        if not mtlx_groups:
            return 0, 0
        inst_calls = 0
        dir_calls = 0
        def_white = self._mtlx_gbuf_manager.get_default_white_tex()
        has_deform = bool(self._deforming_mesh_paths)

        for (_, is_cut), items in mtlx_groups.items():
            sh = items[0][3]
            if not sh or not sh.is_valid or not sh.program:
                continue
            GL.glUseProgram(sh.program)
            if sh.loc_view != -1:
                GL.glUniformMatrix4fv(sh.loc_view, 1, GL.GL_FALSE, view_arr)
            if sh.loc_prev_view != -1:
                GL.glUniformMatrix4fv(sh.loc_prev_view, 1, GL.GL_FALSE, prev_view_arr)
            if sh.loc_proj != -1:
                GL.glUniformMatrix4fv(sh.loc_proj, 1, GL.GL_FALSE, proj_arr)
            if sh.loc_proj_unjittered != -1:
                GL.glUniformMatrix4fv(sh.loc_proj_unjittered, 1, GL.GL_FALSE, proj_arr_unj)
            if sh.loc_prev_proj_unjittered != -1:
                GL.glUniformMatrix4fv(sh.loc_prev_proj_unjittered, 1, GL.GL_FALSE, prev_proj_arr)
            if sh.loc_eye_pos != -1:
                GL.glUniform3fv(sh.loc_eye_pos, 1, eye_arr)
            if sh.loc_lighting_mode != -1:
                GL.glUniform1i(sh.loc_lighting_mode, l_mode_int)
            if sh.loc_use_vertex_mat_id != -1:
                GL.glUniform1i(sh.loc_use_vertex_mat_id, 0)
            if sh.loc_alpha_cutoff != -1:
                GL.glUniform1f(sh.loc_alpha_cutoff, 0.55 if is_cut else 0.01)

            for idx, batch, mat_id, _ in items:
                gpu_buf = self._ensure_batch_gpu_buffers(batch)
                if gpu_buf is None:
                    continue
                vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                if not vao:
                    continue

                mat_ir = getattr(batch, "material_ir", None)
                if mat_ir is not None:
                    ops_key = (
                        int(sh.program),
                        id(getattr(mat_ir, "mtlx_param_map", None)),
                        id(getattr(mat_ir, "mtlx_texture_paths", None)),
                    )
                    ops_cached = getattr(batch, "_mtlx_ops_cache", None)
                    if ops_cached is None or ops_cached[0] != ops_key:
                        u_ops, s_ops = sh.build_uniform_ops(mat_ir)
                        batch._mtlx_ops_cache = (ops_key, u_ops, s_ops)
                    else:
                        _, u_ops, s_ops = ops_cached
                    sh.apply_uniform_ops(u_ops, s_ops, default_white_tex=def_white)

                if sh.loc_double_sided != -1:
                    GL.glUniform1i(sh.loc_double_sided, 1 if getattr(batch, "double_sided", False) else 0)
                if sh.loc_material_id != -1:
                    GL.glUniform1ui(sh.loc_material_id, int(mat_id))
                if sh.loc_pick_id != -1:
                    GL.glUniform1ui(sh.loc_pick_id, int(idx + 1))

                GL.glBindVertexArray(vao)
                has_prev_pos = (
                    sh.loc_use_prev_pos != -1
                    and has_deform
                    and batch.prim_path in self._deforming_mesh_paths
                    and bool(gpu_buf.vbo_prev_pos)
                )
                if has_prev_pos:
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, gpu_buf.vbo_prev_pos)
                    GL.glEnableVertexAttribArray(9)
                    GL.glVertexAttribPointer(9, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                    GL.glUniform1i(sh.loc_use_prev_pos, 1)
                elif sh.loc_use_prev_pos != -1:
                    GL.glUniform1i(sh.loc_use_prev_pos, 0)

                im = getattr(batch, "instance_matrices", None)
                if im is not None and len(im) > 0:
                    culler = indirect_map.get(id(batch)) if indirect_map is not None else None
                    if culler is None and indirect_map is None:
                        culler = self._gl_culler.cull_and_prepare(batch, gpu_buf.vertex_count, frustum_planes)
                        GL.glUseProgram(sh.program)
                        GL.glBindVertexArray(vao)
                    if culler is not None:
                        culled_vbo, cmd_buf = culler
                        prev_vbo = self._gl_culler.get_prev_matrices_vbo(batch)
                        self._draw_indirect_instance_entry(sh, culled_vbo, cmd_buf, prev_vbo=prev_vbo)
                        inst_calls += 1
                    else:
                        if sh.loc_use_instancing != -1:
                            GL.glUniform1i(sh.loc_use_instancing, 1)
                        if sh.loc_use_prev_instancing != -1:
                            GL.glUniform1i(sh.loc_use_prev_instancing, 0)
                        self._bind_instance_vbo(im)
                        GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(im))
                        inst_calls += 1
                        self._unbind_instance_attribs()
                else:
                    if sh.loc_use_instancing != -1:
                        GL.glUniform1i(sh.loc_use_instancing, 0)
                    if sh.loc_use_prev_instancing != -1:
                        GL.glUniform1i(sh.loc_use_prev_instancing, 0)
                    m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                    pm_f32 = getattr(batch, "_prev_model_f32", None)
                    if pm_f32 is None:
                        pm_f32 = m_f32
                    n_f32 = batch._norm_f32 if batch._norm_f32 is not None else (
                        batch.normal_matrix.ravel() if batch.normal_matrix is not None else compute_normal_matrix(batch.transform_matrix).ravel()
                    )
                    if sh.loc_model != -1:
                        GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, m_f32)
                    if sh.loc_prev_model != -1:
                        GL.glUniformMatrix4fv(sh.loc_prev_model, 1, GL.GL_FALSE, pm_f32)
                    if sh.loc_norm_mat != -1:
                        GL.glUniformMatrix3fv(sh.loc_norm_mat, 1, GL.GL_FALSE, n_f32)
                    if sh.loc_inv_model != -1:
                        inv_key = id(m_f32)
                        inv_cached = getattr(batch, "_inv_model_cache", None)
                        if inv_cached is None or inv_cached[0] != inv_key:
                            try:
                                inv_f32 = np.ascontiguousarray(
                                    np.linalg.inv(np.asarray(batch.transform_matrix, dtype=np.float32)),
                                    dtype=np.float32,
                                ).ravel()
                            except Exception:
                                inv_f32 = self._IDENTITY_4X4_F32
                            batch._inv_model_cache = (inv_key, inv_f32)
                        else:
                            inv_f32 = inv_cached[1]
                        GL.glUniformMatrix4fv(sh.loc_inv_model, 1, GL.GL_FALSE, inv_f32)
                    GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)
                    dir_calls += 1

                if has_prev_pos:
                    GL.glDisableVertexAttribArray(9)

        GL.glBindVertexArray(0)
        return inst_calls, dir_calls

    def _render_deferred_lookdev(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        view_arr: np.ndarray,
        proj_arr: np.ndarray,
        eye_pos: Gf.Vec3d,
        eye_arr: np.ndarray,
        frustum_planes: np.ndarray,
        visible_mask: np.ndarray,
        visible_indices_list: List[int],
        visible_batches: List[Tuple[RenderPrimBatch, bool]],
        draw_mode: str,
        viewport_width: int,
        viewport_height: int,
        default_fbo: int,
        proj_mat_unjittered: Optional[Gf.Matrix4d] = None,
    ) -> bool:
        self._taa_ran_this_frame = False
        is_draft = (getattr(self, "quality_preset", "High") == "Draft")
        interactive_nav = self._resolve_effective_interactive_nav(visible_batches)
        _high_frame_t0 = time.perf_counter() if (not interactive_nav and not is_draft) else 0.0
        prev_fbo = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
        if int(viewport_width) > 0 and int(viewport_height) > 0:
            vp_rect = (0, 0, int(viewport_width), int(viewport_height))
        else:
            vp_rect = GL.glGetIntegerv(GL.GL_VIEWPORT)
        vp_w = max(1, int(vp_rect[2] if len(vp_rect) >= 4 and int(vp_rect[2]) > 0 else viewport_width))
        vp_h = max(1, int(vp_rect[3] if len(vp_rect) >= 4 and int(vp_rect[3]) > 0 else viewport_height))
        if not self._ensure_deferred_and_hdr_buffers(vp_w, vp_h):
            return False

        self._ensure_material_ssbo()
        eff_lights, eff_authored, dome_active, dome_bundle = self._get_lookdev_lights_and_ibl()
        if is_draft:
            shadow_has = [0, 0, 0, 0]
            shadow_vps = [np.eye(4, dtype=np.float32) for _ in range(4)]
            shadow_texel_world = [0.005, 0.005, 0.005, 0.005]
            shadow_pcss_params = [(0.1, 50.0, 0.01, 1.0) for _ in range(4)]
            shadow_texels = shadow_texel_world
            self._shadow_slot_light_indices = [-1, -1, -1, -1]
        else:
            shadow_has, shadow_vps, shadow_texels, shadow_pcss_params = self._render_shadow_pass(
                eye_pos, prev_fbo, vp_rect, override_lights=(eff_lights, eff_authored)
            )
        shadow_slots = getattr(self, "_shadow_slot_light_indices", [-1, -1, -1, -1])
        shadow_slot_by_light_idx = {
            int(li): si for si, li in enumerate(shadow_slots) if li is not None and int(li) >= 0
        }
        rect_tex_paths: List[str] = []
        rect_tex_map: Dict[str, int] = {}
        ies_paths: List[str] = []
        for sl in eff_lights[:self._light_ssbo.MAX_LIGHTS]:
            if int(getattr(sl, "light_type", 0)) == 2:
                tp = getattr(sl, "texture_file", None)
                if tp and tp not in rect_tex_map:
                    rect_tex_map[tp] = len(rect_tex_paths)
                    rect_tex_paths.append(tp)
            ip = getattr(sl, "ies_file", None)
            if ip:
                ies_paths.append(ip)
        rect_tex_arr_tid = int(TextureManager.get_texture_array(rect_tex_paths) or 0) if rect_tex_paths else 0
        if not rect_tex_arr_tid:
            rect_tex_map = {}
        ies_lut_tid, ies_row_map = TextureManager.get_ies_lut_texture(ies_paths) if ies_paths else (0, {})
        self._light_ssbo.upload(
            eff_lights,
            shadow_has,
            rect_tex_map=rect_tex_map,
            ies_row_map=ies_row_map,
            shadow_slot_by_light_idx=shadow_slot_by_light_idx,
        )

        view_m4 = np.array(view_mat, dtype=np.float32)
        proj_m4 = np.array(proj_mat, dtype=np.float32)
        proj_unj_m4 = np.array(proj_mat_unjittered, dtype=np.float32) if proj_mat_unjittered is not None else proj_m4
        proj_arr_unj = proj_unj_m4.ravel()
        prev_view_arr = self._prev_view_unj if self._prev_view_unj is not None else view_arr
        prev_proj_arr = self._prev_proj_unj if self._prev_proj_unj is not None else proj_arr_unj
        try:
            inv_proj = np.linalg.inv(proj_m4).astype(np.float32).ravel()
        except Exception:
            inv_proj = np.eye(4, dtype=np.float32).ravel()
        try:
            inv_view = np.linalg.inv(view_m4).astype(np.float32).ravel()
        except Exception:
            inv_view = np.eye(4, dtype=np.float32).ravel()

        cm = ColorManager.get_instance()
        v_name = cm.active_view.lower()
        is_raw = (not cm.ocio_enabled or "raw" in v_name or self.color_mode == "Raw")
        l_mode_int = 1 if self.lighting_mode == "Headlight" else (2 if self.lighting_mode == "Unlit" else 0)
        is_flat = (draw_mode == "Flat Shaded")

        # Prepare Mega-VBO + split non-Mega visible batches into Opaque / Cutout / Translucent
        self._ensure_mega_vbo()
        has_mega_data = bool(
            len(self._mega_all_indices) > 0
            or self._mega_tex_opaque_buckets
            or self._mega_tex_cutout_buckets
        )
        mega_active = bool(has_mega_data and (self._mega_vao_smooth or self._mega_vao_flat))
        mega_set = self._mega_batch_set
        mega_excl = self._mega_excluded

        opaque_buckets: Dict[int, List[Tuple[int, RenderPrimBatch, int]]] = {}
        cutout_buckets: Dict[int, List[Tuple[int, RenderPrimBatch, int]]] = {}
        mtlx_groups: Dict[Tuple[str, bool], List[Tuple[int, RenderPrimBatch, int, Any]]] = {}
        static_opaque_buckets: Dict[int, List[Any]] = {}
        static_cutout_buckets: Dict[int, List[Any]] = {}
        translucent_batches: List[Tuple[int, RenderPrimBatch, int, int]] = []
        mat_ids = self._material_ssbo.batch_mat_ids
        bucket_ids = self._material_ssbo.batch_bucket_ids
        mtlx_ctx_token = _current_gl_ctx_id() or id(self)

        self._ensure_persistent_static_groups(mega_active, mega_set, mega_excl)
        self._ensure_inst_mega_buckets(mega_active, mega_set, mega_excl)
        sg_member_set = self._static_group_member_set
        inst_mega_batch_set = self._inst_mega_member_batches
        inst_mega_sg_set = self._inst_mega_member_sgs

        selected_indices_set: Set[int] = set()
        for idx, (batch, is_sel) in zip(visible_indices_list, visible_batches):
            if is_sel:
                selected_indices_set.add(int(idx))
            mid = int(mat_ids[idx]) if idx < len(mat_ids) else 0
            bid = int(bucket_ids[idx]) if idx < len(bucket_ids) else 0
            mat_ir = getattr(batch, "material_ir", None)
            mat_path_diag = str(getattr(mat_ir, "usd_material_path", "") or "") if mat_ir is not None else ""
            if self._is_batch_translucent(batch):
                if mat_ir is not None and (getattr(mat_ir, "mtlx_topology_hash", "") or getattr(mat_ir, "mtlx_xml", "")):
                    fb_msg = "Translucent MaterialX uses HDRTranslucent GL fallback"
                    mat_ir.gl_fallback_reason = fb_msg
                    MaterialCompiler.record_diagnostic(mat_path_diag, gl_fallback_reason=fb_msg)
                translucent_batches.append((idx, batch, mid, bid))
                continue
            is_cut = bool(getattr(batch, "alpha_cutout", False) or getattr(batch, "opacity_tex_path", None))
            if self._is_batch_mtlx_gbuf(batch):
                mtlx_sh = self._mtlx_gbuf_manager.get_or_compile(
                    mtlx_ctx_token,
                    mat_ir.mtlx_topology_hash,
                    is_cut,
                    mat_ir.mtlx_xml,
                    getattr(mat_ir, "mtlx_material_name", "") or "",
                )
                if mtlx_sh is not None:
                    mat_ir.gl_fallback_reason = None
                    MaterialCompiler.record_diagnostic(mat_path_diag, clear_fallback=True)
                    mtlx_groups.setdefault((mat_ir.mtlx_topology_hash, is_cut), []).append((idx, batch, mid, mtlx_sh))
                    continue
                err_txt = self._mtlx_gbuf_manager.get_error(mtlx_ctx_token, mat_ir.mtlx_topology_hash, is_cut) or "GLSL ShaderGen failed"
                fb_msg = f"MaterialX GLSL ShaderGen fallback: {err_txt}"
                mat_ir.gl_fallback_reason = fb_msg
                MaterialCompiler.record_diagnostic(
                    mat_path_diag,
                    error=err_txt,
                    gl_fallback_reason=fb_msg,
                    error_shader_name=getattr(mat_ir, "mtlx_shader_node_name", None) or None,
                )
            elif mat_ir is not None and (getattr(mat_ir, "mtlx_topology_hash", "") or getattr(mat_ir, "mtlx_xml", "")):
                fb_reason = self._describe_mtlx_gl_fallback(batch, mat_ir, mtlx_ctx_token, is_cut)
                if fb_reason:
                    mat_ir.gl_fallback_reason = fb_reason
                    MaterialCompiler.record_diagnostic(mat_path_diag, gl_fallback_reason=fb_reason)
            if mega_active and idx in mega_set and idx not in mega_excl:
                continue
            if idx in sg_member_set:
                continue
            if id(batch) in inst_mega_batch_set:
                continue
            target = cutout_buckets if is_cut else opaque_buckets
            target.setdefault(bid, []).append((idx, batch, mid))

        # Single batched GPU compute cull pass (PointInstancers + Persistent Static Groups) with 1 shared barrier
        gbuf_indirect_map: Dict[Any, Tuple[int, int]] = {}
        cull_tasks: List[Tuple[Any, Any, int, Any, float]] = []
        cull_enabled = bool(getattr(self, "enable_screen_size_culling", True))
        base_min_px = float(getattr(self, "screen_size_cull_px", 2.5)) if cull_enabled else 0.0
        eff_min_px = (max(base_min_px, 6.0) if interactive_nav else base_min_px) if cull_enabled else 0.0
        for _, (batch, is_sel) in zip(visible_indices_list, visible_batches):
            if id(batch) in inst_mega_batch_set:
                continue
            im = getattr(batch, "instance_matrices", None)
            if im is not None and len(im) > 0:
                gb = self._ensure_batch_gpu_buffers(batch)
                if gb is not None:
                    cull_tasks.append((batch, id(batch), gb.vertex_count, None, 0.0 if is_sel else eff_min_px))

        if self.show_meshes and self._static_group_list and self._static_group_bbox_mins is not None:
            sg_mask = batch_frustum_cull(frustum_planes, self._static_group_bbox_mins, self._static_group_bbox_maxs)
            for sg_idx in np.flatnonzero(sg_mask):
                sg = self._static_group_list[int(sg_idx)]
                if sg.cull_key in inst_mega_sg_set:
                    continue
                tgt_sg = static_cutout_buckets if sg.is_cutout else static_opaque_buckets
                tgt_sg.setdefault(sg.bucket_id, []).append(sg)
                has_sel_member = bool(selected_indices_set and not sg.member_indices.isdisjoint(selected_indices_set))
                cull_tasks.append(
                    (sg, sg.cull_key, sg.vertex_count, sg.rev_token, 0.0 if has_sel_member else eff_min_px)
                )

        if self._inst_mega_buckets:
            proj_y = abs(float(proj_m4[1, 1]))
            ortho_flag = is_ortho_projection(proj_m4)
            packed_min_px: Dict[Any, Tuple[float, ...]] = {}
            for _, pack in self._inst_mega_buckets.items():
                packed_min_px[pack["cull_key"]] = tuple(
                    (0.0 if (selected_indices_set and not ms.isdisjoint(selected_indices_set)) else eff_min_px)
                    for ms in pack["member_idx_sets"]
                )
            self._gl_culler.dispatch_packed_cull_buckets(
                packed_min_px,
                frustum_planes,
                view_arr=view_arr,
                proj_y=proj_y,
                vp_h=float(vp_h),
                is_ortho=ortho_flag,
            )

        if cull_tasks:
            proj_y = abs(float(proj_m4[1, 1]))
            ortho_flag = is_ortho_projection(proj_m4)
            dispatched = self._gl_culler.dispatch_cull_batch(
                cull_tasks,
                frustum_planes,
                view_arr=view_arr,
                proj_y=proj_y,
                vp_h=float(vp_h),
                min_px_radius=eff_min_px,
                is_ortho=ortho_flag,
            )
            if dispatched is not None:
                gbuf_indirect_map = dispatched

        # 1. Slim G-Buffer FBO Setup & Clear
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._gbuf_fbo)
        GL.glViewport(0, 0, vp_w, vp_h)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glDepthMask(GL.GL_TRUE)

        zero_f = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        zero_u = np.array([0, 0, 0, 0], dtype=np.uint32)
        bg_val = 0.14 if is_raw else 0.0176
        bg_f = np.array([bg_val, bg_val, bg_val, 1.0], dtype=np.float32)
        one_f = np.array([1.0], dtype=np.float32)
        for ci in (0, 1, 2, 4):
            GL.glClearBufferfv(GL.GL_COLOR, ci, zero_f)
        GL.glClearBufferuiv(GL.GL_COLOR, 3, zero_u)
        GL.glClearBufferfv(GL.GL_COLOR, 5, bg_f)
        GL.glClearBufferfv(GL.GL_DEPTH, 0, one_f)

        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._material_ssbo._ssbo)
        if getattr(self._material_ssbo, "udim_ssbo", 0):
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._material_ssbo.udim_ssbo)

        def _bind_gbuf_common(sh):
            GL.glUseProgram(sh.program)
            GL.glUniformMatrix4fv(sh.loc_view, 1, GL.GL_FALSE, view_arr)
            if sh.loc_prev_view != -1:
                GL.glUniformMatrix4fv(sh.loc_prev_view, 1, GL.GL_FALSE, prev_view_arr)
            GL.glUniformMatrix4fv(sh.loc_proj, 1, GL.GL_FALSE, proj_arr)
            if sh.loc_proj_unjittered != -1:
                GL.glUniformMatrix4fv(sh.loc_proj_unjittered, 1, GL.GL_FALSE, proj_arr_unj)
            if sh.loc_prev_proj_unjittered != -1:
                GL.glUniformMatrix4fv(sh.loc_prev_proj_unjittered, 1, GL.GL_FALSE, prev_proj_arr)
            GL.glUniform3fv(sh.loc_eye_pos, 1, eye_arr)
            if sh.loc_lighting_mode != -1:
                GL.glUniform1i(sh.loc_lighting_mode, l_mode_int)
            if sh.loc_show_textures != -1:
                GL.glUniform1i(sh.loc_show_textures, 1 if self.show_textures else 0)

        def _emit_mega_bucket_mdi(
            sh,
            mega_vao: int,
            b_indices: np.ndarray,
            b_firsts: np.ndarray,
            b_counts: np.ndarray,
            tex_arr_id: int,
            norm_arr_id: int = 0,
            scalar_arr_id: int = 0,
        ) -> int:
            if len(b_indices) == 0:
                return 0
            m_mask = visible_mask[b_indices]
            if mega_excl:
                for pos_i, bi in enumerate(b_indices):
                    if int(bi) in mega_excl:
                        m_mask[pos_i] = False
            if not np.any(m_mask):
                return 0
            GL.glBindVertexArray(mega_vao)
            GL.glUniform1i(sh.loc_use_instancing, 0)
            if sh.loc_use_prev_instancing != -1:
                GL.glUniform1i(sh.loc_use_prev_instancing, 0)
            if sh.loc_use_prev_pos != -1:
                GL.glUniform1i(sh.loc_use_prev_pos, 0)
            GL.glUniform1i(sh.loc_use_vertex_mat_id, 1)
            if tex_arr_id:
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_arr_id)
                GL.glUniform1i(sh.loc_has_tex_array, 1)
            else:
                GL.glUniform1i(sh.loc_has_tex_array, 0)
            if getattr(sh, "loc_has_norm_array", -1) != -1:
                if norm_arr_id:
                    GL.glActiveTexture(GL.GL_TEXTURE6)
                    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, norm_arr_id)
                    GL.glUniform1i(sh.loc_has_norm_array, 1)
                else:
                    GL.glUniform1i(sh.loc_has_norm_array, 0)
            if getattr(sh, "loc_has_scalar_array", -1) != -1:
                if scalar_arr_id:
                    GL.glActiveTexture(GL.GL_TEXTURE7)
                    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, scalar_arr_id)
                    GL.glUniform1i(sh.loc_has_scalar_array, 1)
                else:
                    GL.glUniform1i(sh.loc_has_scalar_array, 0)
            if sh.loc_pick_id != -1:
                GL.glUniform1ui(sh.loc_pick_id, 0)
            GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, self._IDENTITY_4X4_F32)
            if sh.loc_prev_model != -1:
                GL.glUniformMatrix4fv(sh.loc_prev_model, 1, GL.GL_FALSE, self._IDENTITY_4X4_F32)
            GL.glUniformMatrix3fv(sh.loc_norm_mat, 1, GL.GL_FALSE, self._IDENTITY_3X3_F32)
            f_arr = np.ascontiguousarray(b_firsts[m_mask], dtype=np.int32)
            c_arr = np.ascontiguousarray(b_counts[m_mask], dtype=np.int32)
            GL.glMultiDrawArrays(GL.GL_TRIANGLES, f_arr, c_arr, int(len(f_arr)))
            return 1

        tex_arrays = self._material_ssbo.bucket_tex_arrays
        norm_arrays = getattr(self._material_ssbo, "bucket_norm_arrays", ())
        scalar_arrays = getattr(self._material_ssbo, "bucket_scalar_arrays", ())
        mega_untex_mdi_calls = 0
        mega_tex_op_mdi_calls = 0
        mega_tex_cut_mdi_calls = 0
        inst_mega_op_mdi_calls = 0
        inst_mega_cut_mdi_calls = 0

        def _emit_inst_mega_buckets(sh, is_cut_flag: bool) -> int:
            if not self._inst_mega_buckets:
                return 0
            calls = 0
            for (b_cut, bid), pack in self._inst_mega_buckets.items():
                if bool(b_cut) != bool(is_cut_flag):
                    continue
                vao = pack["vao_flat"] if is_flat else pack["vao_smooth"]
                if not vao:
                    continue
                tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and self.show_textures) else 0
                norm_arr_id = int(norm_arrays[bid]) if (bid < len(norm_arrays) and self.show_textures) else 0
                scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and self.show_textures) else 0
                if tex_arr_id:
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_arr_id)
                    GL.glUniform1i(sh.loc_has_tex_array, 1)
                else:
                    GL.glUniform1i(sh.loc_has_tex_array, 0)
                if getattr(sh, "loc_has_norm_array", -1) != -1:
                    if norm_arr_id:
                        GL.glActiveTexture(GL.GL_TEXTURE6)
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, norm_arr_id)
                        GL.glUniform1i(sh.loc_has_norm_array, 1)
                    else:
                        GL.glUniform1i(sh.loc_has_norm_array, 0)
                if getattr(sh, "loc_has_scalar_array", -1) != -1:
                    if scalar_arr_id:
                        GL.glActiveTexture(GL.GL_TEXTURE7)
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, scalar_arr_id)
                        GL.glUniform1i(sh.loc_has_scalar_array, 1)
                    else:
                        GL.glUniform1i(sh.loc_has_scalar_array, 0)
                GL.glBindVertexArray(vao)
                GL.glUniform1i(sh.loc_use_instancing, 1)
                if sh.loc_use_prev_instancing != -1:
                    GL.glUniform1i(sh.loc_use_prev_instancing, 1)
                if sh.loc_use_prev_pos != -1:
                    GL.glUniform1i(sh.loc_use_prev_pos, 0)
                GL.glUniform1i(sh.loc_use_vertex_mat_id, 1)
                if sh.loc_pick_id != -1:
                    GL.glUniform1ui(sh.loc_pick_id, 0)
                GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, pack["cmd_buf"])
                GL.glMultiDrawArraysIndirect(GL.GL_TRIANGLES, ctypes.c_void_p(0), int(pack["n_cmds"]), 16)
                GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, 0)
                calls += 1
            if calls > 0:
                GL.glBindVertexArray(0)
                GL.glUniform1i(sh.loc_use_vertex_mat_id, 0)
            return calls

        # 1a. Solid Opaque Pass (NO discard -> Hardware Early-Z)
        sh_op = self.gbuf_opaque_shader
        _bind_gbuf_common(sh_op)
        if mega_active:
            mega_vao = self._mega_vao_flat if is_flat else self._mega_vao_smooth
            if mega_vao:
                if len(self._mega_all_indices) > 0:
                    mega_untex_mdi_calls += _emit_mega_bucket_mdi(
                        sh_op, mega_vao, self._mega_all_indices, self._mega_all_firsts, self._mega_all_counts, 0, 0, 0
                    )
                for bid, (b_inds, b_firsts, b_counts) in self._mega_tex_opaque_buckets.items():
                    tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and self.show_textures) else 0
                    norm_arr_id = int(norm_arrays[bid]) if (bid < len(norm_arrays) and self.show_textures) else 0
                    scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and self.show_textures) else 0
                    mega_tex_op_mdi_calls += _emit_mega_bucket_mdi(
                        sh_op, mega_vao, b_inds, b_firsts, b_counts, tex_arr_id, norm_arr_id, scalar_arr_id
                    )
        inst_mega_op_mdi_calls += _emit_inst_mega_buckets(sh_op, False)
        op_inst, op_dir = self._draw_gbuffer_bucket_pass(
            sh_op,
            opaque_buckets,
            is_flat,
            frustum_planes,
            indirect_map=gbuf_indirect_map,
            static_buckets_dict=static_opaque_buckets,
        )

        # 1b. Alpha Cutout Pass (separate shader with discard)
        cut_inst, cut_dir = 0, 0
        has_inst_mega_cut = any(b_cut for (b_cut, _) in self._inst_mega_buckets)
        if cutout_buckets or static_cutout_buckets or has_inst_mega_cut or (mega_active and self._mega_tex_cutout_buckets):
            sh_cut = self.gbuf_cutout_shader
            _bind_gbuf_common(sh_cut)
            if mega_active and self._mega_tex_cutout_buckets:
                mega_vao = self._mega_vao_flat if is_flat else self._mega_vao_smooth
                if mega_vao:
                    for bid, (b_inds, b_firsts, b_counts) in self._mega_tex_cutout_buckets.items():
                        tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and self.show_textures) else 0
                        norm_arr_id = int(norm_arrays[bid]) if (bid < len(norm_arrays) and self.show_textures) else 0
                        scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and self.show_textures) else 0
                        mega_tex_cut_mdi_calls += _emit_mega_bucket_mdi(
                            sh_cut, mega_vao, b_inds, b_firsts, b_counts, tex_arr_id, norm_arr_id, scalar_arr_id
                        )
            inst_mega_cut_mdi_calls += _emit_inst_mega_buckets(sh_cut, True)
            cut_inst, cut_dir = self._draw_gbuffer_bucket_pass(
                sh_cut,
                cutout_buckets,
                is_flat,
                frustum_planes,
                indirect_map=gbuf_indirect_map,
                static_buckets_dict=static_cutout_buckets,
            )

        # 1c. Per-topology MaterialX GLSL G-Buffer Pass
        mtlx_inst, mtlx_dir = self._draw_mtlx_gbuffer_pass(
            mtlx_groups,
            is_flat,
            frustum_planes,
            gbuf_indirect_map,
            view_arr,
            prev_view_arr,
            proj_arr,
            proj_arr_unj,
            prev_proj_arr,
            eye_arr,
            l_mode_int,
        )

        self.last_draw_call_stats = {
            "mega_baked_batches": int(len(self._mega_batch_set)),
            "mega_untex_mdi_calls": int(mega_untex_mdi_calls),
            "mega_tex_opaque_mdi_calls": int(mega_tex_op_mdi_calls),
            "mega_tex_cutout_mdi_calls": int(mega_tex_cut_mdi_calls),
            "inst_mega_opaque_mdi_calls": int(inst_mega_op_mdi_calls),
            "inst_mega_cutout_mdi_calls": int(inst_mega_cut_mdi_calls),
            "instanced_calls": int(op_inst + cut_inst + mtlx_inst + inst_mega_op_mdi_calls + inst_mega_cut_mdi_calls),
            "direct_calls": int(op_dir + cut_dir + mtlx_dir),
            "mtlx_instanced_calls": int(mtlx_inst),
            "mtlx_direct_calls": int(mtlx_dir),
            "mtlx_compile_count": int(self._mtlx_gbuf_manager.compile_count),
            "total_gbuf_draw_calls": int(
                mega_untex_mdi_calls
                + mega_tex_op_mdi_calls
                + mega_tex_cut_mdi_calls
                + inst_mega_op_mdi_calls
                + inst_mega_cut_mdi_calls
                + op_inst
                + cut_inst
                + op_dir
                + cut_dir
                + mtlx_inst
                + mtlx_dir
            ),
        }

        # 1c. Sky G-Buffer MRT Pass (RT5 + translation-free velocity)
        if (
            self.lighting_mode != "Default Lights"
            and self.show_dome_background
            and self.dome_intensity > 1e-6
            and (self.has_dome_light or self.dome_texture_path)
            and self.sky_gbuf_shader.is_valid
        ):
            self._ensure_sky_vao()
            ssh = self.sky_gbuf_shader
            GL.glDepthMask(GL.GL_FALSE)
            GL.glUseProgram(ssh.program)
            vm_nt = view_m4.copy()
            vm_nt[3, :3] = 0.0
            pvm_nt = prev_view_arr.reshape(4, 4).copy()
            pvm_nt[3, :3] = 0.0
            GL.glUniformMatrix4fv(ssh.loc_view_no_trans, 1, GL.GL_FALSE, vm_nt.ravel())
            GL.glUniformMatrix4fv(ssh.loc_prev_view_no_trans, 1, GL.GL_FALSE, pvm_nt.ravel())
            GL.glUniformMatrix4fv(ssh.loc_proj, 1, GL.GL_FALSE, proj_arr)
            GL.glUniformMatrix4fv(ssh.loc_proj_unjittered, 1, GL.GL_FALSE, proj_arr_unj)
            GL.glUniformMatrix4fv(ssh.loc_prev_proj_unjittered, 1, GL.GL_FALSE, prev_proj_arr)
            if self.dome_texture_path:
                dome_tex_id = (
                    TextureManager.peek_texture(self.dome_texture_path)
                    if getattr(self, "_defer_uncached_dome_ibl", False)
                    else TextureManager.get_texture(self.dome_texture_path)
                )
            else:
                dome_tex_id = 0
            if dome_tex_id:
                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, dome_tex_id)
                GL.glUniform1i(ssh.loc_has_sky_map, 1)
            else:
                GL.glUniform1i(ssh.loc_has_sky_map, 0)
            GL.glUniform3f(ssh.loc_sky_color, *self.dome_color)
            GL.glUniform1f(ssh.loc_sky_intensity, self.dome_intensity)
            if ssh.loc_sky_rot_mat != -1:
                GL.glUniformMatrix3fv(ssh.loc_sky_rot_mat, 1, GL.GL_FALSE, self.dome_rotation_mat)
            dcs = cm.resolve_file_colorspace(self.dome_texture_path).lower() if self.dome_texture_path else ""
            dcs_idx = 0 if "srgb encoded" in dcs else (2 if "acescg" in dcs else (3 if "aces2065" in dcs else 1))
            if getattr(ssh, "loc_dome_format", -1) != -1:
                GL.glUniform1i(ssh.loc_dome_format, int(getattr(self, "dome_texture_format", 0) or 0))
            GL.glUniform1i(ssh.loc_dome_colorspace, dcs_idx)
            GL.glBindVertexArray(self._sky_vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self.sky_sphere_verts))
            GL.glBindVertexArray(0)
            GL.glDepthMask(GL.GL_TRUE)

        GL.glBindVertexArray(0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUseProgram(0)

        # Mandatory Barrier between G-Buffer/Sky FBO writes and Compute reads/imageLoad
        GL.glMemoryBarrier(
            GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
            | GL.GL_TEXTURE_FETCH_BARRIER_BIT
            | GL.GL_FRAMEBUFFER_BARRIER_BIT
        )

        # 2. Cluster Build Compute Pass
        tx, ty, tz = self._cluster_dims
        cb = self.cluster_build_cs
        GL.glUseProgram(cb.program)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, self._light_ssbo._ssbo)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._cluster_grid_ssbo)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, self._cluster_index_ssbo)
        GL.glUniform1i(cb.loc_num_lights, self._light_ssbo.num_lights)
        GL.glUniform2i(cb.loc_viewport_size, vp_w, vp_h)
        GL.glUniform3i(cb.loc_cluster_dims, tx, ty, tz)
        GL.glUniformMatrix4fv(cb.loc_view, 1, GL.GL_FALSE, view_arr)
        GL.glUniformMatrix4fv(cb.loc_inv_proj, 1, GL.GL_FALSE, inv_proj)
        if getattr(cb, "loc_meters_per_unit", -1) != -1:
            GL.glUniform1f(cb.loc_meters_per_unit, float(getattr(self, "stage_meters_per_unit", 1.0)))
        GL.glDispatchCompute((tx + 7) >> 3, (ty + 7) >> 3, (tz + 3) >> 2)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

        # 3. Optional XeGTAO Compute / Deferred SSAO & Hi-Z Depth Pyramid
        gtao_active = False
        ao_mode_now = str(getattr(self, "ao_mode", "XeGTAO"))
        if (not is_draft) and bool(getattr(self, "enable_ao", False)) and ao_mode_now != "Off":
            if ao_mode_now == "SSAO":
                gtao_active = self._run_deferred_ssao_pass(vp_w, vp_h, proj_m4, inv_proj)
            else:
                gtao_active = self._run_xegtao_pass(vp_w, vp_h, proj_m4, inv_proj)

        want_ssr = (not is_draft) and bool(getattr(self, "enable_ssr", True)) and bool(self.enable_specular) and l_mode_int == 0 and eff_authored and (not interactive_nav)
        want_ssgi = (not is_draft) and bool(getattr(self, "enable_ssgi", True)) and bool(self.enable_diffuse) and l_mode_int == 0 and eff_authored and (not interactive_nav)
        want_refract_hiz = (not is_draft) and bool(getattr(self, "enable_refraction", True)) and bool(translucent_batches) and (not interactive_nav)
        gl3_ok = self._ensure_gl3_buffers(vp_w, vp_h, bool(getattr(self, "ssgi_half_res", True)))
        hiz_ok = False
        if gl3_ok and (want_ssr or want_ssgi or want_refract_hiz):
            hiz_ok = self._run_hiz_depth_pass(vp_w, vp_h)

        # 4. Clustered Lighting Compute Pass (Split Diffuse/Spec HDR + LTC + PCSS + SSR/SSGI)
        brdf_lut = TextureManager.get_brdf_lut(128)
        pre_cube = int(dome_bundle.get("prefilter_cubemap", 0)) if dome_bundle else 0
        use_ltc = (not is_draft) and bool(getattr(self, "enable_ltc_lights", True)) and (not interactive_nav)
        ltc1_tid, ltc2_tid = LTCTextureManager.get_ltc_textures() if use_ltc else (0, 0)
        sh_mode_str = str(getattr(self, "shadow_mode", "PCSS"))
        sh_mode_int = (2 if sh_mode_str == "PCSS" else (1 if sh_mode_str == "PCF" else 0)) if (self.enable_shadows and not is_draft) else 0
        eff_shadow_on = bool(self.enable_shadows and not is_draft and sh_mode_int > 0)
        lc = self.clustered_lighting_cs
        tile_offsets = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]

        def _dispatch_clustered_lighting(bind_ssr: bool, bind_ssgi: bool):
            GL.glUseProgram(lc.program)
            GL.glBindImageTexture(0, self._tex_diff_irrad, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
            GL.glBindImageTexture(1, self._tex_spec_emissive, 0, GL.GL_FALSE, 0, GL.GL_READ_WRITE, GL.GL_RGBA16F)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._material_ssbo._ssbo)
            if getattr(self._material_ssbo, "udim_ssbo", 0):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._material_ssbo.udim_ssbo)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, self._light_ssbo._ssbo)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._cluster_grid_ssbo)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, self._cluster_index_ssbo)

            for unit, tid in (
                (0, self._gbuf_rt0),
                (1, self._gbuf_rt1),
                (2, self._gbuf_rt2),
                (3, self._gbuf_rt3_id),
                (4, self._gbuf_depth_tex),
            ):
                GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, tid)

            GL.glActiveTexture(GL.GL_TEXTURE5)
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, pre_cube)
            GL.glActiveTexture(GL.GL_TEXTURE6)
            GL.glBindTexture(GL.GL_TEXTURE_2D, brdf_lut)
            GL.glActiveTexture(GL.GL_TEXTURE7)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._shadow_tex if (eff_shadow_on and self._shadow_tex) else 0)
            GL.glActiveTexture(GL.GL_TEXTURE8)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._gtao_tex if gtao_active else 0)
            GL.glActiveTexture(GL.GL_TEXTURE9)
            GL.glBindTexture(GL.GL_TEXTURE_2D, ltc1_tid if use_ltc else 0)
            GL.glActiveTexture(GL.GL_TEXTURE10)
            GL.glBindTexture(GL.GL_TEXTURE_2D, ltc2_tid if use_ltc else 0)
            GL.glActiveTexture(GL.GL_TEXTURE11)
            GL.glBindTexture(GL.GL_TEXTURE_2D, getattr(self, "_ssr_tex", 0) if bind_ssr else 0)
            GL.glActiveTexture(GL.GL_TEXTURE12)
            GL.glBindTexture(GL.GL_TEXTURE_2D, getattr(self, "_ssgi_tex", 0) if bind_ssgi else 0)
            GL.glActiveTexture(GL.GL_TEXTURE13)
            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, rect_tex_arr_tid)
            GL.glActiveTexture(GL.GL_TEXTURE14)
            GL.glBindTexture(GL.GL_TEXTURE_2D, ies_lut_tid)

            locs = lc.locs
            if locs.get("u_has_rect_tex_array", -1) != -1:
                GL.glUniform1i(locs["u_has_rect_tex_array"], 1 if rect_tex_arr_tid else 0)
            if locs.get("u_has_ies_lut", -1) != -1:
                GL.glUniform1i(locs["u_has_ies_lut"], 1 if ies_lut_tid else 0)
            if locs.get("u_ies_count", -1) != -1:
                GL.glUniform1i(locs["u_ies_count"], len(ies_row_map))
            if locs.get("u_use_gtao", -1) != -1:
                GL.glUniform1i(locs["u_use_gtao"], 1 if gtao_active else 0)
            if locs.get("u_enable_specular_occlusion", -1) != -1:
                GL.glUniform1i(locs["u_enable_specular_occlusion"], 1 if bool(getattr(self, "enable_specular_occlusion", True)) else 0)
            if locs.get("u_use_ltc_lights", -1) != -1:
                GL.glUniform1i(locs["u_use_ltc_lights"], 1 if (use_ltc and ltc1_tid and ltc2_tid) else 0)
            if locs.get("u_use_ssr", -1) != -1:
                GL.glUniform1i(locs["u_use_ssr"], 1 if bind_ssr else 0)
            if locs.get("u_use_ssgi", -1) != -1:
                GL.glUniform1i(locs["u_use_ssgi"], 1 if bind_ssgi else 0)
            if locs.get("u_ssgi_intensity", -1) != -1:
                GL.glUniform1f(locs["u_ssgi_intensity"], float(getattr(self, "ssgi_intensity", 1.0)))
            GL.glUniform2i(locs["u_viewport_size"], vp_w, vp_h)
            GL.glUniform3i(locs["u_cluster_dims"], tx, ty, tz)
            GL.glUniformMatrix4fv(locs["u_inv_proj"], 1, GL.GL_FALSE, inv_proj)
            GL.glUniformMatrix4fv(locs["u_inv_view"], 1, GL.GL_FALSE, inv_view)
            GL.glUniform3fv(locs["u_eye_pos"], 1, eye_arr)
            GL.glUniform1i(locs["u_lighting_mode"], l_mode_int)
            GL.glUniform1i(locs["u_has_authored_lights"], 1 if eff_authored else 0)
            GL.glUniform1i(locs["u_num_lights"], self._light_ssbo.num_lights)
            if locs.get("u_meters_per_unit", -1) != -1:
                GL.glUniform1f(locs["u_meters_per_unit"], float(getattr(self, "stage_meters_per_unit", 1.0)))
            GL.glUniform1i(locs["u_enable_diffuse"], 1 if self.enable_diffuse else 0)
            GL.glUniform1i(locs["u_enable_specular"], 1 if self.enable_specular else 0)
            GL.glUniform1i(locs["u_enable_shadows"], 1 if eff_shadow_on else 0)
            if locs.get("u_shadow_mode", -1) != -1:
                GL.glUniform1i(locs["u_shadow_mode"], sh_mode_int)
            if locs.get("u_interactive_fast", -1) != -1:
                GL.glUniform1i(locs["u_interactive_fast"], 1 if interactive_nav else 0)
            GL.glUniform1i(locs["u_has_dome_light"], 1 if dome_active else 0)
            GL.glUniform1i(locs["u_has_dome_ibl"], 1 if (dome_bundle and pre_cube) else 0)
            GL.glUniform3f(locs["u_dome_color"], *self.dome_color)
            GL.glUniform1f(locs["u_dome_intensity"], self.dome_intensity if dome_active else 0.0)
            if locs.get("u_dome_rot_mat", -1) != -1:
                GL.glUniformMatrix3fv(locs["u_dome_rot_mat"], 1, GL.GL_FALSE, self.dome_rotation_mat)
            if locs.get("u_prefilter_max_mip", -1) != -1:
                GL.glUniform1f(locs["u_prefilter_max_mip"], float(dome_bundle.get("prefilter_max_mip", 4.0)) if dome_bundle else 4.0)
            if locs.get("u_sh_coeffs", -1) != -1:
                sh_arr = dome_bundle.get("sh_coeffs") if dome_bundle else np.zeros((9, 3), dtype=np.float32)
                GL.glUniform3fv(locs["u_sh_coeffs"], 9, np.ascontiguousarray(sh_arr, dtype=np.float32))

            for si in range(4):
                GL.glUniform1i(locs[f"u_light_has_shadow[{si}]"], shadow_has[si])
                src_li = shadow_slots[si] if si < len(shadow_slots) else -1
                is_virt = 1 if (self.lighting_mode == "Scene Lights" and 0 <= src_li < len(eff_lights) and eff_lights[src_li].is_dome_virtual) else 0
                if locs.get(f"u_light_is_dome_virtual[{si}]", -1) != -1:
                    GL.glUniform1i(locs[f"u_light_is_dome_virtual[{si}]"], is_virt)
                if locs.get(f"u_shadow_world_texel[{si}]", -1) != -1:
                    GL.glUniform1f(locs[f"u_shadow_world_texel[{si}]"], float(shadow_texels[si]))
                if locs.get(f"u_shadow_pcss_params[{si}]", -1) != -1:
                    GL.glUniform4f(locs[f"u_shadow_pcss_params[{si}]"], *shadow_pcss_params[si])
                GL.glUniformMatrix4fv(locs[f"u_light_vp[{si}]"], 1, GL.GL_FALSE, shadow_vps[si].ravel())
                GL.glUniform2f(locs[f"u_shadow_tile_offsets[{si}]"], *tile_offsets[si])
            if locs.get("u_shadow_pcf_radius", -1) != -1:
                GL.glUniform1f(locs["u_shadow_pcf_radius"], float(self.shadow_pcf_radius))
            if locs.get("u_shadow_normal_bias", -1) != -1:
                GL.glUniform1f(locs["u_shadow_normal_bias"], float(self.shadow_normal_bias))
            if locs.get("u_shadow_atlas_size", -1) != -1:
                GL.glUniform1f(locs["u_shadow_atlas_size"], float(self.shadow_map_size))
            if locs.get("u_shadow_frame_jitter", -1) != -1:
                use_tj = bool(getattr(self, "enable_aa", True)) and str(getattr(self, "aa_mode", "TAA")) == "TAA"
                sj = ((int(getattr(self, "_taa_frame_idx", 0)) % 16) * 0.61803398875) if use_tj else 0.0
                GL.glUniform1f(locs["u_shadow_frame_jitter"], float(sj))

            GL.glDispatchCompute((vp_w + 7) >> 3, (vp_h + 7) >> 3, 1)
            GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)
            GL.glBindImageTexture(0, 0, 0, GL.GL_FALSE, 0, GL.GL_WRITE_ONLY, GL.GL_RGBA16F)
            GL.glBindImageTexture(1, 0, 0, GL.GL_FALSE, 0, GL.GL_READ_WRITE, GL.GL_RGBA16F)
            GL.glUseProgram(0)

        # Frame-1 HDR warmup for single-frame SSR/SSGI responsiveness (preserving RT5 emissive/sky)
        if gl3_ok and hiz_ok and (want_ssr or want_ssgi) and not getattr(self, "_prev_hdr_valid", False):
            has_copy_img = hasattr(GL, "glCopyImageSubData") and bool(getattr(self, "_ssss_tmp_tex", 0))
            if has_copy_img:
                GL.glCopyImageSubData(
                    self._tex_spec_emissive, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                    self._ssss_tmp_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                    vp_w, vp_h, 1,
                )
            _dispatch_clustered_lighting(False, False)
            self._composite_opaque_to_hdr_scene(vp_w, vp_h)
            self._snapshot_hdr_mipmap(vp_w, vp_h, self._prev_hdr_fbo, self._prev_hdr_tex)
            self._prev_hdr_valid = True
            self._prev_vp_unj = (view_m4 @ proj_m4).astype(np.float32).ravel()
            if has_copy_img:
                GL.glCopyImageSubData(
                    self._ssss_tmp_tex, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                    self._tex_spec_emissive, GL.GL_TEXTURE_2D, 0, 0, 0, 0,
                    vp_w, vp_h, 1,
                )
                GL.glMemoryBarrier(GL.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL.GL_TEXTURE_FETCH_BARRIER_BIT)

        ssr_ok, ssgi_ok = (False, False)
        if gl3_ok and hiz_ok and (want_ssr or want_ssgi) and getattr(self, "_prev_hdr_valid", False):
            cur_vp = (view_m4 @ proj_m4).astype(np.float32).ravel()
            p_vp = self._prev_vp_unj if self._prev_vp_unj is not None else cur_vp
            ssr_ok, ssgi_ok = self._run_ssr_ssgi_passes(
                vp_w, vp_h, proj_m4, inv_proj, inv_view, p_vp, want_ssr, want_ssgi
            )

        _dispatch_clustered_lighting(ssr_ok, ssgi_ok)

        # 4b. Jimenez Separable SSS strictly on demodulated diffuse irradiance (leaves tex_spec_emissive untouched!)
        if (not is_draft) and bool(getattr(self, "enable_ssss", True)) and bool(self.enable_diffuse) and l_mode_int != 2 and gl3_ok:
            if any(float(getattr(b, "subsurface", 0.0)) > 0.005 for _, (b, _) in zip(visible_indices_list, visible_batches)):
                self._run_ssss_pass(vp_w, vp_h, proj_m4, inv_proj)

        # 4c. Composite Split Diffuse/Spec HDR -> _hdr_scene_fbo
        self._composite_opaque_to_hdr_scene(vp_w, vp_h)

        def _is_thin_sheet_translucent(b: RenderPrimBatch) -> bool:
            if bool(getattr(b, "thin_walled", False)):
                return True
            if not bool(getattr(self, "translucent_fast_single_pass", True)):
                return False
            wmin = getattr(b, "world_bbox_min", None)
            wmax = getattr(b, "world_bbox_max", None)
            if wmin is not None and wmax is not None:
                ext = np.asarray(wmax, dtype=np.float32) - np.asarray(wmin, dtype=np.float32)
            else:
                return False
            e_min = float(np.min(np.abs(ext)))
            e_max = float(np.max(np.abs(ext)))
            return e_max >= 0.25 and e_min <= 0.08 and e_min < e_max * 0.08

        # 5. Forward Translucent / Glass Pass (Refraction Mip Snapshot + Backface Thickness + Snell IOR)
        if translucent_batches and self.hdr_translucent_shader.is_valid:
            tsh = self.hdr_translucent_shader
            ex, ey, ez = float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2])
            is_ortho = 1 if abs(float(proj_m4[2, 3])) < 1e-5 else 0
            use_refract = (not is_draft) and bool(getattr(self, "enable_refraction", True)) and gl3_ok and (not interactive_nav)
            solid_refract_batches = [
                item for item in translucent_batches
                if float(getattr(item[1], "transmission", 0.0)) > 0.01
                and float(getattr(item[1], "metallic", 0.0)) < 0.99
                and not _is_thin_sheet_translucent(item[1])
            ] if use_refract else []

            if use_refract:
                self._snapshot_hdr_mipmap(vp_w, vp_h, self._refract_fbo, self._scene_refract_tex)

            use_cpp_tr_pref = bool(
                getattr(self, "use_cpp_gl_batch_draw", True)
                and _NATIVE is not None
                and hasattr(_NATIVE, "gl_batch_draw_translucent")
            )

            has_back_depth = False
            if use_refract and solid_refract_batches and self.refract_backdepth_shader.is_valid and getattr(self, "_refract_backdepth_fbo", 0):
                bsh = self.refract_backdepth_shader
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._refract_backdepth_fbo)
                GL.glViewport(0, 0, vp_w, vp_h)
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glDepthFunc(GL.GL_GREATER)
                GL.glDepthMask(GL.GL_TRUE)
                GL.glClearDepth(0.0)
                GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
                GL.glDisable(GL.GL_CULL_FACE)
                GL.glUseProgram(bsh.program)
                GL.glUniformMatrix4fv(bsh.loc_view, 1, GL.GL_FALSE, view_arr)
                GL.glUniformMatrix4fv(bsh.loc_proj, 1, GL.GL_FALSE, proj_arr)
                bd_static_meta = []
                bd_static_mats = []
                bd_inst_meta = []
                bd_inst_ext = []
                bd_inst_mats_l = []
                bd_inst_off = 0
                for _, batch, _, _ in solid_refract_batches:
                    gpu_buf = self._ensure_batch_gpu_buffers(batch)
                    if gpu_buf is None:
                        continue
                    vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                    if not vao:
                        continue
                    im = getattr(batch, "instance_matrices", None)
                    if im is not None and len(im) > 0:
                        if use_cpp_tr_pref and hasattr(_NATIVE, "gl_batch_draw_translucent_instanced"):
                            arr_m = np.ascontiguousarray(im, dtype=np.float32).reshape(-1, 16)
                            bd_inst_meta.append((vao, 0, int(gpu_buf.vertex_count), 0, 0, 0, 0, 3, bd_inst_off, int(arr_m.shape[0])))
                            bd_inst_ext.append(1.0)
                            bd_inst_mats_l.append(arr_m)
                            bd_inst_off += int(arr_m.shape[0])
                        else:
                            GL.glBindVertexArray(vao)
                            GL.glUniform1i(bsh.loc_use_instancing, 1)
                            self._bind_instance_vbo(im)
                            GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(im))
                            self._unbind_instance_attribs()
                    else:
                        if use_cpp_tr_pref:
                            m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                            row_m = np.empty((26,), dtype=np.float32)
                            row_m[:16] = m_f32
                            row_m[16:25] = 0.0
                            row_m[25] = 1.0
                            bd_static_meta.append((vao, 0, int(gpu_buf.vertex_count), 0, 0, 0, 0, 3))
                            bd_static_mats.append(row_m)
                        else:
                            GL.glBindVertexArray(vao)
                            GL.glUniform1i(bsh.loc_use_instancing, 0)
                            m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                            GL.glUniformMatrix4fv(bsh.loc_model, 1, GL.GL_FALSE, m_f32)
                            GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)
                if bd_static_meta:
                    locs_bd = (-1, -1, -1, -1, int(bsh.loc_use_instancing), int(bsh.loc_model), -1, -1, -1)
                    _NATIVE.gl_batch_draw_translucent(
                        locs_bd, False,
                        np.asarray(bd_static_meta, dtype=np.uint32),
                        np.ascontiguousarray(bd_static_mats, dtype=np.float32),
                    )
                if bd_inst_meta:
                    if not self._instance_vbo:
                        self._instance_vbo = int(GL.glGenBuffers(1))
                    locs_bdi = (-1, -1, -1, -1, int(bsh.loc_use_instancing), -1, -1, -1, -1)
                    _NATIVE.gl_batch_draw_translucent_instanced(
                        locs_bdi, False, int(self._instance_vbo),
                        np.asarray(bd_inst_meta, dtype=np.uint32),
                        np.asarray(bd_inst_ext, dtype=np.float32),
                        np.ascontiguousarray(np.concatenate(bd_inst_mats_l, axis=0), dtype=np.float32),
                    )
                GL.glClearDepth(1.0)
                GL.glDepthFunc(GL.GL_LEQUAL)
                GL.glBindVertexArray(0)
                GL.glUseProgram(0)
                has_back_depth = True

            def _tdist2(item):
                c = (item[1].world_bbox_min + item[1].world_bbox_max) * 0.5
                return (float(c[0]) - ex) ** 2 + (float(c[1]) - ey) ** 2 + (float(c[2]) - ez) ** 2

            translucent_sorted = sorted(translucent_batches, key=_tdist2, reverse=True)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._hdr_scene_fbo)
            GL.glViewport(0, 0, vp_w, vp_h)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
            GL.glDepthMask(GL.GL_FALSE)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glUseProgram(tsh.program)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._material_ssbo._ssbo)
            if getattr(self._material_ssbo, "udim_ssbo", 0):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._material_ssbo.udim_ssbo)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, self._light_ssbo._ssbo)
            if getattr(self, "_cluster_grid_ssbo", 0) and getattr(self, "_cluster_index_ssbo", 0):
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, self._cluster_grid_ssbo)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, self._cluster_index_ssbo)
            GL.glUniformMatrix4fv(tsh.loc_view, 1, GL.GL_FALSE, view_arr)
            GL.glUniformMatrix4fv(tsh.loc_proj, 1, GL.GL_FALSE, proj_arr)
            GL.glUniform3fv(tsh.loc_eye_pos, 1, eye_arr)
            GL.glUniform1i(tsh.loc_num_lights, self._light_ssbo.num_lights)
            if getattr(tsh, "loc_cluster_dims", -1) != -1:
                GL.glUniform3i(tsh.loc_cluster_dims, int(tx), int(ty), int(tz))
            GL.glUniform1i(tsh.loc_lighting_mode, l_mode_int)
            GL.glUniform1i(tsh.loc_has_authored_lights, 1 if eff_authored else 0)
            GL.glUniform1i(tsh.loc_enable_diffuse, 1 if self.enable_diffuse else 0)
            GL.glUniform1i(tsh.loc_enable_specular, 1 if self.enable_specular else 0)
            GL.glUniform1i(tsh.loc_show_textures, 1 if self.show_textures else 0)
            GL.glUniform1i(tsh.loc_has_dome_light, 1 if dome_active else 0)
            GL.glUniform1i(tsh.loc_has_dome_ibl, 1 if (dome_bundle and pre_cube) else 0)
            GL.glUniform3f(tsh.loc_dome_color, *self.dome_color)
            GL.glUniform1f(tsh.loc_dome_intensity, self.dome_intensity if dome_active else 0.0)
            if tsh.loc_dome_rot_mat != -1:
                GL.glUniformMatrix3fv(tsh.loc_dome_rot_mat, 1, GL.GL_FALSE, self.dome_rotation_mat)
            if tsh.loc_prefilter_max_mip != -1:
                GL.glUniform1f(tsh.loc_prefilter_max_mip, float(dome_bundle.get("prefilter_max_mip", 4.0)) if dome_bundle else 4.0)
            if tsh.loc_sh_coeffs != -1:
                sh_arr = dome_bundle.get("sh_coeffs") if dome_bundle else np.zeros((9, 3), dtype=np.float32)
                GL.glUniform3fv(tsh.loc_sh_coeffs, 9, np.ascontiguousarray(sh_arr, dtype=np.float32))
            if tsh.loc_enable_refraction != -1:
                GL.glUniform1i(tsh.loc_enable_refraction, 1 if use_refract else 0)
            if tsh.loc_has_back_depth != -1:
                GL.glUniform1i(tsh.loc_has_back_depth, 1 if has_back_depth else 0)
            if tsh.loc_refract_max_mip != -1:
                GL.glUniform1f(tsh.loc_refract_max_mip, float(getattr(self, "_hdr_max_mip", 4.0)))
            if tsh.loc_viewport_size != -1:
                GL.glUniform2i(tsh.loc_viewport_size, vp_w, vp_h)
            if tsh.loc_inv_proj != -1:
                GL.glUniformMatrix4fv(tsh.loc_inv_proj, 1, GL.GL_FALSE, inv_proj)
            if tsh.loc_is_ortho != -1:
                GL.glUniform1i(tsh.loc_is_ortho, is_ortho)
            if getattr(tsh, "loc_meters_per_unit", -1) != -1:
                GL.glUniform1f(tsh.loc_meters_per_unit, float(getattr(self, "stage_meters_per_unit", 1.0)))
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, pre_cube)
            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_2D, brdf_lut)
            GL.glActiveTexture(GL.GL_TEXTURE3)
            GL.glBindTexture(GL.GL_TEXTURE_2D, getattr(self, "_scene_refract_tex", 0) if use_refract else 0)
            GL.glActiveTexture(GL.GL_TEXTURE4)
            GL.glBindTexture(GL.GL_TEXTURE_2D, getattr(self, "_refract_backdepth_tex", 0) if has_back_depth else 0)
            GL.glActiveTexture(GL.GL_TEXTURE5)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._hiz_depth_tex if hiz_ok else 0)

            tex_arrays = self._material_ssbo.bucket_tex_arrays
            norm_arrays = getattr(self._material_ssbo, "bucket_norm_arrays", ())
            scalar_arrays = getattr(self._material_ssbo, "bucket_scalar_arrays", ())
            used_cpp_tr = False
            if use_cpp_tr_pref:
                locs_t = (
                    int(tsh.loc_has_tex_array),
                    int(getattr(tsh, "loc_has_norm_array", -1)),
                    int(getattr(tsh, "loc_has_scalar_array", -1)),
                    int(tsh.loc_material_id),
                    int(tsh.loc_use_instancing),
                    int(tsh.loc_model),
                    int(tsh.loc_norm_mat),
                    int(tsh.loc_is_backface),
                    int(getattr(tsh, "loc_batch_extent", -1)),
                )
                dual_tr = (not interactive_nav) and (not is_draft)
                has_inst_tr_fn = hasattr(_NATIVE, "gl_batch_draw_translucent_instanced")

                # Split sorted batches into contiguous painter-ordered (is_instanced, items) spans
                runs: List[Tuple[bool, List[Tuple[Any, int, int, int, int, int, int, int, int, float]]]] = []
                for _, batch, mid, bid in translucent_sorted:
                    gpu_buf = self._ensure_batch_gpu_buffers(batch)
                    if gpu_buf is None:
                        continue
                    vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                    if not vao:
                        continue
                    im = getattr(batch, "instance_matrices", None)
                    is_inst_item = bool(im is not None and len(im) > 0)
                    if is_inst_item and not has_inst_tr_fn:
                        runs = []
                        break
                    tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and self.show_textures) else 0
                    norm_arr_id = int(norm_arrays[bid]) if (bid < len(norm_arrays) and self.show_textures) else 0
                    scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and self.show_textures) else 0
                    is_dbl = 1 if (bool(getattr(batch, "double_sided", False)) or bool(getattr(batch, "thin_walled", False))) else 0
                    thin_flag = 2 if _is_thin_sheet_translucent(batch) else 0
                    flags = is_dbl | thin_flag
                    is_cw = 1 if bool(getattr(batch, "is_cw", False)) else 0
                    b_ext = float(np.max(np.maximum(batch.world_bbox_max - batch.world_bbox_min, 0.05))) * 1.1
                    rec = (batch, vao, int(mid), int(gpu_buf.vertex_count), is_cw, tex_arr_id, norm_arr_id, scalar_arr_id, flags, b_ext)
                    if not runs or runs[-1][0] != is_inst_item:
                        runs.append((is_inst_item, [rec]))
                    else:
                        runs[-1][1].append(rec)

                if runs or not translucent_sorted:
                    all_runs_ok = True
                    GL.glEnable(GL.GL_CULL_FACE)
                    for is_inst_run, items in runs:
                        if not is_inst_run:
                            n_r = len(items)
                            tr_meta = np.empty((n_r, 8), dtype=np.uint32)
                            tr_mats = np.empty((n_r, 26), dtype=np.float32)
                            for ri, (batch, vao, mid, vc, is_cw, tex_arr_id, norm_arr_id, scalar_arr_id, flags, b_ext) in enumerate(items):
                                tr_meta[ri, :] = (vao, mid, vc, is_cw, tex_arr_id, norm_arr_id, scalar_arr_id, flags)
                                m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                                n_f32 = batch._norm_f32 if batch._norm_f32 is not None else (
                                    batch.normal_matrix.ravel() if batch.normal_matrix is not None else compute_normal_matrix(batch.transform_matrix).ravel()
                                )
                                tr_mats[ri, :16] = m_f32
                                tr_mats[ri, 16:25] = n_f32
                                tr_mats[ri, 25] = b_ext
                            ok_tr, _ = _NATIVE.gl_batch_draw_translucent(locs_t, dual_tr, tr_meta, tr_mats)
                            if not ok_tr:
                                all_runs_ok = False
                                break
                        else:
                            n_r = len(items)
                            tr_imeta = np.empty((n_r, 10), dtype=np.uint32)
                            tr_iext = np.empty((n_r,), dtype=np.float32)
                            mats_chunks: List[np.ndarray] = []
                            inst_off = 0
                            for ri, (batch, vao, mid, vc, is_cw, tex_arr_id, norm_arr_id, scalar_arr_id, flags, b_ext) in enumerate(items):
                                arr_m = np.ascontiguousarray(batch.instance_matrices, dtype=np.float32).reshape(-1, 16)
                                cnt_i = int(arr_m.shape[0])
                                tr_imeta[ri, :] = (vao, mid, vc, is_cw, tex_arr_id, norm_arr_id, scalar_arr_id, flags, inst_off, cnt_i)
                                tr_iext[ri] = b_ext
                                mats_chunks.append(arr_m)
                                inst_off += cnt_i
                            if not self._instance_vbo:
                                self._instance_vbo = int(GL.glGenBuffers(1))
                            packed_mats = np.ascontiguousarray(np.concatenate(mats_chunks, axis=0), dtype=np.float32)
                            ok_tr, _ = _NATIVE.gl_batch_draw_translucent_instanced(
                                locs_t, dual_tr, int(self._instance_vbo), tr_imeta, tr_iext, packed_mats
                            )
                            if not ok_tr:
                                all_runs_ok = False
                                break
                    GL.glFrontFace(GL.GL_CCW)
                    GL.glDisable(GL.GL_CULL_FACE)
                    used_cpp_tr = all_runs_ok

            if not used_cpp_tr:
                for idx, batch, mid, bid in translucent_sorted:
                    gpu_buf = self._ensure_batch_gpu_buffers(batch)
                    if gpu_buf is None:
                        continue
                    vao = gpu_buf.vao_flat if is_flat else gpu_buf.vao_smooth
                    if not vao:
                        continue
                    tex_arr_id = int(tex_arrays[bid]) if (bid < len(tex_arrays) and self.show_textures) else 0
                    norm_arr_id = int(norm_arrays[bid]) if (bid < len(norm_arrays) and self.show_textures) else 0
                    scalar_arr_id = int(scalar_arrays[bid]) if (bid < len(scalar_arrays) and self.show_textures) else 0
                    is_dbl = bool(getattr(batch, "double_sided", False)) or bool(getattr(batch, "thin_walled", False))
                    b_ext = float(np.max(np.maximum(batch.world_bbox_max - batch.world_bbox_min, 0.05))) * 1.1
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_arr_id)
                    GL.glUniform1i(tsh.loc_has_tex_array, 1 if tex_arr_id else 0)
                    if getattr(tsh, "loc_has_norm_array", -1) != -1:
                        GL.glActiveTexture(GL.GL_TEXTURE6)
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, norm_arr_id)
                        GL.glUniform1i(tsh.loc_has_norm_array, 1 if norm_arr_id else 0)
                    if getattr(tsh, "loc_has_scalar_array", -1) != -1:
                        GL.glActiveTexture(GL.GL_TEXTURE7)
                        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, scalar_arr_id)
                        GL.glUniform1i(tsh.loc_has_scalar_array, 1 if scalar_arr_id else 0)
                    if getattr(tsh, "loc_batch_extent", -1) != -1:
                        GL.glUniform1f(tsh.loc_batch_extent, b_ext)
                    GL.glUniform1ui(tsh.loc_material_id, int(mid))
                    GL.glBindVertexArray(vao)
                    GL.glEnable(GL.GL_CULL_FACE)
                    GL.glFrontFace(GL.GL_CW if bool(getattr(batch, "is_cw", False)) else GL.GL_CCW)

                    def _emit_tr():
                        if getattr(batch, "instance_matrices", None) is not None and len(batch.instance_matrices) > 0:
                            GL.glUniform1i(tsh.loc_use_instancing, 1)
                            self._bind_instance_vbo(batch.instance_matrices)
                            GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count, len(batch.instance_matrices))
                            self._unbind_instance_attribs()
                        else:
                            GL.glUniform1i(tsh.loc_use_instancing, 0)
                            m_f32 = batch._model_f32 if batch._model_f32 is not None else batch.transform_matrix.astype(np.float32).ravel()
                            n_f32 = batch._norm_f32 if batch._norm_f32 is not None else (
                                batch.normal_matrix.ravel() if batch.normal_matrix is not None else compute_normal_matrix(batch.transform_matrix).ravel()
                            )
                            GL.glUniformMatrix4fv(tsh.loc_model, 1, GL.GL_FALSE, m_f32)
                            GL.glUniformMatrix3fv(tsh.loc_norm_mat, 1, GL.GL_FALSE, n_f32)
                            GL.glDrawArrays(GL.GL_TRIANGLES, 0, gpu_buf.vertex_count)

                    if interactive_nav:
                        if tsh.loc_is_backface != -1:
                            GL.glUniform1i(tsh.loc_is_backface, 0)
                        if is_dbl:
                            GL.glDisable(GL.GL_CULL_FACE)
                        else:
                            GL.glCullFace(GL.GL_BACK)
                        _emit_tr()
                    else:
                        if tsh.loc_is_backface != -1:
                            GL.glUniform1i(tsh.loc_is_backface, 1)
                        GL.glCullFace(GL.GL_FRONT)
                        _emit_tr()
                        if tsh.loc_is_backface != -1:
                            GL.glUniform1i(tsh.loc_is_backface, 0)
                        GL.glCullFace(GL.GL_BACK)
                        _emit_tr()
                    GL.glFrontFace(GL.GL_CCW)
                    GL.glDisable(GL.GL_CULL_FACE)

            GL.glBindVertexArray(0)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
            GL.glUseProgram(0)

        # Snapshot completed HDR frame into _prev_hdr_tex + mipmaps for next frame's SSR/SSGI
        if gl3_ok:
            if interactive_nav or is_draft:
                self._prev_hdr_valid = False
                self._ssgi_hist_valid = False
                self._ssgi_frame_idx = 0
                self._ssr_hist_valid = False
            else:
                self._snapshot_hdr_mipmap(vp_w, vp_h, self._prev_hdr_fbo, self._prev_hdr_tex)
                self._prev_hdr_valid = True
                self._prev_vp_unj = (view_m4 @ proj_unj_m4).astype(np.float32).ravel()

        # 5b. Karis-Tonemapped TAA Resolve on linear HDR before Bloom + OCIO
        hdr_disp_tex = self._tex_hdr_scene
        if (not is_draft) and bool(getattr(self, "enable_aa", True)) and str(getattr(self, "aa_mode", "TAA")) == "TAA":
            hdr_disp_tex = self._run_taa_pass(vp_w, vp_h)
            self._taa_ran_this_frame = True

        # 6. Dual-Kawase Bloom + Exposure + OCIO Display Transform -> target FBO
        disp_target = prev_fbo
        if disp_target == getattr(self, "_msaa_fbo", -1) and getattr(self, "_msaa_fbo", 0) != 0:
            if self._ensure_ldr_overlay_fbo(vp_w, vp_h):
                disp_target = int(self._ldr_overlay_fbo)
        self._run_bloom_and_hdr_display(vp_w, vp_h, disp_target, cm, self.color_mode, hdr_tex=hdr_disp_tex)
        if disp_target != 0 and disp_target == getattr(self, "_ldr_overlay_fbo", 0):
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._gbuf_fbo)
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, disp_target)
            GL.glBlitFramebuffer(0, 0, vp_w, vp_h, 0, 0, vp_w, vp_h, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, disp_target)

        for unit in range(13):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE5)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, 0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, 0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, 0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, 0)

        self._prev_view_unj = view_arr.copy()
        self._prev_proj_unj = proj_arr_unj.copy()
        sync_rev = (
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            len(self.batches),
        )
        if getattr(self, "_prev_model_synced_rev", None) != sync_rev:
            for batch in self.batches:
                if batch._model_f32 is not None:
                    batch._prev_model_f32 = batch._model_f32
            self._prev_model_synced_rev = sync_rev
        if (not interactive_nav) and _high_frame_t0 > 0.0:
            dt_ms = (time.perf_counter() - _high_frame_t0) * 1000.0
            if getattr(self, "_high_perf_warmup", 0) > 0:
                self._high_perf_warmup -= 1
            else:
                prev_ms = float(getattr(self, "_last_full_high_frame_ms", 0.0))
                self._last_full_high_frame_ms = dt_ms if prev_ms <= 0.0 else (0.7 * prev_ms + 0.3 * dt_ms)
        return True

    def render(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        eye_pos: Gf.Vec3d,
        draw_mode: str = "Smooth Shaded",
        selected_prim_path: Optional[str] = None,
        viewport_width: int = 800,
        viewport_height: int = 600,
        default_fbo: int = 0,
        render_overlays_now: bool = True,
        proj_mat_unjittered: Optional[Gf.Matrix4d] = None,
    ):
        self._last_draw_mode = draw_mode
        self._taa_ran_this_frame = False
        self._flush_pending_gpu_deletes()
        if not self.batches and not self.light_batches and not self.draw_mode_wire_batches and not (self.has_dome_light and self.show_dome_background):
            return

        self.pbr_shader.init_gl()
        self.wire_shader.init_gl()
        self.thick_line_shader.init_gl()
        if self.enable_shadows:
            self.shadow_shader.init_gl()
        if self.enable_ao:
            self.ssao_shader.init_gl()
            self.ssao_blur_shader.init_gl()
        if isinstance(selected_prim_path, (set, list, tuple)):
            selected_set = {p for p in selected_prim_path if p}
            selected_prefixes = [p.rstrip("/") + "/" for p in selected_set if p]
        elif selected_prim_path:
            selected_set = {selected_prim_path}
            selected_prefixes = [selected_prim_path.rstrip("/") + "/"]
        else:
            selected_set = set()
            selected_prefixes = []

        def is_prim_selected(path: str) -> bool:
            if not selected_set:
                return False
            if path in selected_set:
                return True
            return any(path.startswith(prefix) for prefix in selected_prefixes)

        view_arr = np.array(view_mat, dtype=np.float32).flatten()
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()
        eye_arr = np.array([float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2])], dtype=np.float32)

        is_shaded = draw_mode in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface")
        use_pbr = is_shaded and self.pbr_shader.is_valid

        if not is_shaded and not render_overlays_now:
            return

        # View Frustum + Projected Screen-Size Culling (vectorized NumPy batch cull; never screen-size culls selected prims)
        frustum_planes = extract_frustum_planes(view_mat, proj_mat)
        cull_enabled = bool(getattr(self, "enable_screen_size_culling", True))
        eff_screen_px = float(getattr(self, "screen_size_cull_px", 2.5)) if cull_enabled else 0.0
        if cull_enabled and self._resolve_effective_interactive_nav(self.batches):
            eff_screen_px = max(eff_screen_px, 6.0)
        visible_batches: List[Tuple[RenderPrimBatch, bool]] = []
        visible_indices_list: List[int] = []
        visible_mask = np.zeros((len(self.batches),), dtype=bool)
        if self.show_meshes and self.batches:
            act_mask = self._get_active_unmuted_mask()
            if self._bbox_mins is not None and len(self._bbox_mins) == len(self.batches):
                cull_mask = batch_frustum_cull(frustum_planes, self._bbox_mins, self._bbox_maxs)
                cull_mask &= act_mask
                if eff_screen_px > 0.0:
                    px_mask = batch_screen_size_cull(
                        self._bbox_mins, self._bbox_maxs, view_mat, proj_mat, viewport_height, eff_screen_px
                    )
                else:
                    px_mask = None
            else:
                cull_mask = np.array(
                    [is_aabb_in_frustum(frustum_planes, b.world_bbox_min, b.world_bbox_max) for b in self.batches],
                    dtype=bool,
                )
                cull_mask &= act_mask
                px_mask = None

            batches = self.batches
            has_sel = bool(self.show_selection_highlight and selected_set)
            if not selected_set:
                if px_mask is not None:
                    cull_mask &= px_mask
                visible_mask = cull_mask
                vis_idx = np.flatnonzero(visible_mask)
                visible_indices_list = vis_idx.tolist()
                visible_batches = [(batches[i], False) for i in visible_indices_list]
            else:
                for idx in np.flatnonzero(cull_mask):
                    batch = batches[idx]
                    is_sel = is_prim_selected(batch.prim_path)
                    if px_mask is not None and (not px_mask[idx]) and (not is_sel):
                        continue
                    visible_mask[idx] = True
                    visible_indices_list.append(int(idx))
                    visible_batches.append((batch, bool(has_sel and is_sel)))

        proj_unj_arr = (
            np.array(proj_mat_unjittered, dtype=np.float32).flatten()
            if proj_mat_unjittered is not None
            else proj_arr
        )
        self._last_visible_cache = {
            "scene_rev": int(getattr(self, "_scene_revision", 0)),
            "xform_rev": int(getattr(self, "_xform_revision", 0)),
            "purposes": frozenset(self.active_purposes),
            "muted": frozenset(self.locally_muted_prims),
            "show_meshes": bool(self.show_meshes),
            "view_bytes": view_arr.tobytes(),
            "proj_bytes": proj_arr.tobytes(),
            "proj_unj_bytes": proj_unj_arr.tobytes(),
            "vp_h": int(viewport_height),
            "sel": frozenset(selected_set),
            "show_sel": bool(self.show_selection_highlight),
            "screen_cull_px": eff_screen_px,
            "frustum_planes": frustum_planes,
            "visible_batches": visible_batches,
            "visible_indices_list": visible_indices_list,
        }

        # Lookdev Deferred + Clustered Compute + Bloom + OCIO pipeline (also powers fast MDI Draft)
        used_deferred = False
        if is_shaded:
            self._deferred_shaders_init()
            if (
                self.gbuf_opaque_shader.is_valid
                and self.gbuf_cutout_shader.is_valid
                and self.cluster_build_cs.is_valid
                and self.clustered_lighting_cs.is_valid
                and self.gl_display_shader.is_valid
            ):
                used_deferred = self._render_deferred_lookdev(
                    view_mat=view_mat,
                    proj_mat=proj_mat,
                    view_arr=view_arr,
                    proj_arr=proj_arr,
                    eye_pos=eye_pos,
                    eye_arr=eye_arr,
                    frustum_planes=frustum_planes,
                    visible_mask=visible_mask,
                    visible_indices_list=visible_indices_list,
                    visible_batches=visible_batches,
                    draw_mode=draw_mode,
                    viewport_width=viewport_width,
                    viewport_height=viewport_height,
                    default_fbo=default_fbo,
                    proj_mat_unjittered=proj_mat_unjittered,
                )

        if used_deferred:
            pass
        # 1. Bounding Box Mode (Pure world-space AABB, batched VBO)
        elif draw_mode == "Bounding Box":
            GL.glEnable(GL.GL_DEPTH_TEST)
            norm_boxes = [(b.world_bbox_min, b.world_bbox_max) for b, is_sel in visible_batches if not is_sel]
            sel_boxes = [(b.world_bbox_min, b.world_bbox_max) for b, is_sel in visible_batches if is_sel]
            if norm_boxes:
                self._draw_bboxes_batched(norm_boxes, proj_arr, view_arr, (0.65, 0.68, 0.72), 1.2)
            if sel_boxes:
                self._draw_bboxes_batched(sel_boxes, proj_arr, view_arr, (1.0, 0.65, 0.1), 1.6)
        elif draw_mode == "Points":
            # 1b. Points Mode (Mega-Points-VBO glMultiDrawArrays GL_POINTS + selected/excluded fallback)
            if visible_batches and self.wire_shader.is_valid:
                GL.glEnable(GL.GL_DEPTH_TEST)
                self._ensure_mega_points_vbo()
                GL.glUseProgram(self.wire_shader.program)
                GL.glUniformMatrix4fv(self.wire_shader.loc_view, 1, GL.GL_FALSE, view_arr)
                GL.glUniformMatrix4fv(self.wire_shader.loc_proj, 1, GL.GL_FALSE, proj_arr)

                mega_firsts = []
                mega_counts = []
                fallback_pts = []
                for idx, (batch, is_sel) in zip(visible_indices_list, visible_batches):
                    if not is_sel and idx in self._mega_points_batch_set and idx not in self._mega_excluded:
                        f, c = self._mega_points_ranges[idx]
                        mega_firsts.append(f)
                        mega_counts.append(c)
                    else:
                        fallback_pts.append((batch, is_sel))

                if mega_firsts and self._mega_points_vao:
                    ident = np.eye(4, dtype=np.float32).ravel()
                    GL.glUniform1i(self.wire_shader.loc_use_instancing, 0)
                    GL.glUniformMatrix4fv(self.wire_shader.loc_model, 1, GL.GL_FALSE, ident)
                    GL.glUniform3f(self.wire_shader.loc_color, 0.78, 0.82, 0.88)
                    GL.glPointSize(2.5)
                    GL.glBindVertexArray(self._mega_points_vao)
                    f_arr = np.asarray(mega_firsts, dtype=np.int32)
                    c_arr = np.asarray(mega_counts, dtype=np.int32)
                    GL.glMultiDrawArrays(GL.GL_POINTS, f_arr, c_arr, len(f_arr))

                for batch, is_sel in fallback_pts:
                    gpu_buf = self._ensure_batch_gpu_buffers(batch)
                    if gpu_buf is None or not gpu_buf.vao_smooth or gpu_buf.vertex_count == 0:
                        continue
                    GL.glUniform1i(self.wire_shader.loc_use_instancing, 0)
                    GL.glUniformMatrix4fv(self.wire_shader.loc_model, 1, GL.GL_FALSE, batch.transform_matrix.astype(np.float32).flatten())
                    if is_sel:
                        GL.glUniform3f(self.wire_shader.loc_color, 1.0, 0.62, 0.12)
                        GL.glPointSize(4.0)
                    else:
                        GL.glUniform3f(self.wire_shader.loc_color, 0.78, 0.82, 0.88)
                        GL.glPointSize(2.5)
                    GL.glBindVertexArray(gpu_buf.vao_smooth)
                    GL.glDrawArrays(GL.GL_POINTS, 0, gpu_buf.vertex_count)

                GL.glPointSize(1.0)
                GL.glBindVertexArray(0)
                GL.glUseProgram(0)
        else:
            # 2. Shaded PBR Pass (GPU VAO/VBO + Instancing + Per-frame Uniform Batching)
            if is_shaded and visible_batches:
                prev_fbo = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
                if int(viewport_width) > 0 and int(viewport_height) > 0:
                    vp_rect = (0, 0, int(viewport_width), int(viewport_height))
                else:
                    vp_rect = GL.glGetIntegerv(GL.GL_VIEWPORT)
                shadow_has, shadow_vps, shadow_texels, shadow_pcss_params = self._render_shadow_pass(eye_pos, prev_fbo, vp_rect)

                ao_active = False
                ao_via_msaa = False
                if self.enable_ao and self.ssao_shader.is_valid and int(vp_rect[2]) > 0 and int(vp_rect[3]) > 0:
                    if self._ensure_ao_fbo(int(vp_rect[2]), int(vp_rect[3])):
                        ao_active = True
                        if prev_fbo == self._msaa_fbo and self._msaa_fbo != 0:
                            # Keep rendering PBR into the 4x MSAA FBO so polygon edges stay antialiased!
                            ao_via_msaa = True
                            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
                        else:
                            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_fbo)
                            GL.glClearColor(0.0, 0.0, 0.0, 0.0)
                            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
                            try:
                                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, prev_fbo)
                                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self._ao_fbo)
                                GL.glBlitFramebuffer(0, 0, int(vp_rect[2]), int(vp_rect[3]), 0, 0, int(vp_rect[2]), int(vp_rect[3]), GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
                                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._ao_fbo)
                            except Exception as _exc:
                                _LOGGER.debug("Legacy MSAA->AO framebuffer blit skipped: %s", _exc)

                if use_pbr:
                    GL.glUseProgram(self.pbr_shader.program)
                    GL.glUniformMatrix4fv(self.pbr_shader.loc_view, 1, GL.GL_FALSE, view_arr)
                    GL.glUniformMatrix4fv(self.pbr_shader.loc_proj, 1, GL.GL_FALSE, proj_arr)
                    GL.glUniform3fv(self.pbr_shader.loc_eye_pos, 1, eye_arr)

                    l_mode_int = 1 if self.lighting_mode == "Headlight" else (2 if self.lighting_mode == "Unlit" else 0)
                    c_mode_int = 1 if self.color_mode == "sRGB" else (2 if self.color_mode == "Raw" else 0)
                    GL.glUniform1i(self.pbr_shader.loc_lighting_mode, l_mode_int)
                    GL.glUniform1i(self.pbr_shader.loc_color_mode, c_mode_int)
                    GL.glUniform1i(self.pbr_shader.loc_enable_diffuse, 1 if self.enable_diffuse else 0)
                    GL.glUniform1i(self.pbr_shader.loc_enable_specular, 1 if self.enable_specular else 0)
                    GL.glUniform1i(self.pbr_shader.loc_enable_shadows, 1 if self.enable_shadows else 0)
                    eff_lights, eff_authored, dome_active, dome_ibl_scale = self._get_effective_lights()
                    shadow_slots = getattr(self, "_shadow_slot_light_indices", [-1, -1, -1, -1])
                    shadow_slot_by_orig = {
                        int(orig_i): si for si, orig_i in enumerate(shadow_slots) if orig_i is not None and int(orig_i) >= 0
                    }
                    tile_offsets = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
                    for si in range(4):
                        GL.glUniform1i(self.pbr_shader.loc_light_has_shadow[si], shadow_has[si])
                        src_li = shadow_slots[si] if si < len(shadow_slots) else -1
                        is_virt = 1 if (self.lighting_mode == "Scene Lights" and 0 <= src_li < len(eff_lights) and eff_lights[src_li].is_dome_virtual) else 0
                        if self.pbr_shader.loc_light_is_dome_virtual and self.pbr_shader.loc_light_is_dome_virtual[si] != -1:
                            GL.glUniform1i(self.pbr_shader.loc_light_is_dome_virtual[si], is_virt)
                        if self.pbr_shader.loc_shadow_world_texel and self.pbr_shader.loc_shadow_world_texel[si] != -1:
                            GL.glUniform1f(self.pbr_shader.loc_shadow_world_texel[si], float(shadow_texels[si]))
                        GL.glUniformMatrix4fv(self.pbr_shader.loc_light_vp[si], 1, GL.GL_FALSE, shadow_vps[si].ravel())
                        GL.glUniform2f(self.pbr_shader.loc_shadow_tile_offsets[si], *tile_offsets[si])
                    if self.pbr_shader.loc_shadow_pcf_radius != -1:
                        GL.glUniform1f(self.pbr_shader.loc_shadow_pcf_radius, float(self.shadow_pcf_radius))
                    if self.pbr_shader.loc_shadow_normal_bias != -1:
                        GL.glUniform1f(self.pbr_shader.loc_shadow_normal_bias, float(self.shadow_normal_bias))
                    if self.pbr_shader.loc_shadow_atlas_size != -1:
                        GL.glUniform1f(self.pbr_shader.loc_shadow_atlas_size, float(self.shadow_map_size))
                    sh_mode_str = str(getattr(self, "shadow_mode", "PCSS"))
                    sh_mode_int = (2 if sh_mode_str == "PCSS" else (1 if sh_mode_str == "PCF" else 0)) if self.enable_shadows else 0
                    if getattr(self.pbr_shader, "loc_shadow_mode", -1) != -1:
                        GL.glUniform1i(self.pbr_shader.loc_shadow_mode, sh_mode_int)
                    if getattr(self.pbr_shader, "loc_shadow_pcss_params", None):
                        for si in range(4):
                            if self.pbr_shader.loc_shadow_pcss_params[si] != -1:
                                GL.glUniform4f(self.pbr_shader.loc_shadow_pcss_params[si], *shadow_pcss_params[si])
                    if self.enable_shadows and self._shadow_tex:
                        GL.glActiveTexture(GL.GL_TEXTURE5)
                        GL.glBindTexture(GL.GL_TEXTURE_2D, self._shadow_tex)

                    cm = ColorManager.get_instance()
                    d_name = cm.active_display.lower()
                    if "p3" in d_name:
                        disp_mode_idx = 1
                    elif "1886" in d_name:
                        disp_mode_idx = 2
                    elif "raw" in d_name:
                        disp_mode_idx = 3
                    else:
                        disp_mode_idx = 0

                    v_name = cm.active_view.lower()
                    if not cm.ocio_enabled or "raw" in v_name:
                        view_mode_idx = 2
                    elif "un-tone" in v_name or "untone" in v_name:
                        view_mode_idx = 1
                    else:
                        view_mode_idx = 0

                    GL.glUniform1i(self.pbr_shader.loc_display_mode, disp_mode_idx)
                    GL.glUniform1i(self.pbr_shader.loc_view_mode, view_mode_idx)
                    GL.glUniform1i(self.pbr_shader.loc_ocio_enabled, 1 if cm.ocio_enabled else 0)
                    if getattr(self.pbr_shader, "loc_exposure", -1) != -1:
                        GL.glUniform1f(self.pbr_shader.loc_exposure, float(getattr(self, "exposure", 0.0)))
                    ocio_lut_tid = TextureManager.get_ocio_lut_texture(cm) if (cm.ocio_enabled and view_mode_idx != 2 and self.color_mode != "Raw") else None
                    if ocio_lut_tid and getattr(self.pbr_shader, "loc_ocio_lut3d", -1) != -1:
                        GL.glActiveTexture(GL.GL_TEXTURE6)
                        GL.glBindTexture(GL.GL_TEXTURE_3D, ocio_lut_tid)
                        GL.glUniform1i(self.pbr_shader.loc_ocio_lut3d, 6)
                        GL.glUniform1i(self.pbr_shader.loc_has_ocio_lut, 1)
                    elif getattr(self.pbr_shader, "loc_has_ocio_lut", -1) != -1:
                        GL.glUniform1i(self.pbr_shader.loc_has_ocio_lut, 0)
                    GL.glUniform1i(self.pbr_shader.loc_has_authored_lights, 1 if eff_authored else 0)
                    GL.glUniform1i(self.pbr_shader.loc_has_dome_light, 1 if dome_active else 0)
                    GL.glUniform3f(self.pbr_shader.loc_dome_color, *self.dome_color)
                    GL.glUniform1f(self.pbr_shader.loc_dome_intensity, self.dome_intensity if dome_active else 0.0)
                    if self.pbr_shader.loc_dome_ibl_scale != -1:
                        GL.glUniform1f(self.pbr_shader.loc_dome_ibl_scale, dome_ibl_scale)

                    if len(eff_lights) > 16:
                        ex_d, ey_d, ez_d = float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2])
                        ranked = []
                        for orig_i, sl in enumerate(eff_lights):
                            col3 = getattr(sl, "color", (1.0, 1.0, 1.0))
                            eff_int = max(float(col3[0]), float(col3[1]), float(col3[2]), 0.0) * max(float(getattr(sl, "intensity", 0.0)), 0.0)
                            is_dv = bool(getattr(sl, "is_dome_virtual", False))
                            if int(getattr(sl, "light_type", 0)) == 0:
                                sc = (1e9 if not is_dv else 5e8) * max(eff_int, 1e-3)
                            else:
                                lp = sl.position
                                dx = float(lp[0]) - ex_d
                                dy = float(lp[1]) - ey_d
                                dz = float(lp[2]) - ez_d
                                sc = eff_int / max(dx * dx + dy * dy + dz * dz, 1.0)
                            ranked.append((sc, -orig_i, orig_i, sl))
                        ranked.sort(reverse=True)
                        top_lights = [(orig_i, sl) for _, _, orig_i, sl in ranked[:16]]
                    else:
                        top_lights = list(enumerate(eff_lights))

                    num_l = len(top_lights)
                    GL.glUniform1i(self.pbr_shader.loc_num_lights, num_l)
                    for li, (orig_i, sl) in enumerate(top_lights):
                        GL.glUniform1i(self.pbr_shader.loc_light_types[li], sl.light_type)
                        GL.glUniform3f(self.pbr_shader.loc_light_pos[li], *sl.position)
                        GL.glUniform3f(self.pbr_shader.loc_light_dir[li], *sl.direction)
                        GL.glUniform3f(self.pbr_shader.loc_light_right[li], *sl.right)
                        GL.glUniform3f(self.pbr_shader.loc_light_up[li], *sl.up)
                        GL.glUniform2f(self.pbr_shader.loc_light_size[li], *sl.size)
                        GL.glUniform3f(self.pbr_shader.loc_light_color[li], *sl.color)
                        GL.glUniform1f(self.pbr_shader.loc_light_intensity[li], sl.intensity)
                        if getattr(self.pbr_shader, "loc_light_shadow_slot", None) and self.pbr_shader.loc_light_shadow_slot[li] != -1:
                            sh_s = shadow_slot_by_orig.get(orig_i, -1)
                            GL.glUniform1i(self.pbr_shader.loc_light_shadow_slot[li], sh_s if (0 <= sh_s < 4 and shadow_has[sh_s] == 1) else -1)
                        if self.pbr_shader.loc_light_cone_angle and self.pbr_shader.loc_light_cone_angle[li] != -1:
                            GL.glUniform1f(self.pbr_shader.loc_light_cone_angle[li], float(getattr(sl, "cone_angle", 180.0)))
                        if self.pbr_shader.loc_light_cone_softness and self.pbr_shader.loc_light_cone_softness[li] != -1:
                            GL.glUniform1f(self.pbr_shader.loc_light_cone_softness[li], float(getattr(sl, "cone_softness", 0.0)))
                        if self.pbr_shader.loc_light_diffuse and self.pbr_shader.loc_light_diffuse[li] != -1:
                            GL.glUniform1f(self.pbr_shader.loc_light_diffuse[li], float(getattr(sl, "diffuse", 1.0)))
                        if self.pbr_shader.loc_light_specular and self.pbr_shader.loc_light_specular[li] != -1:
                            GL.glUniform1f(self.pbr_shader.loc_light_specular[li], float(getattr(sl, "specular", 1.0)))
                        if self.pbr_shader.loc_light_shadow_color and self.pbr_shader.loc_light_shadow_color[li] != -1:
                            sc3 = getattr(sl, "shadow_color", (0.0, 0.0, 0.0))
                            GL.glUniform3f(self.pbr_shader.loc_light_shadow_color[li], float(sc3[0]), float(sc3[1]), float(sc3[2]))
                        if self.pbr_shader.loc_light_focus and self.pbr_shader.loc_light_focus[li] != -1:
                            GL.glUniform1f(self.pbr_shader.loc_light_focus[li], float(getattr(sl, "cone_focus", 0.0)))
                        if self.pbr_shader.loc_light_focus_tint and self.pbr_shader.loc_light_focus_tint[li] != -1:
                            ft3 = getattr(sl, "cone_focus_tint", (0.0, 0.0, 0.0))
                            GL.glUniform3f(self.pbr_shader.loc_light_focus_tint[li], float(ft3[0]), float(ft3[1]), float(ft3[2]))

                    dome_id = TextureManager.get_texture(self.dome_texture_path) if self.dome_texture_path else None
                    if dome_id and self.dome_intensity > 1e-6:
                        GL.glActiveTexture(GL.GL_TEXTURE4)
                        GL.glBindTexture(GL.GL_TEXTURE_2D, dome_id)
                        GL.glUniform1i(self.pbr_shader.loc_has_dome_map, 1)
                    else:
                        GL.glUniform1i(self.pbr_shader.loc_has_dome_map, 0)
                    if self.pbr_shader.loc_dome_rot_mat != -1:
                        GL.glUniformMatrix3fv(self.pbr_shader.loc_dome_rot_mat, 1, GL.GL_FALSE, self.dome_rotation_mat)
                    if getattr(self.pbr_shader, "loc_dome_format", -1) != -1:
                        GL.glUniform1i(self.pbr_shader.loc_dome_format, int(getattr(self, "dome_texture_format", 0) or 0))

                    dome_cs_idx = 1
                    if self.dome_texture_path:
                        dcs = cm.resolve_file_colorspace(self.dome_texture_path).lower()
                        if "srgb encoded" in dcs:
                            dome_cs_idx = 0
                        elif "acescg" in dcs:
                            dome_cs_idx = 2
                        elif "aces2065" in dcs:
                            dome_cs_idx = 3
                    GL.glUniform1i(self.pbr_shader.loc_dome_colorspace, dome_cs_idx)

                    self._ensure_mega_vbo()
                    mega_active = bool(self._mega_groups and (self._mega_vao_smooth or self._mega_vao_flat))
                    mega_set = self._mega_batch_set
                    mega_excl = self._mega_excluded

                    # Split visible batches: opaque vs alpha-blended translucent (back-to-front sorted after AO)
                    shaded_groups: Dict[tuple, List[RenderPrimBatch]] = {}
                    translucent_batches: List[RenderPrimBatch] = []
                    for idx, (batch, _) in zip(visible_indices_list, visible_batches):
                        if mega_active and idx in mega_set and idx not in mega_excl:
                            continue
                        gpu_buf = self._ensure_batch_gpu_buffers(batch)
                        if gpu_buf is None:
                            continue
                        if self._is_batch_translucent(batch):
                            translucent_batches.append(batch)
                            continue
                        gkey = (
                            id(gpu_buf),
                            batch.base_color,
                            batch.roughness,
                            batch.metallic,
                            batch.diffuse_tex_path,
                            batch.normal_tex_path,
                            batch.roughness_tex_path,
                            batch.metallic_tex_path,
                            getattr(batch, "opacity_tex_path", None),
                            batch.diffuse_is_srgb,
                            batch.diffuse_colorspace,
                            batch.alpha_cutout,
                            getattr(batch, "normal_scale", 1.0),
                            getattr(batch, "base_remap", (0.0, 1.0, 0.0, 1.0)),
                            getattr(batch, "base_gamma", 1.0),
                            getattr(batch, "rough_remap", (0.0, 1.0, 0.0, 1.0)),
                            getattr(batch, "rough_gamma", 1.0),
                            getattr(batch, "rough_gamma_encode", False),
                            getattr(batch, "rough_is_srgb", False),
                            getattr(batch, "ior", 1.5),
                            getattr(batch, "subsurface", 0.0),
                            getattr(batch, "subsurface_color", batch.base_color),
                        )
                        shaded_groups.setdefault(gkey, []).append(batch)

                    is_flat = (draw_mode == "Flat Shaded")

                    # Per-pass GL state tracking to eliminate redundant PyOpenGL uniform/texture calls
                    gl_state = {
                        "vao": -1,
                        "base_color": None,
                        "roughness": None,
                        "metallic": None,
                        "opacity": 1.0,
                        "transmission": 0.0,
                        "trans_color": (1.0, 1.0, 1.0),
                        "ior": 1.5,
                        "subsurface": 0.0,
                        "sss_color": None,
                        "diff_id": -1,
                        "norm_id": -1,
                        "rough_id": -1,
                        "metal_id": -1,
                        "opacity_id": -1,
                        "srgb": -1,
                        "cs": -1,
                        "alpha_cutout": -1,
                    }
                    if self.pbr_shader.loc_opacity != -1:
                        GL.glUniform1f(self.pbr_shader.loc_opacity, 1.0)
                    if self.pbr_shader.loc_transmission != -1:
                        GL.glUniform1f(self.pbr_shader.loc_transmission, 0.0)
                    if self.pbr_shader.loc_transmission_color != -1:
                        GL.glUniform3f(self.pbr_shader.loc_transmission_color, 1.0, 1.0, 1.0)
                    if self.pbr_shader.loc_ior != -1:
                        GL.glUniform1f(self.pbr_shader.loc_ior, 1.5)
                    if self.pbr_shader.loc_subsurface != -1:
                        GL.glUniform1f(self.pbr_shader.loc_subsurface, 0.0)

                    # 2a. Static Mega-VBO MultiDraw pass (1 glMultiDrawArrays per roughness/metallic pair)
                    if mega_active:
                        mega_vao = self._mega_vao_flat if is_flat else self._mega_vao_smooth
                        if mega_vao:
                            GL.glBindVertexArray(mega_vao)
                            gl_state["vao"] = mega_vao
                            GL.glUniform1i(self.pbr_shader.loc_use_instancing, 0)
                            GL.glUniformMatrix4fv(self.pbr_shader.loc_model, 1, GL.GL_FALSE, self._IDENTITY_4X4_F32)
                            GL.glUniformMatrix3fv(self.pbr_shader.loc_norm_mat, 1, GL.GL_FALSE, self._IDENTITY_3X3_F32)
                            GL.glUniform1i(self.pbr_shader.loc_has_diffuse, 0)
                            GL.glUniform1i(self.pbr_shader.loc_has_normal, 0)
                            GL.glUniform1i(self.pbr_shader.loc_has_roughness, 0)
                            GL.glUniform1i(self.pbr_shader.loc_has_metallic, 0)
                            gl_state["diff_id"] = gl_state["norm_id"] = gl_state["rough_id"] = gl_state["metal_id"] = 0
                            if self.pbr_shader.loc_has_opacity != -1:
                                GL.glUniform1i(self.pbr_shader.loc_has_opacity, 0)
                            gl_state["opacity_id"] = 0
                            if self.pbr_shader.loc_alpha_cutout != -1:
                                GL.glUniform1i(self.pbr_shader.loc_alpha_cutout, 0)
                            gl_state["alpha_cutout"] = 0
                            if self.pbr_shader.loc_rough_gamma != -1:
                                GL.glUniform1f(self.pbr_shader.loc_rough_gamma, 1.0)
                            GL.glUniform3f(self.pbr_shader.loc_base_color, 1.0, 1.0, 1.0)
                            gl_state["base_color"] = (1.0, 1.0, 1.0)

                            for (r_val, m_val), (b_indices, firsts, counts) in self._mega_groups.items():
                                grp_mask = visible_mask[b_indices]
                                if mega_excl:
                                    for pos_i, bi in enumerate(b_indices):
                                        if int(bi) in mega_excl:
                                            grp_mask[pos_i] = False
                                if not np.any(grp_mask):
                                    continue
                                if r_val != gl_state["roughness"]:
                                    GL.glUniform1f(self.pbr_shader.loc_roughness, r_val)
                                    gl_state["roughness"] = r_val
                                if m_val != gl_state["metallic"]:
                                    GL.glUniform1f(self.pbr_shader.loc_metallic, m_val)
                                    gl_state["metallic"] = m_val
                                f_arr = np.ascontiguousarray(firsts[grp_mask], dtype=np.int32)
                                c_arr = np.ascontiguousarray(counts[grp_mask], dtype=np.int32)
                                GL.glMultiDrawArrays(GL.GL_TRIANGLES, f_arr, c_arr, int(len(f_arr)))

                    self._draw_pbr_batch_groups(
                        shaded_groups.values(),
                        is_flat,
                        gl_state,
                        frustum_planes=frustum_planes,
                    )

                    GL.glBindVertexArray(0)
                    for tex_unit in (GL.GL_TEXTURE0, GL.GL_TEXTURE1, GL.GL_TEXTURE2, GL.GL_TEXTURE3, GL.GL_TEXTURE4, GL.GL_TEXTURE5, GL.GL_TEXTURE6, GL.GL_TEXTURE7):
                        GL.glActiveTexture(tex_unit)
                        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glUseProgram(0)

                    if ao_active:
                        if ao_via_msaa:
                            self.resolve_msaa_to_fbo(prev_fbo, self._ao_fbo, int(vp_rect[2]), int(vp_rect[3]), copy_depth=True)
                        self._composite_ao(prev_fbo, int(vp_rect[2]), int(vp_rect[3]), proj_arr)

                    # 2b. Sorted Translucent Preview Pass (after opaque + AO, two-pass backface-then-frontface per mesh)
                    if translucent_batches:
                        ex, ey, ez = float(eye_pos[0]), float(eye_pos[1]), float(eye_pos[2])

                        def _dist2(b: RenderPrimBatch) -> float:
                            c = (b.world_bbox_min + b.world_bbox_max) * 0.5
                            dx = float(c[0]) - ex
                            dy = float(c[1]) - ey
                            dz = float(c[2]) - ez
                            return dx * dx + dy * dy + dz * dz

                        translucent_sorted = sorted(translucent_batches, key=_dist2, reverse=True)
                        GL.glUseProgram(self.pbr_shader.program)
                        if dome_id and self.dome_intensity > 1e-6:
                            GL.glActiveTexture(GL.GL_TEXTURE4)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, dome_id)
                        if self.enable_shadows and self._shadow_tex:
                            GL.glActiveTexture(GL.GL_TEXTURE5)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, self._shadow_tex)
                        if ocio_lut_tid and getattr(self.pbr_shader, "loc_ocio_lut3d", -1) != -1:
                            GL.glActiveTexture(GL.GL_TEXTURE6)
                            GL.glBindTexture(GL.GL_TEXTURE_3D, ocio_lut_tid)
                        for k in ("vao", "diff_id", "norm_id", "rough_id", "metal_id", "opacity_id", "srgb", "cs", "alpha_cutout"):
                            gl_state[k] = -1
                        gl_state["base_color"] = gl_state["roughness"] = gl_state["metallic"] = None
                        gl_state["opacity"] = gl_state["transmission"] = gl_state["ior"] = gl_state["subsurface"] = None
                        gl_state["trans_color"] = gl_state["sss_color"] = None

                        GL.glEnable(GL.GL_BLEND)
                        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                        GL.glDepthMask(GL.GL_FALSE)
                        self._draw_pbr_batch_groups(
                            [[b] for b in translucent_sorted],
                            is_flat,
                            gl_state,
                            two_pass_cull=True,
                            frustum_planes=frustum_planes,
                        )
                        GL.glDepthMask(GL.GL_TRUE)
                        GL.glDisable(GL.GL_BLEND)

                        GL.glBindVertexArray(0)
                        for tex_unit in (GL.GL_TEXTURE0, GL.GL_TEXTURE1, GL.GL_TEXTURE2, GL.GL_TEXTURE3, GL.GL_TEXTURE4, GL.GL_TEXTURE5, GL.GL_TEXTURE6, GL.GL_TEXTURE7):
                            GL.glActiveTexture(tex_unit)
                            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                        GL.glActiveTexture(GL.GL_TEXTURE0)
                        GL.glUseProgram(0)
                else:
                    pass

            if render_overlays_now:
                self._render_overlays_internal(
                    view_mat=view_mat,
                    proj_mat=proj_mat,
                    view_arr=view_arr,
                    proj_arr=proj_arr,
                    frustum_planes=frustum_planes,
                    draw_mode=draw_mode,
                    selected_prim_path=selected_prim_path,
                    selected_set=selected_set,
                    is_prim_selected=is_prim_selected,
                    visible_batches=visible_batches,
                    visible_indices_list=visible_indices_list,
                    is_shaded=is_shaded,
                    viewport_width=viewport_width,
                    viewport_height=viewport_height,
                    target_fbo=None,
                )

    def render_overlays(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        eye_pos: Gf.Vec3d,
        draw_mode: str = "Smooth Shaded",
        selected_prim_path: Optional[str] = None,
        viewport_width: int = 800,
        viewport_height: int = 600,
        target_fbo: Optional[int] = None,
        wire_proj_mat: Optional[Gf.Matrix4d] = None,
    ):
        """Renders crisp post-AA/post-OCIO overlays (Wireframe, Points, BBox, Lights, GeomModelAPI, Selection Outline)."""
        if isinstance(selected_prim_path, (set, list, tuple)):
            selected_set = {p for p in selected_prim_path if p}
            selected_prefixes = [p.rstrip("/") + "/" for p in selected_set if p]
        elif selected_prim_path:
            selected_set = {selected_prim_path}
            selected_prefixes = [selected_prim_path.rstrip("/") + "/"]
        else:
            selected_set = set()
            selected_prefixes = []

        is_shaded = draw_mode in ("Smooth Shaded", "Flat Shaded", "Wireframe On Surface")
        no_mesh_overlay = (
            draw_mode in ("Smooth Shaded", "Flat Shaded")
            and not selected_set
            and not self.show_bboxes
            and not (self.show_meshes and self.draw_mode_wire_batches)
        )
        has_icon_overlay = bool(self.light_batches and (self.show_lights or self.show_skeletons))
        if no_mesh_overlay and not has_icon_overlay:
            return

        self.wire_shader.init_gl()
        self.thick_line_shader.init_gl()
        if target_fbo is not None:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
            GL.glViewport(0, 0, max(1, int(viewport_width)), max(1, int(viewport_height)))

        def is_prim_selected(path: str) -> bool:
            if not selected_set:
                return False
            if path in selected_set:
                return True
            return any(path.startswith(prefix) for prefix in selected_prefixes)

        view_arr = np.array(view_mat, dtype=np.float32).flatten()
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()

        if no_mesh_overlay and has_icon_overlay:
            self._draw_light_batches_wireframe(
                proj_arr=proj_arr,
                view_arr=view_arr,
                is_prim_selected=is_prim_selected,
            )
            return

        cache = getattr(self, "_last_visible_cache", None)
        if (
            cache is not None
            and cache["scene_rev"] == int(getattr(self, "_scene_revision", 0))
            and cache["xform_rev"] == int(getattr(self, "_xform_revision", 0))
            and cache["purposes"] == self.active_purposes
            and cache["muted"] == self.locally_muted_prims
            and cache["show_meshes"] == bool(self.show_meshes)
            and cache["vp_h"] == int(viewport_height)
            and cache.get("screen_cull_px", 0.0) == 0.0
            and cache["sel"] == selected_set
            and cache["show_sel"] == bool(self.show_selection_highlight)
            and cache["view_bytes"] == view_arr.tobytes()
            and proj_arr.tobytes() in (cache["proj_bytes"], cache["proj_unj_bytes"])
        ):
            frustum_planes = cache["frustum_planes"]
            visible_batches = cache["visible_batches"]
            visible_indices_list = cache["visible_indices_list"]
        else:
            frustum_planes = extract_frustum_planes(view_mat, proj_mat)
            visible_batches = []
            visible_indices_list = []
            if self.show_meshes and self.batches:
                if self._bbox_mins is not None and len(self._bbox_mins) == len(self.batches):
                    cull_mask = batch_frustum_cull(frustum_planes, self._bbox_mins, self._bbox_maxs)
                else:
                    cull_mask = np.array(
                        [is_aabb_in_frustum(frustum_planes, b.world_bbox_min, b.world_bbox_max) for b in self.batches],
                        dtype=bool,
                    )
                active_purp = self.active_purposes
                has_sel = bool(self.show_selection_highlight and selected_set)
                for idx in np.flatnonzero(cull_mask):
                    batch = self.batches[idx]
                    if batch.purpose not in active_purp or self._is_batch_locally_muted(batch):
                        continue
                    visible_indices_list.append(int(idx))
                    is_selected = has_sel and is_prim_selected(batch.prim_path)
                    visible_batches.append((batch, is_selected))

        self._render_overlays_internal(
            view_mat=view_mat,
            proj_mat=proj_mat,
            view_arr=view_arr,
            proj_arr=proj_arr,
            frustum_planes=frustum_planes,
            draw_mode=draw_mode,
            selected_prim_path=selected_prim_path,
            selected_set=selected_set,
            is_prim_selected=is_prim_selected,
            visible_batches=visible_batches,
            visible_indices_list=visible_indices_list,
            is_shaded=is_shaded,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            target_fbo=target_fbo,
            wire_proj_arr=np.array(wire_proj_mat, dtype=np.float32).flatten() if wire_proj_mat is not None else None,
        )

    def _render_overlays_internal(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        view_arr: np.ndarray,
        proj_arr: np.ndarray,
        frustum_planes: np.ndarray,
        draw_mode: str,
        selected_prim_path: Optional[Any],
        selected_set: Set[str],
        is_prim_selected,
        visible_batches: List[Tuple[RenderPrimBatch, bool]],
        visible_indices_list: List[int],
        is_shaded: bool,
        viewport_width: int,
        viewport_height: int,
        target_fbo: Optional[int],
        wire_proj_arr: Optional[np.ndarray] = None,
    ):
        if draw_mode == "Bounding Box":
            GL.glEnable(GL.GL_DEPTH_TEST)
            norm_boxes = [(b.world_bbox_min, b.world_bbox_max) for b, is_sel in visible_batches if not is_sel]
            sel_boxes = [(b.world_bbox_min, b.world_bbox_max) for b, is_sel in visible_batches if is_sel]
            if norm_boxes:
                self._draw_bboxes_batched(norm_boxes, proj_arr, view_arr, (0.65, 0.68, 0.72), 1.2)
            if sel_boxes:
                self._draw_bboxes_batched(sel_boxes, proj_arr, view_arr, (1.0, 0.65, 0.1), 1.6)
        elif draw_mode == "Points":
            if visible_batches and self.wire_shader.is_valid:
                GL.glEnable(GL.GL_DEPTH_TEST)
                self._ensure_mega_points_vbo()
                GL.glUseProgram(self.wire_shader.program)
                GL.glUniformMatrix4fv(self.wire_shader.loc_view, 1, GL.GL_FALSE, view_arr)
                GL.glUniformMatrix4fv(self.wire_shader.loc_proj, 1, GL.GL_FALSE, proj_arr)

                mega_firsts, mega_counts, fallback_pts = [], [], []
                for idx, (batch, is_sel) in zip(visible_indices_list, visible_batches):
                    if not is_sel and idx in self._mega_points_batch_set and idx not in self._mega_excluded:
                        f, c = self._mega_points_ranges[idx]
                        mega_firsts.append(f)
                        mega_counts.append(c)
                    else:
                        fallback_pts.append((batch, is_sel))

                if mega_firsts and self._mega_points_vao:
                    ident = np.eye(4, dtype=np.float32).ravel()
                    GL.glUniform1i(self.wire_shader.loc_use_instancing, 0)
                    GL.glUniformMatrix4fv(self.wire_shader.loc_model, 1, GL.GL_FALSE, ident)
                    GL.glUniform3f(self.wire_shader.loc_color, 0.78, 0.82, 0.88)
                    GL.glPointSize(2.5)
                    GL.glBindVertexArray(self._mega_points_vao)
                    GL.glMultiDrawArrays(GL.GL_POINTS, np.asarray(mega_firsts, dtype=np.int32), np.asarray(mega_counts, dtype=np.int32), len(mega_firsts))

                for batch, is_sel in fallback_pts:
                    gpu_buf = self._ensure_batch_gpu_buffers(batch)
                    if gpu_buf is None or not gpu_buf.vao_smooth or gpu_buf.vertex_count == 0:
                        continue
                    GL.glUniform1i(self.wire_shader.loc_use_instancing, 0)
                    GL.glUniformMatrix4fv(self.wire_shader.loc_model, 1, GL.GL_FALSE, batch.transform_matrix.astype(np.float32).flatten())
                    GL.glUniform3f(self.wire_shader.loc_color, *( (1.0, 0.62, 0.12) if is_sel else (0.78, 0.82, 0.88) ))
                    GL.glPointSize(4.0 if is_sel else 2.5)
                    GL.glBindVertexArray(gpu_buf.vao_smooth)
                    GL.glDrawArrays(GL.GL_POINTS, 0, gpu_buf.vertex_count)

                GL.glPointSize(1.0)
                GL.glBindVertexArray(0)
                GL.glUseProgram(0)
        else:
            # Clean Quad Wireframe Pass (Wireframe / Wireframe On Surface modes)
            show_all_wires = draw_mode in ("Wireframe", "Wireframe On Surface")
            wire_batches = [
                (idx, b, sel) for idx, (b, sel) in zip(visible_indices_list, visible_batches)
                if show_all_wires or (draw_mode in ("Wireframe", "Points") and sel)
            ]
            if wire_batches and self.wire_shader.is_valid:
                w_proj_arr = wire_proj_arr if (draw_mode == "Wireframe On Surface" and wire_proj_arr is not None) else proj_arr
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glDepthFunc(GL.GL_LEQUAL)
                GL.glDepthMask(GL.GL_TRUE)
                GL.glUseProgram(self.wire_shader.program)
                GL.glUniformMatrix4fv(self.wire_shader.loc_view, 1, GL.GL_FALSE, view_arr)
                GL.glUniformMatrix4fv(self.wire_shader.loc_proj, 1, GL.GL_FALSE, w_proj_arr)

                fallback_wires = wire_batches
                if show_all_wires:
                    self._ensure_mega_wire_vbo()
                    mega_w_firsts, mega_w_counts, fallback_wires = [], [], []
                    for idx, batch, is_sel in wire_batches:
                        if not is_sel and idx in self._mega_wire_batch_set and idx not in self._mega_excluded:
                            f, c = self._mega_wire_ranges[idx]
                            mega_w_firsts.append(f)
                            mega_w_counts.append(c)
                        else:
                            fallback_wires.append((idx, batch, is_sel))

                    if mega_w_firsts and self._mega_wire_vao:
                        ident = np.eye(4, dtype=np.float32).ravel()
                        GL.glUniform1i(self.wire_shader.loc_use_instancing, 0)
                        GL.glUniformMatrix4fv(self.wire_shader.loc_model, 1, GL.GL_FALSE, ident)
                        GL.glUniform3f(self.wire_shader.loc_color, *( (0.18, 0.19, 0.22) if draw_mode == "Wireframe On Surface" else (0.78, 0.80, 0.84) ))
                        GL.glLineWidth(1.0)
                        GL.glBindVertexArray(self._mega_wire_vao)
                        GL.glMultiDrawArrays(GL.GL_LINES, np.asarray(mega_w_firsts, dtype=np.int32), np.asarray(mega_w_counts, dtype=np.int32), len(mega_w_firsts))

                wire_groups: Dict[Tuple[bool, int], List[RenderPrimBatch]] = {}
                for _, batch, is_sel in fallback_wires:
                    gpu_buf = self._ensure_batch_gpu_buffers(batch)
                    if gpu_buf is None or not gpu_buf.vao_wire or gpu_buf.wire_vertex_count == 0:
                        continue
                    wire_groups.setdefault((is_sel, id(gpu_buf)), []).append(batch)

                vp_w, vp_h = max(1, int(viewport_width)), max(1, int(viewport_height))
                for (is_sel, _), group in wire_groups.items():
                    gpu_buf = group[0].gpu_buffers
                    col = (1.0, 0.62, 0.12) if is_sel else ((0.18, 0.19, 0.22) if draw_mode == "Wireframe On Surface" else (0.78, 0.80, 0.84))
                    use_thick = bool(is_sel and self.thick_line_shader.is_valid)
                    sh = self.thick_line_shader if use_thick else self.wire_shader
                    GL.glUseProgram(sh.program)
                    GL.glUniformMatrix4fv(sh.loc_view, 1, GL.GL_FALSE, view_arr)
                    GL.glUniformMatrix4fv(sh.loc_proj, 1, GL.GL_FALSE, w_proj_arr)
                    if use_thick:
                        GL.glUniform1f(sh.loc_depth_bias, 0.00012)
                        GL.glUniform2f(sh.loc_viewport_size, float(vp_w), float(vp_h))
                        GL.glUniform1f(sh.loc_line_width, 1.6)
                        GL.glUniform4f(sh.loc_color, col[0], col[1], col[2], 1.0)
                    else:
                        GL.glUniform3f(sh.loc_color, *col)
                        GL.glLineWidth(1.0)

                    GL.glBindVertexArray(gpu_buf.vao_wire)
                    inst_mats = self._collect_group_matrices(group)
                    if inst_mats is not None and len(inst_mats) > 0:
                        GL.glUniform1i(sh.loc_use_instancing, 1)
                        self._bind_instance_vbo(inst_mats)
                        GL.glDrawArraysInstanced(GL.GL_LINES, 0, gpu_buf.wire_vertex_count, len(inst_mats))
                        self._unbind_instance_attribs()
                    else:
                        GL.glUniform1i(sh.loc_use_instancing, 0)
                        GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, group[0].transform_matrix.astype(np.float32).flatten())
                        GL.glDrawArrays(GL.GL_LINES, 0, gpu_buf.wire_vertex_count)

                GL.glBindVertexArray(0)
                GL.glUseProgram(0)

        # Draw bounding box(es) if show_bboxes is enabled (batched VBO)
        if self.show_bboxes:
            self._draw_scene_bboxes(selected_set, is_prim_selected, proj_arr, view_arr)

        # Draw light & skeleton visualizers in wireframe (Core VAO)
        self._draw_light_batches_wireframe(
            proj_arr=proj_arr,
            view_arr=view_arr,
            is_prim_selected=is_prim_selected,
        )

        # Draw GeomModelAPI wireframe modes ('bounds' and 'origin') via Core VAO
        if self.show_meshes and self.draw_mode_wire_batches and self.wire_shader.is_valid:
            GL.glEnable(GL.GL_DEPTH_TEST)
            if not self._overlay_wire_vao:
                self._overlay_wire_vao = int(GL.glGenVertexArrays(1))
                self._overlay_wire_vbo = int(GL.glGenBuffers(1))
                GL.glBindVertexArray(self._overlay_wire_vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._overlay_wire_vbo)
                GL.glEnableVertexAttribArray(0)
                GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            else:
                GL.glBindVertexArray(self._overlay_wire_vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._overlay_wire_vbo)

            vp_w, vp_h = max(1, int(viewport_width)), max(1, int(viewport_height))
            for dw in self.draw_mode_wire_batches:
                if dw.purpose not in self.active_purposes or self._is_prim_locally_muted(dw.prim_path):
                    continue
                if not is_aabb_in_frustum(frustum_planes, dw.world_bbox_min, dw.world_bbox_max):
                    continue
                is_selected = bool(self.show_selection_highlight and is_prim_selected(dw.prim_path))
                lw = 2.2 if is_selected else 1.5
                use_thick = bool(self.thick_line_shader.is_valid)
                sh = self.thick_line_shader if use_thick else self.wire_shader
                GL.glUseProgram(sh.program)
                GL.glUniformMatrix4fv(sh.loc_view, 1, GL.GL_FALSE, view_arr)
                GL.glUniformMatrix4fv(sh.loc_proj, 1, GL.GL_FALSE, proj_arr)
                GL.glUniform1i(sh.loc_use_instancing, 0)
                GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, dw.transform_matrix.astype(np.float32).flatten())
                if use_thick:
                    GL.glUniform1f(sh.loc_depth_bias, 0.0)
                    GL.glUniform2f(sh.loc_viewport_size, float(vp_w), float(vp_h))
                    GL.glUniform1f(sh.loc_line_width, lw)
                for seg_verts, seg_col in dw.segments:
                    if seg_verts is None or len(seg_verts) == 0:
                        continue
                    col = (1.0, 0.68, 0.15) if is_selected else seg_col
                    if use_thick:
                        GL.glUniform4f(sh.loc_color, col[0], col[1], col[2], 1.0)
                    else:
                        GL.glUniform3f(sh.loc_color, *col)
                    v_arr = np.ascontiguousarray(seg_verts, dtype=np.float32)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, v_arr.nbytes, v_arr, GL.GL_STREAM_DRAW)
                    GL.glDrawArrays(GL.GL_LINES, 0, len(v_arr))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindVertexArray(0)
            GL.glUseProgram(0)

        # 4. Crisp Screen-Space Selection Silhouette Outline
        if self.show_selection_highlight and selected_set and (is_shaded or draw_mode == "Points"):
            self.render_selection_outline(
                view_mat,
                proj_mat,
                selected_prim_path,
                viewport_width,
                viewport_height,
                target_fbo=target_fbo,
            )

    def _draw_scene_bboxes(
        self,
        selected_set: Set[str],
        is_prim_selected,
        proj_arr: np.ndarray,
        view_arr: np.ndarray,
    ):
        """Draws batched AABBs for scene primitives and multi-prim selected hierarchy groups."""
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        norm_boxes, sel_boxes = [], []
        for b in self.batches:
            if b.purpose not in self.active_purposes:
                continue
            if is_prim_selected(b.prim_path):
                sel_boxes.append((b.world_bbox_min, b.world_bbox_max))
            else:
                norm_boxes.append((b.world_bbox_min, b.world_bbox_max))
        if norm_boxes:
            self._draw_bboxes_batched(norm_boxes, proj_arr, view_arr, (0.50, 0.52, 0.55), 1.2)
        if sel_boxes:
            self._draw_bboxes_batched(sel_boxes, proj_arr, view_arr, (1.0, 0.75, 0.25), 1.5)

        if selected_set:
            group_boxes = []
            for target in selected_set:
                matching_batches = [
                    b for b in self.batches
                    if b.purpose in self.active_purposes
                    and (b.prim_path == target or b.prim_path.startswith(target + "/"))
                ]
                if matching_batches and (len(matching_batches) > 1 or matching_batches[0].prim_path != target):
                    sel_min = Gf.Vec3d(
                        min(b.world_bbox_min[0] for b in matching_batches),
                        min(b.world_bbox_min[1] for b in matching_batches),
                        min(b.world_bbox_min[2] for b in matching_batches),
                    )
                    sel_max = Gf.Vec3d(
                        max(b.world_bbox_max[0] for b in matching_batches),
                        max(b.world_bbox_max[1] for b in matching_batches),
                        max(b.world_bbox_max[2] for b in matching_batches),
                    )
                    group_boxes.append((sel_min, sel_max))
            if group_boxes:
                self._draw_bboxes_batched(group_boxes, proj_arr, view_arr, (1.0, 0.82, 0.20), 1.8)

    def render_bboxes_overlay(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        selected_prim_path: Any = None,
        viewport_width: int = 0,
        viewport_height: int = 0,
        target_fbo: Optional[int] = None,
        viewport_rect: Optional[Tuple[int, int, int, int]] = None,
    ):
        """Renders primitive bounding box overlays in Render modes (RTX / Path Tracer)."""
        if not getattr(self, "show_bboxes", False) or not self.batches:
            return
        if target_fbo is not None:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        if viewport_rect is not None:
            GL.glViewport(int(viewport_rect[0]), int(viewport_rect[1]), max(1, int(viewport_rect[2])), max(1, int(viewport_rect[3])))
        elif viewport_width > 0 and viewport_height > 0:
            GL.glViewport(0, 0, int(viewport_width), int(viewport_height))

        if isinstance(selected_prim_path, (set, list, tuple)):
            selected_set = {p for p in selected_prim_path if p}
        elif selected_prim_path:
            selected_set = {selected_prim_path}
        else:
            selected_set = set()
        selected_prefixes = [p.rstrip("/") + "/" for p in selected_set]
        show_sel = bool(getattr(self, "show_selection_highlight", True))

        def _is_sel(path: str) -> bool:
            if not show_sel or not selected_set:
                return False
            if path in selected_set:
                return True
            return any(path.startswith(pref) for pref in selected_prefixes)

        view_arr = np.array(view_mat, dtype=np.float32).flatten()
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()
        self._draw_scene_bboxes(selected_set, _is_sel, proj_arr, view_arr)

    def _draw_light_batches_wireframe(
        self,
        proj_arr: np.ndarray,
        view_arr: np.ndarray,
        is_prim_selected,
        include_lights_and_cameras: bool = True,
        include_skeletons: bool = True,
        depth_test: bool = True,
    ):
        """Draws light, camera, and skeleton wireframe visualizers using a dirty-cached batched VBO + frustum culling."""
        self._last_light_icon_draw_calls = 0
        if not self.light_batches:
            return
        want_lights = include_lights_and_cameras and self.show_lights
        want_skel = include_skeletons and self.show_skeletons
        if not want_lights and not want_skel:
            return
        self.wire_shader.init_gl()
        self.thick_line_shader.init_gl()
        use_thick = bool(self.thick_line_shader.is_valid)
        sh = self.thick_line_shader if use_thick else self.wire_shader
        if not sh.is_valid:
            return

        active_items: List[Tuple[RenderLightBatch, bool]] = []
        sel_flags: List[bool] = []
        show_sel = bool(self.show_selection_highlight)
        act_cam = getattr(self, "active_camera_path", None)
        for lb in self.light_batches:
            if lb.light_type == "Skeleton":
                if not want_skel or self._is_prim_locally_muted(lb.prim_path):
                    continue
            elif not want_lights or self._is_prim_locally_muted(lb.prim_path):
                continue
            if act_cam == lb.prim_path:
                continue
            if lb.wire_lines is None or len(lb.wire_lines) == 0:
                continue
            is_sel = bool(show_sel and is_prim_selected(lb.prim_path))
            active_items.append((lb, is_sel))
            sel_flags.append(is_sel)

        if not active_items:
            return

        cache_sig = (
            int(getattr(self, "_scene_revision", 0)),
            int(getattr(self, "_xform_revision", 0)),
            bool(want_lights),
            bool(want_skel),
            act_cam,
            frozenset(self.locally_muted_prims),
            len(active_items),
            tuple(sel_flags),
        )
        if cache_sig != getattr(self, "_light_overlay_cache_sig", None) or not getattr(self, "_light_overlay_vao", 0):
            import ctypes
            unsel_items = [lb for lb, is_sel in active_items if not is_sel]
            sel_items = [lb for lb, is_sel in active_items if is_sel]
            ordered = [(lb, False) for lb in unsel_items] + [(lb, True) for lb in sel_items]

            chunks = []
            centers = []
            radii = []
            firsts = []
            counts = []
            is_sel_arr = []
            cursor = 0
            unsel_verts = 0
            for lb, is_sel in ordered:
                v_loc = np.asarray(lb.wire_lines, dtype=np.float32)
                m = np.asarray(lb.transform_matrix, dtype=np.float32)
                v_w = v_loc @ m[:3, :3] + m[3, :3]
                if is_sel:
                    col = (1.0, 0.68, 0.15)
                elif lb.light_type == "Camera":
                    col = (0.35, 0.82, 0.95)
                else:
                    col = (0.95, 0.88, 0.40)
                col_arr = np.broadcast_to(np.array(col, dtype=np.float32), (len(v_w), 3))
                chunks.append(np.hstack((v_w, col_arr)))
                vmin = v_w.min(axis=0)
                vmax = v_w.max(axis=0)
                centers.append(0.5 * (vmin + vmax))
                radii.append(max(float(np.linalg.norm(0.5 * (vmax - vmin))), 0.05))
                firsts.append(cursor)
                counts.append(len(v_w))
                is_sel_arr.append(is_sel)
                cursor += len(v_w)
                if not is_sel:
                    unsel_verts += len(v_w)

            packed = np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
            if not getattr(self, "_light_overlay_vao", 0):
                self._light_overlay_vao = int(GL.glGenVertexArrays(1))
                self._light_overlay_vbo = int(GL.glGenBuffers(1))
            GL.glBindVertexArray(self._light_overlay_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._light_overlay_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, packed.nbytes, packed, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(0))
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(12))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

            self._light_overlay_centers = np.asarray(centers, dtype=np.float32)
            self._light_overlay_radii = np.asarray(radii, dtype=np.float32)
            self._light_overlay_firsts = np.asarray(firsts, dtype=np.int32)
            self._light_overlay_counts = np.asarray(counts, dtype=np.int32)
            self._light_overlay_is_sel = np.asarray(is_sel_arr, dtype=bool)
            self._light_overlay_unsel_count = int(unsel_verts)
            self._light_overlay_sel_count = int(cursor - unsel_verts)
            self._light_overlay_total_verts = int(cursor)
            self._light_overlay_cache_sig = cache_sig

        frustum_planes = extract_frustum_planes(view_arr.reshape(4, 4), proj_arr.reshape(4, 4))
        centers = self._light_overlay_centers
        radii = self._light_overlay_radii
        signed_d = centers @ frustum_planes[:, :3].T + frustum_planes[:, 3]
        vis_mask = np.all(signed_d >= -radii[:, None], axis=1)
        if not np.any(vis_mask):
            return

        GL.glDisable(GL.GL_BLEND)
        if depth_test:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
        else:
            GL.glDisable(GL.GL_DEPTH_TEST)

        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        vp_w, vp_h = max(1, int(vp[2])), max(1, int(vp[3]))
        GL.glBindVertexArray(self._light_overlay_vao)
        GL.glUseProgram(sh.program)
        GL.glUniformMatrix4fv(sh.loc_view, 1, GL.GL_FALSE, view_arr)
        GL.glUniformMatrix4fv(sh.loc_proj, 1, GL.GL_FALSE, proj_arr)
        GL.glUniform1i(sh.loc_use_instancing, 0)
        if getattr(sh, "loc_use_vertex_color", -1) != -1:
            GL.glUniform1i(sh.loc_use_vertex_color, 1)
        GL.glUniformMatrix4fv(sh.loc_model, 1, GL.GL_FALSE, self._IDENTITY_4X4_F32)
        if use_thick:
            GL.glUniform1f(sh.loc_depth_bias, 0.0)
            GL.glUniform2f(sh.loc_viewport_size, float(vp_w), float(vp_h))
            GL.glUniform4f(sh.loc_color, 1.0, 1.0, 1.0, 1.0)

        draw_calls = 0
        is_sel_mask = self._light_overlay_is_sel
        unsel_vis = (~is_sel_mask) & vis_mask
        if np.any(unsel_vis):
            if use_thick:
                GL.glUniform1f(sh.loc_line_width, 1.8)
            if np.all(unsel_vis[~is_sel_mask]) and self._light_overlay_unsel_count > 0:
                GL.glDrawArrays(GL.GL_LINES, 0, self._light_overlay_unsel_count)
            else:
                f_u = np.ascontiguousarray(self._light_overlay_firsts[unsel_vis], dtype=np.int32)
                c_u = np.ascontiguousarray(self._light_overlay_counts[unsel_vis], dtype=np.int32)
                GL.glMultiDrawArrays(GL.GL_LINES, f_u, c_u, len(f_u))
            draw_calls += 1

        sel_vis = is_sel_mask & vis_mask
        if np.any(sel_vis):
            if use_thick:
                GL.glUniform1f(sh.loc_line_width, 2.4)
            if np.all(sel_vis[is_sel_mask]) and self._light_overlay_sel_count > 0:
                GL.glDrawArrays(GL.GL_LINES, self._light_overlay_unsel_count, self._light_overlay_sel_count)
            else:
                f_s = np.ascontiguousarray(self._light_overlay_firsts[sel_vis], dtype=np.int32)
                c_s = np.ascontiguousarray(self._light_overlay_counts[sel_vis], dtype=np.int32)
                GL.glMultiDrawArrays(GL.GL_LINES, f_s, c_s, len(f_s))
            draw_calls += 1

        self._last_light_icon_draw_calls = draw_calls
        if getattr(sh, "loc_use_vertex_color", -1) != -1:
            GL.glUniform1i(sh.loc_use_vertex_color, 0)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def render_light_and_camera_overlays(
        self,
        view_mat: Gf.Matrix4d,
        proj_mat: Gf.Matrix4d,
        selected_prim_path: Any = None,
        viewport_width: int = 0,
        viewport_height: int = 0,
        target_fbo: Optional[int] = None,
        viewport_rect: Optional[Tuple[int, int, int, int]] = None,
    ):
        """Renders light, camera, and skeleton wireframe overlays in Render modes (RTX / Path Tracer)."""
        want_lights = bool(getattr(self, "show_lights", True))
        want_skel = bool(getattr(self, "show_skeletons", False))
        if not self.light_batches or (not want_lights and not want_skel):
            return
        if target_fbo is not None:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
        if viewport_rect is not None:
            GL.glViewport(int(viewport_rect[0]), int(viewport_rect[1]), max(1, int(viewport_rect[2])), max(1, int(viewport_rect[3])))
        elif viewport_width > 0 and viewport_height > 0:
            GL.glViewport(0, 0, int(viewport_width), int(viewport_height))

        if isinstance(selected_prim_path, (set, list, tuple)):
            selected_set = {p for p in selected_prim_path if p}
        elif selected_prim_path:
            selected_set = {selected_prim_path}
        else:
            selected_set = set()
        selected_prefixes = [p.rstrip("/") + "/" for p in selected_set]

        def _is_sel(path: str) -> bool:
            if not selected_set:
                return False
            if path in selected_set:
                return True
            return any(path.startswith(pref) for pref in selected_prefixes)

        view_arr = np.array(view_mat, dtype=np.float32).flatten()
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()
        self._draw_light_batches_wireframe(
            proj_arr=proj_arr,
            view_arr=view_arr,
            is_prim_selected=_is_sel,
            include_lights_and_cameras=want_lights,
            include_skeletons=want_skel,
            depth_test=True,
        )

    def draw_dome_background(self, view_mat: Gf.Matrix4d, proj_mat: Gf.Matrix4d):
        """Draws the DomeLight HDRI background sky sphere using SkyShader with ACES/sRGB tonemapping."""
        if self.lighting_mode == "Default Lights":
            return
        if not self.show_dome_background:
            return
        if self.dome_intensity <= 1e-6:
            return
        if not (self.has_dome_light or self.dome_texture_path):
            return

        self.sky_shader.init_gl()
        if not self.sky_shader.is_valid:
            return

        if self.dome_texture_path:
            tex_id = (
                TextureManager.peek_texture(self.dome_texture_path)
                if getattr(self, "_defer_uncached_dome_ibl", False)
                else TextureManager.get_texture(self.dome_texture_path)
            )
        else:
            tex_id = None

        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self.sky_shader.program)

        vm_no_trans = np.array(view_mat, dtype=np.float32)
        vm_no_trans[3, :3] = 0.0
        proj_arr = np.array(proj_mat, dtype=np.float32).flatten()

        GL.glUniformMatrix4fv(self.sky_shader.loc_view_no_trans, 1, GL.GL_FALSE, vm_no_trans.flatten())
        GL.glUniformMatrix4fv(self.sky_shader.loc_proj, 1, GL.GL_FALSE, proj_arr)

        if tex_id:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
            GL.glUniform1i(self.sky_shader.loc_has_sky_map, 1)
        else:
            GL.glUniform1i(self.sky_shader.loc_has_sky_map, 0)

        GL.glUniform3f(self.sky_shader.loc_sky_color, *self.dome_color)
        GL.glUniform1f(self.sky_shader.loc_sky_intensity, self.dome_intensity)
        if self.sky_shader.loc_sky_rot_mat != -1:
            GL.glUniformMatrix3fv(self.sky_shader.loc_sky_rot_mat, 1, GL.GL_FALSE, self.dome_rotation_mat)

        c_mode_int = 1 if self.color_mode == "sRGB" else (2 if self.color_mode == "Raw" else 0)
        GL.glUniform1i(self.sky_shader.loc_color_mode, c_mode_int)

        cm = ColorManager.get_instance()
        d_name = cm.active_display.lower()
        if "p3" in d_name:
            disp_mode_idx = 1
        elif "1886" in d_name:
            disp_mode_idx = 2
        elif "raw" in d_name:
            disp_mode_idx = 3
        else:
            disp_mode_idx = 0

        v_name = cm.active_view.lower()
        if not cm.ocio_enabled or "raw" in v_name:
            view_mode_idx = 2
        elif "un-tone" in v_name or "untone" in v_name:
            view_mode_idx = 1
        else:
            view_mode_idx = 0

        GL.glUniform1i(self.sky_shader.loc_display_mode, disp_mode_idx)
        GL.glUniform1i(self.sky_shader.loc_view_mode, view_mode_idx)
        GL.glUniform1i(self.sky_shader.loc_ocio_enabled, 1 if cm.ocio_enabled else 0)
        if getattr(self.sky_shader, "loc_exposure", -1) != -1:
            GL.glUniform1f(self.sky_shader.loc_exposure, float(getattr(self, "exposure", 0.0)))
        ocio_lut_tid = TextureManager.get_ocio_lut_texture(cm) if (cm.ocio_enabled and view_mode_idx != 2 and self.color_mode != "Raw") else None
        if ocio_lut_tid and getattr(self.sky_shader, "loc_ocio_lut3d", -1) != -1:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_3D, ocio_lut_tid)
            GL.glUniform1i(self.sky_shader.loc_ocio_lut3d, 1)
            GL.glUniform1i(self.sky_shader.loc_has_ocio_lut, 1)
        elif getattr(self.sky_shader, "loc_has_ocio_lut", -1) != -1:
            GL.glUniform1i(self.sky_shader.loc_has_ocio_lut, 0)

        dome_cs_idx = 1
        if self.dome_texture_path:
            dcs = cm.resolve_file_colorspace(self.dome_texture_path).lower()
            if "srgb encoded" in dcs:
                dome_cs_idx = 0
            elif "acescg" in dcs:
                dome_cs_idx = 2
            elif "aces2065" in dcs:
                dome_cs_idx = 3
            else:
                dome_cs_idx = 1
        if getattr(self.sky_shader, "loc_dome_format", -1) != -1:
            GL.glUniform1i(self.sky_shader.loc_dome_format, int(getattr(self, "dome_texture_format", 0) or 0))
        GL.glUniform1i(self.sky_shader.loc_dome_colorspace, dome_cs_idx)

        if not getattr(self, "_sky_vao", 0):
            sky_arr = np.ascontiguousarray(self.sky_sphere_verts, dtype=np.float32)
            sky_vbo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, sky_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, sky_arr.nbytes, sky_arr, GL.GL_STATIC_DRAW)
            sky_vao = int(GL.glGenVertexArrays(1))
            GL.glBindVertexArray(sky_vao)
            GL.glEnableVertexAttribArray(self.sky_shader.attrib_pos)
            GL.glVertexAttribPointer(self.sky_shader.attrib_pos, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glBindVertexArray(0)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._sky_vbo = sky_vbo
            self._sky_vao = sky_vao
        GL.glBindVertexArray(self._sky_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self.sky_sphere_verts))
        GL.glBindVertexArray(0)

        if tex_id:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        if ocio_lut_tid and getattr(self.sky_shader, "loc_ocio_lut3d", -1) != -1:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_3D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glUseProgram(0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_DEPTH_TEST)

    @staticmethod
    @staticmethod
    def compute_world_aabb(local_min: Gf.Vec3d, local_max: Gf.Vec3d, transform_matrix: np.ndarray) -> Tuple[Gf.Vec3d, Gf.Vec3d]:
        """Calculates exact world-space Axis-Aligned Bounding Box (AABB) without rotation or duplicate scaling."""
        lx0, ly0, lz0 = float(local_min[0]), float(local_min[1]), float(local_min[2])
        lx1, ly1, lz1 = float(local_max[0]), float(local_max[1]), float(local_max[2])
        corners = np.array([
            [lx0, ly0, lz0, 1.0],
            [lx1, ly0, lz0, 1.0],
            [lx0, ly1, lz0, 1.0],
            [lx1, ly1, lz0, 1.0],
            [lx0, ly0, lz1, 1.0],
            [lx1, ly0, lz1, 1.0],
            [lx0, ly1, lz1, 1.0],
            [lx1, ly1, lz1, 1.0],
        ], dtype=np.float32)
        world_pts = corners @ transform_matrix
        w_min = np.min(world_pts[:, :3], axis=0)
        w_max = np.max(world_pts[:, :3], axis=0)
        return (
            Gf.Vec3d(float(w_min[0]), float(w_min[1]), float(w_min[2])),
            Gf.Vec3d(float(w_max[0]), float(w_max[1]), float(w_max[2])),
        )

    def refresh_materials_from_stage(self, stage: Optional[Usd.Stage], time_code: float = 0.0) -> bool:
        """Material-only fast-path: recompiles CompiledMaterialIR + updates MaterialSSBO/Mtlx without rebuilding geometry."""
        if not stage or not self.batches:
            return False

        _t0 = time.perf_counter()
        tc = Usd.TimeCode(time_code)
        mat_cache: Dict[str, Any] = {}
        resolver = MaterialResolver(material_cache=mat_cache)
        cm = ColorManager.get_instance()
        trans_or_cutout_changed = False

        for b in self.batches:
            prim = stage.GetPrimAtPath(Sdf.Path(b.prim_path))
            if not prim or not prim.IsValid() or not prim.IsActive():
                return False

            was_trans = self._is_batch_translucent(b)
            was_cutout = bool(getattr(b, "alpha_cutout", False))
            was_mtlx = self._is_batch_mtlx_gbuf(b)
            was_tex_sig = (
                getattr(b, "diffuse_tex_path", None),
                getattr(b, "normal_tex_path", None),
                getattr(b, "roughness_tex_path", None),
                getattr(b, "metallic_tex_path", None),
                getattr(b, "opacity_tex_path", None),
                getattr(b, "orm_tex_path", None),
                bool(getattr(b, "udim_tiles", None)),
            )

            mat_ir = _dc_replace(resolver.compile_material(prim, tc, stage))
            diff_tex = mat_ir.diffuse_tex_path
            rough_tex = mat_ir.roughness_tex_path
            norm_tex = mat_ir.normal_tex_path
            metal_tex = mat_ir.metallic_tex_path

            authored_cs_map = dict(getattr(resolver, "_tex_authored_cs", {}) or {})
            ir_authored_cs = getattr(mat_ir, "tex_authored_cs", None)
            if ir_authored_cs:
                authored_cs_map.update(ir_authored_cs)

            diffuse_is_srgb = True
            diffuse_colorspace = 0
            if diff_tex:
                resolved_cs = (authored_cs_map.get(diff_tex) or cm.resolve_file_colorspace(diff_tex)).lower()
                diffuse_is_srgb = not cm.is_linear_colorspace(resolved_cs)
                if "linear" in resolved_cs or "lin_" in resolved_cs or "raw" in resolved_cs:
                    diffuse_colorspace = 1
                elif "acescg" in resolved_cs:
                    diffuse_colorspace = 2
                elif "aces2065" in resolved_cs:
                    diffuse_colorspace = 3

            rough_is_srgb = False
            if rough_tex:
                resolved_rough_cs = (authored_cs_map.get(rough_tex) or cm.resolve_file_colorspace(rough_tex)).lower()
                rough_is_srgb = not cm.is_linear_colorspace(resolved_rough_cs)
            mat_ir.rough_is_srgb = rough_is_srgb

            opacity = float(mat_ir.opacity)
            try:
                do_attr = UsdGeom.Gprim(prim).GetDisplayOpacityAttr()
                if do_attr and do_attr.HasValue():
                    do_vals = do_attr.Get(tc)
                    if do_vals and len(do_vals) > 0:
                        opacity *= float(max(0.0, min(1.0, float(do_vals[0]))))
            except Exception as _exc:
                _LOGGER.debug("DisplayOpacity refresh failed on %s: %s", prim.GetPath(), _exc)
            mat_ir.opacity = opacity

            batch_udims: Dict[str, Dict[int, str]] = {}
            udim_reg = dict(getattr(resolver, "_tex_udim_tiles", {}) or {})
            ir_udims = getattr(mat_ir, "udim_tiles", None)
            if ir_udims:
                udim_reg.update(ir_udims)
            if udim_reg:
                for ch_path in (
                    diff_tex,
                    norm_tex,
                    rough_tex,
                    metal_tex,
                    mat_ir.opacity_tex_path,
                    mat_ir.emission_tex_path,
                    getattr(mat_ir, "orm_tex_path", None),
                ):
                    if ch_path:
                        np_p = os.path.normpath(os.path.abspath(ch_path))
                        tmap = udim_reg.get(ch_path) or udim_reg.get(np_p)
                        if tmap and len(tmap) >= 1:
                            batch_udims[np_p] = dict(tmap)

            if prim.IsA(UsdGeom.Mesh):
                try:
                    ds_val = UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get(tc)
                    ds_mesh = bool(ds_val) if ds_val is not None else False
                except Exception:
                    ds_mesh = False
                mat_ir.double_sided = bool(getattr(mat_ir, "double_sided", False) or ds_mesh)

            b.base_color = (
                float(mat_ir.base_color[0]) * float(mat_ir.base_weight),
                float(mat_ir.base_color[1]) * float(mat_ir.base_weight),
                float(mat_ir.base_color[2]) * float(mat_ir.base_weight),
            )
            b.roughness = float(mat_ir.roughness)
            b.metallic = float(mat_ir.metallic)
            b.diffuse_tex_path = diff_tex
            b.normal_tex_path = norm_tex
            b.roughness_tex_path = rough_tex
            b.metallic_tex_path = metal_tex
            b.opacity_tex_path = mat_ir.opacity_tex_path
            b.diffuse_is_srgb = diffuse_is_srgb
            b.diffuse_colorspace = diffuse_colorspace
            b.double_sided = bool(mat_ir.double_sided)
            b.alpha_cutout = bool(mat_ir.alpha_cutout)
            b.normal_scale = float(mat_ir.normal_scale)
            b.base_remap = mat_ir.base_remap
            b.base_gamma = float(mat_ir.base_gamma)
            b.rough_remap = mat_ir.rough_remap
            b.rough_gamma = float(mat_ir.rough_gamma)
            b.rough_gamma_encode = bool(mat_ir.rough_gamma_encode)
            b.rough_is_srgb = rough_is_srgb
            b.opacity = opacity
            b.ior = float(mat_ir.ior)
            b.transmission = float(mat_ir.transmission)
            b.transmission_color = tuple(mat_ir.transmission_color)
            b.transmission_depth = float(mat_ir.transmission_depth)
            b.thin_walled = bool(mat_ir.thin_walled)
            b.subsurface = float(mat_ir.subsurface)
            b.subsurface_color = tuple(mat_ir.subsurface_color)
            b.subsurface_radius = tuple(mat_ir.subsurface_radius)
            b.subsurface_anisotropy = float(mat_ir.subsurface_anisotropy)
            b.coat_weight = float(mat_ir.coat_weight)
            b.coat_roughness = float(mat_ir.coat_roughness)
            b.coat_ior = float(mat_ir.coat_ior)
            b.coat_color = tuple(mat_ir.coat_color)
            b.specular_weight = float(mat_ir.specular_weight)
            b.specular_color = tuple(mat_ir.specular_color)
            b.emission_color = tuple(mat_ir.emission_color)
            b.emission_weight = float(mat_ir.emission_weight)
            b.emission_tex_path = mat_ir.emission_tex_path
            b.flip_tangent_u = bool(getattr(mat_ir, "flip_tangent_u", False))
            b.flip_tangent_v = bool(getattr(mat_ir, "flip_tangent_v", False))
            b.uv_translate = tuple(getattr(mat_ir, "uv_translate", (0.0, 0.0)))
            b.uv_rotate = float(getattr(mat_ir, "uv_rotate", 0.0))
            b.uv_scale = tuple(getattr(mat_ir, "uv_scale", (1.0, 1.0)))
            b.enable_orm_texture = bool(getattr(mat_ir, "enable_orm_texture", False))
            b.orm_tex_path = getattr(mat_ir, "orm_tex_path", None)
            b.udim_tiles = batch_udims or None
            b.material_ir = mat_ir
            b._mtlx_ops_cache = None

            now_trans = self._is_batch_translucent(b)
            now_cutout = bool(getattr(b, "alpha_cutout", False))
            now_mtlx = self._is_batch_mtlx_gbuf(b)
            now_tex_sig = (
                b.diffuse_tex_path,
                b.normal_tex_path,
                b.roughness_tex_path,
                b.metallic_tex_path,
                b.opacity_tex_path,
                b.orm_tex_path,
                bool(b.udim_tiles),
            )
            if (
                now_trans != was_trans
                or now_cutout != was_cutout
                or now_mtlx != was_mtlx
                or now_tex_sig != was_tex_sig
            ):
                trans_or_cutout_changed = True

        self._material_resolve_cache = mat_cache
        self._stage_material_resolver = resolver
        self._last_stage = stage
        self._last_time_code = float(time_code)
        self._scene_revision += 1
        self._mat_ssbo_sig = None
        if trans_or_cutout_changed:
            self.invalidate_mega_vbo()
        self.last_mtlx_refresh_ms = (time.perf_counter() - _t0) * 1000.0
        return True

    def refresh_transforms_from_stage(self, stage: Usd.Stage, time_code: float = 0.0) -> bool:
        """Fast-path for transform-only edits: updates matrices/AABBs in place without rebuilding meshes or Mega-VBO."""
        if not stage or (not self.batches and not self.light_batches and not self.draw_mode_wire_batches):
            return False
        if getattr(self, "_has_animated_instancers", False):
            return False

        tc = Usd.TimeCode(time_code)
        xform_cache = UsdGeom.XformCache(tc)
        mat_cache: Dict[str, Optional[np.ndarray]] = {}
        if self.use_cpp_usd_extract and cpp_has_openusd() and _NATIVE is not None:
            unique_paths: List[str] = []
            seen_u: Set[str] = set()
            for b in self.batches:
                if b.instancer_path is not None:
                    continue
                pp = b.skel_path or b.prim_path
                if pp not in seen_u:
                    seen_u.add(pp)
                    unique_paths.append(pp)
            for lb in self.light_batches:
                if lb.prim_path not in seen_u:
                    seen_u.add(lb.prim_path)
                    unique_paths.append(lb.prim_path)
            for sl in self.scene_lights:
                if sl.prim_path not in seen_u:
                    seen_u.add(sl.prim_path)
                    unique_paths.append(sl.prim_path)
            for dw in self.draw_mode_wire_batches:
                if dw.prim_path not in seen_u:
                    seen_u.add(dw.prim_path)
                    unique_paths.append(dw.prim_path)
            if unique_paths:
                try:
                    tc_cpp = float("nan") if tc.IsDefault() else float(tc.GetValue())
                    with openusd_stage_cache_id(stage) as stage_id:
                        valid_u8, mats_f64 = _NATIVE.usd_extract_xforms(int(stage_id), unique_paths, tc_cpp)
                    for i, pp in enumerate(unique_paths):
                        if valid_u8[i]:
                            mat_cache[pp] = np.ascontiguousarray(mats_f64[i], dtype=np.float32)
                except Exception:
                    mat_cache.clear()
        any_changed = False

        for idx, b in enumerate(self.batches):
            if b.instancer_path is not None:
                continue
            p_path = b.skel_path or b.prim_path
            if p_path not in mat_cache:
                prim = stage.GetPrimAtPath(Sdf.Path(p_path))
                if not prim.IsValid() or not prim.IsActive():
                    return False
                mat_cache[p_path] = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float32)

            mat = mat_cache[p_path]
            if b.transform_matrix is not None and np.allclose(b.transform_matrix, mat, atol=1e-6):
                continue

            any_changed = True
            b.transform_matrix = mat
            b.normal_matrix = compute_normal_matrix(mat)
            b._model_f32 = np.ascontiguousarray(mat, dtype=np.float32).ravel()
            b._norm_f32 = np.ascontiguousarray(b.normal_matrix, dtype=np.float32).ravel()
            b.world_bbox_min, b.world_bbox_max = self.compute_world_aabb(
                b.local_bbox_min, b.local_bbox_max, mat
            )
            if self._bbox_mins is not None and idx < len(self._bbox_mins):
                self._bbox_mins[idx] = (float(b.world_bbox_min[0]), float(b.world_bbox_min[1]), float(b.world_bbox_min[2]))
                self._bbox_maxs[idx] = (float(b.world_bbox_max[0]), float(b.world_bbox_max[1]), float(b.world_bbox_max[2]))
            if idx in self._mega_batch_set:
                self._mega_excluded.add(idx)

        for lb in self.light_batches:
            prim = stage.GetPrimAtPath(Sdf.Path(lb.prim_path))
            if not prim.IsValid() or not prim.IsActive():
                return False
            mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float32)
            if lb.transform_matrix is None or not np.allclose(lb.transform_matrix, mat, atol=1e-6):
                any_changed = True
            lb.transform_matrix = mat
            lb.world_pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
            if lb.light_type == "Skeleton":
                if self.show_skeletons:
                    skel_wire = self._skel_evaluator.build_skeleton_wireframe(prim, tc)
                    if skel_wire is not None:
                        lb.wire_lines = skel_wire
                        any_changed = True
            if lb.light_type.lower() == "domelight":
                self.set_dome_rotation_matrix_from_world(mat)

        for sl in self.scene_lights:
            prim = stage.GetPrimAtPath(Sdf.Path(sl.prim_path))
            if prim.IsValid():
                mat, pos, right_vec, up_vec, dir_vec, size, radius, treat_pt, treat_line = self._extract_lux_world_xform_and_dims(
                    prim, tc, xform_cache, int(sl.light_type)
                )
                self.set_prim_transform_matrix_exact(sl.prim_path, mat)
                dims_changed = (
                    abs(float(sl.radius) - float(radius)) > 1e-6
                    or sl.size != size
                    or bool(getattr(sl, "treat_as_point", False)) != bool(treat_pt)
                    or bool(getattr(sl, "treat_as_line", False)) != bool(treat_line)
                )
                if sl.position != pos or dims_changed or sl.direction != dir_vec:
                    any_changed = True
                sl.position = pos
                sl.direction = dir_vec
                sl.right = right_vec
                sl.up = up_vec
                sl.size = size
                sl.radius = radius
                sl.treat_as_point = treat_pt
                sl.treat_as_line = treat_line
                if dims_changed:
                    for lb in self.light_batches:
                        if lb.prim_path == sl.prim_path:
                            r_loc = float(self._read_lux_attr(prim, tc, "radius", 0.1 if int(sl.light_type) == 4 else 0.5) or 0.5)
                            w_loc = float(self._read_lux_attr(prim, tc, "width", 1.0) or 1.0)
                            h_loc = float(self._read_lux_attr(prim, tc, "height", 1.0) or 1.0)
                            l_loc = float(self._read_lux_attr(prim, tc, "length", 1.0) or 1.0)
                            new_wire = LightVisualizer.build_for_light_type(
                                lb.light_type,
                                radius=r_loc,
                                width=w_loc,
                                height=h_loc,
                                length=l_loc,
                                treat_as_point=treat_pt,
                                treat_as_line=treat_line,
                            )
                            if new_wire is not None:
                                lb.wire_lines = new_wire
                                self._light_overlay_cache_sig = None
                                self._light_pick_cache_sig = None
                try:
                    is_norm = bool(self._read_lux_attr(prim, tc, "normalize", sl.is_normalized))
                    mpu = float(getattr(self, "stage_meters_per_unit", 1.0))
                    sl.is_normalized = is_norm
                    sl.raw_area_scale = self._compute_lux_raw_area_scale(
                        int(sl.light_type), size, is_norm, mpu, treat_pt, treat_line
                    )
                    i_val = float(self._read_lux_attr(prim, tc, "intensity", 1.0) or 1.0)
                    e_val = float(self._read_lux_attr(prim, tc, "exposure", 0.0) or 0.0)
                    new_intens = (i_val * (2.0 ** e_val)) * sl.raw_area_scale
                    if abs(new_intens - float(sl.intensity)) > 1e-6:
                        sl.intensity = new_intens
                        any_changed = True
                    cv = self._read_lux_attr(prim, tc, "color", (1.0, 1.0, 1.0))
                    if cv is not None:
                        ct_tint = (1.0, 1.0, 1.0)
                        if bool(self._read_lux_attr(prim, tc, "enableColorTemperature", False)):
                            ct_val = float(self._read_lux_attr(prim, tc, "colorTemperature", 6500.0) or 6500.0)
                            bb = UsdLux.BlackbodyTemperatureAsRgb(ct_val)
                            ct_tint = (float(bb[0]), float(bb[1]), float(bb[2]))
                        sl.color_temp_tint = ct_tint
                        new_col = (float(cv[0]) * ct_tint[0], float(cv[1]) * ct_tint[1], float(cv[2]) * ct_tint[2])
                        if new_col != sl.color:
                            sl.color = new_col
                            any_changed = True
                except Exception as _exc:
                    _LOGGER.debug("Light refresh failed on %s: %s", prim.GetPath(), _exc)

        for dw in self.draw_mode_wire_batches:
            prim = stage.GetPrimAtPath(Sdf.Path(dw.prim_path))
            if not prim.IsValid() or not prim.IsActive():
                return False
            mat = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float32)
            if dw.transform_matrix is None or not np.allclose(dw.transform_matrix, mat, atol=1e-6):
                any_changed = True
            dw.transform_matrix = mat
            dw.world_bbox_min, dw.world_bbox_max = self.compute_world_aabb(
                dw.local_bbox_min, dw.local_bbox_max, mat
            )

        if any_changed:
            self._xform_revision = getattr(self, "_xform_revision", 0) + 1
            self.invalidate_shadow_cache()

        if len(self._mega_excluded) > 16:
            self.invalidate_mega_vbo()

        return True

    def invalidate_inst_mega_buckets(self):
        """Queues old instanced MultiDrawIndirect VAOs/VBOs for GL deletion and frees packed culler SSBOs."""
        vaos = []
        vbos = []
        for pack in self._inst_mega_buckets.values():
            for vn in ("vao_smooth", "vao_flat"):
                v = int(pack.get(vn, 0) or 0)
                if v:
                    vaos.append(v)
            vbos.extend(int(b) for b in (pack.get("vbos") or ()) if b)
        if vaos or vbos:
            self._pending_mega_deletes.append((vaos, vbos))
        self._inst_mega_buckets.clear()
        self._inst_mega_sig = None
        self._inst_mega_member_batches.clear()
        self._inst_mega_member_sgs.clear()
        self._gl_culler.clear_packed()

    def invalidate_mega_vbo(self):
        """Queues old Mega-VBO/VAO handles for GL deletion and forces re-bake on next render."""
        self.invalidate_inst_mega_buckets()
        vaos = [
            v for v in (
                self._mega_vao_smooth,
                self._mega_vao_flat,
                self._mega_wire_vao,
                self._mega_points_vao,
                self._bbox_vao,
            )
            if v
        ]
        vbos = list(self._mega_vbos)
        if self._mega_wire_vbo:
            vbos.append(self._mega_wire_vbo)
        if self._mega_points_vbo:
            vbos.append(self._mega_points_vbo)
        if self._bbox_vbo:
            vbos.append(self._bbox_vbo)
        if vaos or vbos:
            self._pending_mega_deletes.append((vaos, vbos))
        self._mega_built = False
        self._mega_vao_smooth = 0
        self._mega_vao_flat = 0
        self._mega_vbos.clear()
        self._mega_groups.clear()
        self._mega_all_indices = np.empty((0,), dtype=np.int32)
        self._mega_all_firsts = np.empty((0,), dtype=np.int32)
        self._mega_all_counts = np.empty((0,), dtype=np.int32)
        self._mega_tex_opaque_buckets.clear()
        self._mega_tex_cutout_buckets.clear()
        self._mega_opaque_set.clear()
        self._mega_cutout_set.clear()
        self._mega_batch_set.clear()
        self._mega_excluded.clear()
        self._mega_wire_built = False
        self._mega_wire_vao = 0
        self._mega_wire_vbo = 0
        self._mega_wire_batch_set.clear()
        self._mega_wire_ranges.clear()
        self._mega_points_built = False
        self._mega_points_vao = 0
        self._mega_points_vbo = 0
        self._mega_points_batch_set.clear()
        self._mega_points_ranges.clear()
        self._bbox_vao = 0
        self._bbox_vbo = 0

    def set_prim_transform_matrix_exact(self, prim_path: str, matrix: np.ndarray):
        """Sets 4x4 world transform matrix on target prim or light batch without overwriting children."""
        self._xform_revision = getattr(self, "_xform_revision", 0) + 1
        self.invalidate_shadow_cache()
        mat = np.array(matrix, dtype=np.float32)
        pos = Gf.Vec3d(float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))

        # 1. Update geometry batches
        for idx in self._batch_index_by_path.get(prim_path, ()):
            if idx >= len(self.batches):
                continue
            b = self.batches[idx]
            b.transform_matrix = mat
            b.normal_matrix = compute_normal_matrix(mat)
            b._model_f32 = np.ascontiguousarray(mat, dtype=np.float32).ravel()
            b._norm_f32 = np.ascontiguousarray(b.normal_matrix, dtype=np.float32).ravel()
            b.world_bbox_min, b.world_bbox_max = self.compute_world_aabb(
                b.local_bbox_min, b.local_bbox_max, mat
            )
            if self._bbox_mins is not None and idx < len(self._bbox_mins):
                self._bbox_mins[idx] = (float(b.world_bbox_min[0]), float(b.world_bbox_min[1]), float(b.world_bbox_min[2]))
                self._bbox_maxs[idx] = (float(b.world_bbox_max[0]), float(b.world_bbox_max[1]), float(b.world_bbox_max[2]))
            if idx in self._mega_batch_set:
                self._mega_excluded.add(idx)

        # 2. Update light wireframe batches
        for lb in self.light_batches:
            if lb.prim_path == prim_path:
                lb.transform_matrix = mat
                lb.world_pos = pos
                if lb.light_type.lower() == "domelight":
                    self.set_dome_rotation_matrix_from_world(mat)

        # 3. Update scene lights for real-time PBR shading at 60 FPS
        for sl in self.scene_lights:
            if sl.prim_path == prim_path:
                sl.position = (float(mat[3, 0]), float(mat[3, 1]), float(mat[3, 2]))
                dv = (-float(mat[2, 0]), -float(mat[2, 1]), -float(mat[2, 2]))
                l_norm = math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
                if l_norm > 1e-6:
                    sl.direction = (dv[0] / l_norm, dv[1] / l_norm, dv[2] / l_norm)
                rv = (float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2]))
                r_norm = math.sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
                if r_norm > 1e-6:
                    sl.right = (rv[0] / r_norm, rv[1] / r_norm, rv[2] / r_norm)
                uv = (float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2]))
                u_norm = math.sqrt(uv[0] * uv[0] + uv[1] * uv[1] + uv[2] * uv[2])
                if u_norm > 1e-6:
                    sl.up = (uv[0] / u_norm, uv[1] / u_norm, uv[2] / u_norm)

    def set_prim_transform_matrix(self, prim_path: str, matrix: np.ndarray):
        """Sets 4x4 world transform matrix on target prim or light batch."""
        self.set_prim_transform_matrix_exact(prim_path, matrix)

    def update_prim_xform(self, prim_path: str, pos: Gf.Vec3d, rot: Gf.Vec3d, scale: Gf.Vec3d):
        """Instantaneously updates transform matrix of light or mesh batch for 60 FPS interactive manipulation."""
        rot_gf = (
            Gf.Rotation(Gf.Vec3d.XAxis(), float(rot[0]))
            * Gf.Rotation(Gf.Vec3d.YAxis(), float(rot[1]))
            * Gf.Rotation(Gf.Vec3d.ZAxis(), float(rot[2]))
        )
        m4 = Gf.Matrix4d()
        m4.SetTransform(rot_gf, scale, pos)
        mat = np.array(m4, dtype=np.float32)

        self.set_prim_transform_matrix(prim_path, mat)
        for lb in self.light_batches:
            if lb.prim_path == prim_path and lb.light_type.lower() == "domelight":
                self.set_dome_rotation_euler((float(rot[0]), float(rot[1]), float(rot[2])))
