"""Lightweight Hydra-style SceneIndex and PrototypePool for USD instancing without per-instance batch duplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple
import numpy as np
from pxr import Gf

from usd_composer.renderer.geometry import RenderPrimBatch
from usd_composer.renderer.math_culling import compute_normal_matrix


def compute_world_aabb_for_matrices(
    local_min: Gf.Vec3d,
    local_max: Gf.Vec3d,
    matrices: np.ndarray,
) -> Tuple[Gf.Vec3d, Gf.Vec3d]:
    """Computes the combined world-space AABB across (N, 4, 4) row-vector transform matrices."""
    lx0, ly0, lz0 = float(local_min[0]), float(local_min[1]), float(local_min[2])
    lx1, ly1, lz1 = float(local_max[0]), float(local_max[1]), float(local_max[2])
    cx = 0.5 * (lx0 + lx1)
    cy = 0.5 * (ly0 + ly1)
    cz = 0.5 * (lz0 + lz1)
    ex = 0.5 * (lx1 - lx0)
    ey = 0.5 * (ly1 - ly0)
    ez = 0.5 * (lz1 - lz0)

    mats = np.asarray(matrices, dtype=np.float32).reshape(-1, 4, 4)
    if len(mats) == 0:
        return local_min, local_max

    m33 = mats[:, :3, :3]  # (N, 3, 3)
    tr = mats[:, 3, :3]    # (N, 3)
    c_loc = np.array([cx, cy, cz], dtype=np.float32)
    e_loc = np.array([ex, ey, ez], dtype=np.float32)
    wc = np.einsum("k,nkj->nj", c_loc, m33) + tr
    we = np.einsum("k,nkj->nj", e_loc, np.abs(m33))

    w_min = np.min(wc - we, axis=0)
    w_max = np.max(wc + we, axis=0)
    return (
        Gf.Vec3d(float(w_min[0]), float(w_min[1]), float(w_min[2])),
        Gf.Vec3d(float(w_max[0]), float(w_max[1]), float(w_max[2])),
    )


def clone_batch_as_instance_group(
    tmpl: RenderPrimBatch,
    prim_path: str,
    matrices: np.ndarray,
    purpose: str,
    instancer_path: Optional[str] = None,
    prototype_path: Optional[str] = None,
    instance_prim_paths: Optional[List[str]] = None,
) -> RenderPrimBatch:
    """Wraps a shared prototype RenderPrimBatch and (N, 4, 4) matrices into one instanced batch."""
    mats_f32 = np.ascontiguousarray(matrices, dtype=np.float32).reshape(-1, 4, 4)
    rep_mat = mats_f32[0]
    norm_mat = compute_normal_matrix(rep_mat)
    w_min, w_max = compute_world_aabb_for_matrices(
        tmpl.local_bbox_min, tmpl.local_bbox_max, mats_f32
    )
    n_inst = len(mats_f32)
    return RenderPrimBatch(
        prim_path=prim_path,
        transform_matrix=rep_mat,
        world_bbox_min=w_min,
        world_bbox_max=w_max,
        local_bbox_min=tmpl.local_bbox_min,
        local_bbox_max=tmpl.local_bbox_max,
        vertices=tmpl.vertices,
        smooth_normals=tmpl.smooth_normals,
        flat_normals=tmpl.flat_normals,
        uvs=tmpl.uvs,
        tangents=tmpl.tangents,
        colors=tmpl.colors,
        wire_vertices=tmpl.wire_vertices,
        base_color=tmpl.base_color,
        roughness=tmpl.roughness,
        metallic=tmpl.metallic,
        diffuse_tex_path=tmpl.diffuse_tex_path,
        normal_tex_path=tmpl.normal_tex_path,
        roughness_tex_path=tmpl.roughness_tex_path,
        metallic_tex_path=tmpl.metallic_tex_path,
        opacity_tex_path=getattr(tmpl, "opacity_tex_path", None),
        alpha_cutout=getattr(tmpl, "alpha_cutout", False),
        vertex_count=tmpl.vertex_count,
        face_count=tmpl.face_count,
        purpose=purpose,
        diffuse_is_srgb=tmpl.diffuse_is_srgb,
        diffuse_colorspace=tmpl.diffuse_colorspace,
        normal_matrix=norm_mat,
        gpu_buffers=tmpl.gpu_buffers,
        geom_key=tmpl.geom_key,
        double_sided=tmpl.double_sided,
        is_cw=tmpl.is_cw,
        _model_f32=np.ascontiguousarray(rep_mat, dtype=np.float32).ravel(),
        _norm_f32=np.ascontiguousarray(norm_mat, dtype=np.float32).ravel(),
        instancer_path=instancer_path,
        prototype_path=prototype_path or tmpl.prim_path,
        opacity=getattr(tmpl, "opacity", 1.0),
        ior=getattr(tmpl, "ior", 1.5),
        transmission=getattr(tmpl, "transmission", 0.0),
        transmission_color=getattr(tmpl, "transmission_color", (1.0, 1.0, 1.0)),
        transmission_depth=getattr(tmpl, "transmission_depth", 0.0),
        thin_walled=getattr(tmpl, "thin_walled", False),
        subsurface=getattr(tmpl, "subsurface", 0.0),
        subsurface_color=getattr(tmpl, "subsurface_color", (0.8, 0.8, 0.8)),
        subsurface_radius=getattr(tmpl, "subsurface_radius", (1.0, 0.35, 0.2)),
        subsurface_anisotropy=getattr(tmpl, "subsurface_anisotropy", 0.0),
        coat_weight=getattr(tmpl, "coat_weight", 0.0),
        coat_roughness=getattr(tmpl, "coat_roughness", 0.1),
        coat_ior=getattr(tmpl, "coat_ior", 1.5),
        coat_color=getattr(tmpl, "coat_color", (1.0, 1.0, 1.0)),
        specular_weight=getattr(tmpl, "specular_weight", 1.0),
        specular_color=getattr(tmpl, "specular_color", (1.0, 1.0, 1.0)),
        emission_color=getattr(tmpl, "emission_color", (0.0, 0.0, 0.0)),
        emission_weight=getattr(tmpl, "emission_weight", 0.0),
        emission_tex_path=getattr(tmpl, "emission_tex_path", None),
        normal_scale=getattr(tmpl, "normal_scale", 1.0),
        base_remap=getattr(tmpl, "base_remap", (0.0, 1.0, 0.0, 1.0)),
        base_gamma=getattr(tmpl, "base_gamma", 1.0),
        rough_remap=getattr(tmpl, "rough_remap", (0.0, 1.0, 0.0, 1.0)),
        rough_gamma=getattr(tmpl, "rough_gamma", 1.0),
        rough_gamma_encode=getattr(tmpl, "rough_gamma_encode", False),
        rough_is_srgb=getattr(tmpl, "rough_is_srgb", False),
        flip_tangent_u=getattr(tmpl, "flip_tangent_u", False),
        flip_tangent_v=getattr(tmpl, "flip_tangent_v", False),
        uv_translate=getattr(tmpl, "uv_translate", (0.0, 0.0)),
        uv_rotate=getattr(tmpl, "uv_rotate", 0.0),
        uv_scale=getattr(tmpl, "uv_scale", (1.0, 1.0)),
        enable_orm_texture=getattr(tmpl, "enable_orm_texture", False),
        orm_tex_path=getattr(tmpl, "orm_tex_path", None),
        udim_tiles=dict(tmpl.udim_tiles) if getattr(tmpl, "udim_tiles", None) else None,
        material_ir=getattr(tmpl, "material_ir", None),
        tangent_signs=getattr(tmpl, "tangent_signs", None),
        instance_matrices=mats_f32 if n_inst > 1 else None,
        instance_prim_paths=instance_prim_paths if (instance_prim_paths and n_inst > 1) else None,
        uvs1=getattr(tmpl, "uvs1", None),
        proto_key=getattr(tmpl, "proto_key", None),
        lod_applied=getattr(tmpl, "lod_applied", False),
    )


@dataclass
class PrototypeEntry:
    proto_key: str
    templates: List[Tuple[RenderPrimBatch, np.ndarray]] = field(default_factory=list)


class SceneIndex:
    """Stores extracted USD prototypes once and merges native/point instances into InstanceGroups."""

    def __init__(self):
        self.prototypes: Dict[str, PrototypeEntry] = {}
        self.native_instances: Dict[Tuple[str, str, str, FrozenSet[str]], List[Tuple[str, np.ndarray]]] = {}

    def clear(self):
        self.prototypes.clear()
        self.native_instances.clear()

    def has_prototype(self, proto_key: str) -> bool:
        return proto_key in self.prototypes

    def register_prototype(self, proto_key: str, templates: List[Tuple[RenderPrimBatch, np.ndarray]]):
        self.prototypes[proto_key] = PrototypeEntry(proto_key=proto_key, templates=templates)

    def add_native_instance(
        self,
        proto_key: str,
        purpose: str,
        mat_override_key: str,
        inst_prim_path: str,
        world_mat: np.ndarray,
        hidden_purposes: FrozenSet[str] = frozenset(),
    ):
        key = (proto_key, purpose, mat_override_key, frozenset(hidden_purposes))
        self.native_instances.setdefault(key, []).append(
            (inst_prim_path, np.asarray(world_mat, dtype=np.float32).reshape(4, 4))
        )

    def build_native_instance_batches(self) -> List[RenderPrimBatch]:
        out: List[RenderPrimBatch] = []
        for (proto_key, outer_purpose, _, hidden_purposes), entries in self.native_instances.items():
            proto = self.prototypes.get(proto_key)
            if proto is None or not proto.templates or not entries:
                continue
            inst_paths = [e[0] for e in entries]
            inst_mats = np.stack([e[1] for e in entries], axis=0)  # (N, 4, 4)
            for tmpl, rel_mat in proto.templates:
                sub_purpose = getattr(tmpl, "purpose", "default") or "default"
                eff_purpose = outer_purpose if (outer_purpose and outer_purpose != "default") else sub_purpose
                if eff_purpose in hidden_purposes:
                    continue
                rel_f32 = np.asarray(rel_mat, dtype=np.float32).reshape(4, 4)
                world_mats = np.matmul(rel_f32[None, :, :], inst_mats)
                rep_path = inst_paths[0]
                out.append(
                    clone_batch_as_instance_group(
                        tmpl=tmpl,
                        prim_path=rep_path,
                        matrices=world_mats,
                        purpose=eff_purpose,
                        instancer_path=None,
                        prototype_path=tmpl.prim_path,
                        instance_prim_paths=inst_paths,
                    )
                )
        return out
