"""UsdSkel evaluation (LBS/DualQuaternion skinning, BlendShapes, T-pose mute, Skeleton wireframe)."""

from __future__ import annotations
import logging
from typing import Callable, Dict, Optional, Set, Tuple
import numpy as np
from pxr import Gf, Usd, UsdSkel, Vt

_LOGGER = logging.getLogger(__name__)


class SkelEvaluator:
    """Wraps UsdSkel.Cache to evaluate skinned meshes, BlendShapes, and skeleton wireframes."""

    def __init__(self, is_muted_fn: Optional[Callable[[Optional[str]], bool]] = None):
        self.skel_cache = UsdSkel.Cache()
        self._populated_roots: Set[str] = set()
        self._blendshape_cache: Dict[str, Tuple] = {}
        self._frame_skel_cache: Dict[Tuple[str, float, bool], Tuple] = {}
        self._prim_skel_cache: Dict[str, Tuple] = {}
        self._is_muted_fn = is_muted_fn

    def set_is_muted_fn(self, fn: Optional[Callable[[Optional[str]], bool]]) -> None:
        self._is_muted_fn = fn

    def clear(self):
        self.skel_cache.Clear()
        self._populated_roots.clear()
        self._blendshape_cache.clear()
        self._frame_skel_cache.clear()
        self._prim_skel_cache.clear()

    def ensure_root_populated(self, prim: Usd.Prim) -> bool:
        if not prim or not prim.IsValid():
            return False
        p_str = prim.GetPath().pathString
        if any(p_str.startswith(r + "/") or p_str == r for r in self._populated_roots):
            return True
        if not prim.HasAPI(UsdSkel.BindingAPI) and not self._populated_roots:
            # Fast gate: check if any ancestor is a SkelRoot only if BindingAPI or SkelRoot exists
            cur = prim.GetParent()
            while cur and cur.IsValid() and not cur.IsPseudoRoot():
                if cur.IsA(UsdSkel.Root):
                    r_path = cur.GetPath().pathString
                    self._populated_roots.add(r_path)
                    try:
                        self.skel_cache.Populate(UsdSkel.Root(cur), Usd.TraverseInstanceProxies())
                    except Exception as _exc:
                        _LOGGER.warning("UsdSkel.Cache.Populate failed on %s: %s", r_path, _exc)
                    return True
                cur = cur.GetParent()
            return False
        cur = prim
        while cur and cur.IsValid() and not cur.IsPseudoRoot():
            if cur.IsA(UsdSkel.Root):
                r_path = cur.GetPath().pathString
                if r_path not in self._populated_roots:
                    self._populated_roots.add(r_path)
                    try:
                        self.skel_cache.Populate(UsdSkel.Root(cur), Usd.TraverseInstanceProxies())
                    except Exception as _exc:
                        _LOGGER.warning("UsdSkel.Cache.Populate failed on %s: %s", r_path, _exc)
                return True
            cur = cur.GetParent()
        return False

    def is_skinned_mesh(self, prim: Usd.Prim) -> bool:
        if not prim or not prim.IsValid():
            return False
        p_str = prim.GetPath().pathString
        if p_str in self._prim_skel_cache:
            return bool(self._prim_skel_cache[p_str])
        if not self.ensure_root_populated(prim):
            self._prim_skel_cache[p_str] = ()
            return False
        try:
            sq = self.skel_cache.GetSkinningQuery(prim)
            if sq and (sq.HasJointInfluences() or sq.GetBlendShapeOrder()):
                return True
        except Exception as _exc:
            _LOGGER.debug("SkinningQuery failed on %s: %s", p_str, _exc)
        self._prim_skel_cache[p_str] = ()
        return False

    def get_inherited_skeleton_prim(self, prim: Usd.Prim) -> Optional[Usd.Prim]:
        if not prim or not prim.IsValid():
            return None
        try:
            skel = UsdSkel.BindingAPI(prim).GetInheritedSkeleton()
            if skel:
                sp = skel.GetPrim()
                if sp and sp.IsValid():
                    return sp
        except Exception as _exc:
            _LOGGER.debug("GetInheritedSkeleton lookup failed on %s: %s", prim.GetPath(), _exc)
        return None

    def _is_anim_muted(self, skel_query: UsdSkel.SkeletonQuery) -> bool:
        if not self._is_muted_fn or not skel_query:
            return False
        try:
            anim_q = skel_query.GetAnimQuery()
            if anim_q:
                anim_prim = anim_q.GetPrim()
                if anim_prim and anim_prim.IsValid():
                    return bool(self._is_muted_fn(anim_prim.GetPath().pathString))
        except Exception as _exc:
            _LOGGER.debug("Animation mute query failed: %s", _exc)
        return False

    def _get_frame_skel_data(
        self,
        skel_prim: Usd.Prim,
        skel_query: UsdSkel.SkeletonQuery,
        tc: Usd.TimeCode,
        anim_muted: bool,
    ) -> Tuple[Optional[Vt.Matrix4dArray], Optional[Vt.FloatArray]]:
        tc_val = float(tc.GetValue()) if not tc.IsDefault() else -999999.0
        key = (skel_prim.GetPath().pathString, tc_val, anim_muted)
        cached = self._frame_skel_cache.get(key)
        if cached is not None:
            return cached
        if len(self._frame_skel_cache) > 8:
            self._frame_skel_cache.clear()
        if anim_muted:
            num_joints = skel_query.GetTopology().GetNumJoints()
            xforms = Vt.Matrix4dArray([Gf.Matrix4d(1.0)] * num_joints)
            anim_weights = None
        else:
            xforms = skel_query.ComputeSkinningTransforms(tc)
            anim_q = skel_query.GetAnimQuery()
            anim_weights = anim_q.ComputeBlendShapeWeights(tc) if anim_q else None
        self._frame_skel_cache[key] = (xforms, anim_weights)
        return xforms, anim_weights

    def _apply_blendshapes(
        self,
        prim: Usd.Prim,
        sq: UsdSkel.SkinningQuery,
        anim_weights: Optional[Vt.FloatArray],
        pts_out: Vt.Vec3fArray,
    ) -> None:
        if not anim_weights:
            return
        try:
            mapper = sq.GetBlendShapeMapper()
            mesh_weights = mapper.Remap(anim_weights) if mapper else anim_weights
            if not mesh_weights:
                return

            p_str = prim.GetPath().pathString
            cached = self._blendshape_cache.get(p_str)
            if cached is None:
                bq = UsdSkel.BlendShapeQuery(UsdSkel.BindingAPI(prim))
                if not bq or bq.GetNumBlendShapes() == 0:
                    self._blendshape_cache[p_str] = ()
                    return
                pt_indices = bq.ComputeBlendShapePointIndices()
                sub_offsets = bq.ComputeSubShapePointOffsets()
                cached = (bq, pt_indices, sub_offsets)
                self._blendshape_cache[p_str] = cached
            if not cached:
                return
            bq, pt_indices, sub_offsets = cached
            sub_w, bs_idx, sub_idx = bq.ComputeSubShapeWeights(mesh_weights)
            bq.ComputeDeformedPoints(sub_w, bs_idx, sub_idx, pt_indices, sub_offsets, pts_out)
        except Exception as _exc:
            _LOGGER.warning("BlendShape deformation failed on %s: %s", prim.GetPath(), _exc)

    def compute_skinned_points(
        self,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        raw_pts: Vt.Vec3fArray,
    ) -> Optional[Vt.Vec3fArray]:
        if not prim or not prim.IsValid() or raw_pts is None:
            return None
        p_str = prim.GetPath().pathString
        cached_info = self._prim_skel_cache.get(p_str)
        if cached_info == ():
            return None
        try:
            if cached_info is None:
                if not self.ensure_root_populated(prim):
                    self._prim_skel_cache[p_str] = ()
                    return None
                sq = self.skel_cache.GetSkinningQuery(prim)
                if not sq:
                    self._prim_skel_cache[p_str] = ()
                    return None
                has_joints = bool(sq.HasJointInfluences())
                has_bs = bool(sq.GetBlendShapeOrder())
                if not has_joints and not has_bs:
                    self._prim_skel_cache[p_str] = ()
                    return None
                skel_prim = self.get_inherited_skeleton_prim(prim)
                if not skel_prim:
                    return None
                skel_query = self.skel_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                if not skel_query:
                    return None
                cached_info = (sq, skel_prim, skel_query, has_joints, has_bs)
                self._prim_skel_cache[p_str] = cached_info
            else:
                sq, skel_prim, skel_query, has_joints, has_bs = cached_info

            pts_out = Vt.Vec3fArray(raw_pts)
            anim_muted = self._is_anim_muted(skel_query)
            xforms, anim_weights = self._get_frame_skel_data(skel_prim, skel_query, tc, anim_muted)

            if has_bs and not anim_muted:
                self._apply_blendshapes(prim, sq, anim_weights, pts_out)

            if has_joints:
                if not xforms:
                    return None
                if not sq.ComputeSkinnedPoints(xforms, pts_out, tc):
                    return None
            return pts_out
        except Exception:
            return None

    def build_skeleton_wireframe(
        self,
        skel_prim: Usd.Prim,
        tc: Usd.TimeCode,
        joint_marker_size: float = 0.08,
    ) -> Optional[np.ndarray]:
        if not skel_prim or not skel_prim.IsValid():
            return None
        self.ensure_root_populated(skel_prim)
        try:
            skel_query = self.skel_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
            if not skel_query:
                return None
            topology = skel_query.GetTopology()
            if self._is_anim_muted(skel_query):
                joint_xforms = skel_query.GetJointWorldBindTransforms()
                skel_world_inv = skel_prim.GetAttribute("xformOpOrder")
                # Use bind transforms in skeleton space if available via rest transforms
                joint_xforms = UsdSkel.Skeleton(skel_prim).GetBindTransformsAttr().Get(tc) or skel_query.ComputeJointSkelTransforms(tc)
            else:
                joint_xforms = skel_query.ComputeJointSkelTransforms(tc)
            if not joint_xforms:
                return None

            positions = np.array(
                [[float(m[3][0]), float(m[3][1]), float(m[3][2])] for m in joint_xforms],
                dtype=np.float32,
            )
            lines = []
            num_joints = len(positions)
            for i in range(num_joints):
                p_idx = topology.GetParent(i)
                if 0 <= p_idx < num_joints:
                    lines.append(positions[p_idx])
                    lines.append(positions[i])
                p = positions[i]
                s = joint_marker_size
                lines.extend([
                    [p[0] - s, p[1], p[2]], [p[0] + s, p[1], p[2]],
                    [p[0], p[1] - s, p[2]], [p[0], p[1] + s, p[2]],
                    [p[0], p[1], p[2] - s], [p[0], p[1], p[2] + s],
                ])
            if not lines:
                return None
            return np.asarray(lines, dtype=np.float32)
        except Exception:
            return None
