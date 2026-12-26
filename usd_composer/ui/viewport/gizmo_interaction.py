"""Viewport gizmo transform, interactive USD xform sync, ray picking, and marquee selection."""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from pxr import Usd, UsdGeom, Sdf, Gf, UsdLux
from PySide6.QtCore import Qt, QPoint, QPointF, QRect, QRectF

from usd_composer.core.xform_utils import build_houdini_transform_matrix
from usd_composer.ui.viewport.gizmo import CoordSpace
from usd_composer.ui.viewport.selection import resolve_selection_by_kind


class GizmoInteractionMixin:
    """Mixin providing 3D gizmo manipulation, picking, and interactive transform updates."""

    def _get_pick_ray(self, click_pos: QPoint) -> Tuple[Gf.Vec3d, Gf.Vec3d]:
        w, h = max(self.width(), 1), max(self.height(), 1)
        nx = (2.0 * click_pos.x()) / float(w) - 1.0
        ny = 1.0 - (2.0 * click_pos.y()) / float(h)
        aspect = float(w) / float(h)
        frustum = self.camera.build_frustum(aspect)
        frustum.SetPositionAndRotationFromMatrix(self.camera.get_view_matrix().GetInverse())
        ray = frustum.ComputePickRay(Gf.Vec2d(nx, ny))
        return ray.startPoint, ray.direction

    def _compute_prim_pivot_world_position(self, prim: Usd.Prim, world_mat: Gf.Matrix4d) -> Optional[Gf.Vec3d]:
        """Calculates the world-space coordinate of the pivot if authored on prim or active node."""
        if not prim or not prim.IsValid():
            return None
        pivot_val = None
        # 1. Try active TransformNode from main window
        try:
            win = self.window()
            if hasattr(win, "_find_node_for_prim_path"):
                active_node = win._find_node_for_prim_path(prim.GetPath().pathString)
                if active_node and hasattr(active_node, "get_gizmo_pivot_and_op"):
                    p, _op = active_node.get_gizmo_pivot_and_op()
                    if p and any(abs(float(v)) > 1e-6 for v in p):
                        pivot_val = (float(p[0]), float(p[1]), float(p[2]))
        except Exception:
            pass

        # 2. Try XformCommonAPI on prim if not found on node
        if pivot_val is None and prim.IsA(UsdGeom.Xformable):
            try:
                x_api = UsdGeom.XformCommonAPI(prim)
                _t, _r, _s, p, _ro = x_api.GetXformVectors(Usd.TimeCode(self.current_time))
                if p and any(abs(float(v)) > 1e-6 for v in p):
                    pivot_val = (float(p[0]), float(p[1]), float(p[2]))
            except Exception:
                pass

        if pivot_val is None:
            return None

        p_vec = Gf.Vec4d(pivot_val[0], pivot_val[1], pivot_val[2], 1.0)
        p_world_vec = p_vec * world_mat
        return Gf.Vec3d(float(p_world_vec[0]), float(p_world_vec[1]), float(p_world_vec[2]))

    def _init_prim_transform_state(self):
        self._gizmo_drag_start_pos = Gf.Vec3d(0, 0, 0)
        self._gizmo_drag_start_rot = Gf.Vec3d(0, 0, 0)
        self._gizmo_drag_start_scale = Gf.Vec3d(1, 1, 1)
        self._gizmo_drag_start_world_pos = Gf.Vec3d(0, 0, 0)
        self._gizmo_parent_to_world = Gf.Matrix4d(1.0)
        self._gizmo_world_to_parent = Gf.Matrix4d(1.0)

        if not self.stage or not self.selected_prim_path:
            return
        prim = self.stage.GetPrimAtPath(Sdf.Path(self.selected_prim_path))
        if not prim.IsValid():
            return
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            return

        tc = Usd.TimeCode(self.current_time)
        world_mat = xformable.ComputeLocalToWorldTransform(tc)
        world_pos = world_mat.ExtractTranslation()
        self._gizmo_drag_start_world_pos = world_pos
        self._gizmo_drag_start_pos = world_pos

        parent_mat = xformable.ComputeParentToWorldTransform(tc)
        self._gizmo_parent_to_world = parent_mat
        self._gizmo_world_to_parent = parent_mat.GetInverse()

        # Check existing transform ops on prim
        has_tr = False
        has_rot = False
        has_sc = False

        # If a graph node authors this prim, prioritize its exact parameter values to avoid jump
        try:
            win = self.window()
            if hasattr(win, "_find_node_for_prim_path"):
                node = win._find_node_for_prim_path(self.selected_prim_path)
                if node:
                    p_val, r_val, s_val = node.get_transform_values()
                    if p_val is not None:
                        self._gizmo_drag_start_pos = Gf.Vec3d(float(p_val[0]), float(p_val[1]), float(p_val[2]))
                        has_tr = True
                    if r_val is not None:
                        self._gizmo_drag_start_rot = Gf.Vec3d(float(r_val[0]), float(r_val[1]), float(r_val[2]))
                        has_rot = True
                    if s_val is not None:
                        self._gizmo_drag_start_scale = Gf.Vec3d(float(s_val[0]), float(s_val[1]), float(s_val[2]))
                        has_sc = True
        except Exception:
            pass

        if not (has_tr and has_rot and has_sc):
            for op in xformable.GetOrderedXformOps():
                t = op.GetOpType()
                val = op.Get(tc)
                if not has_tr and t == UsdGeom.XformOp.TypeTranslate and val is not None:
                    self._gizmo_drag_start_pos = Gf.Vec3d(val)
                    has_tr = True
                elif not has_rot and t == UsdGeom.XformOp.TypeRotateXYZ and val is not None:
                    self._gizmo_drag_start_rot = Gf.Vec3d(val)
                    has_rot = True
                elif not has_rot and t == UsdGeom.XformOp.TypeRotateY and val is not None:
                    self._gizmo_drag_start_rot = Gf.Vec3d(0.0, float(val), 0.0)
                    has_rot = True
                elif not has_rot and t == UsdGeom.XformOp.TypeRotateX and val is not None:
                    self._gizmo_drag_start_rot = Gf.Vec3d(float(val), 0.0, 0.0)
                    has_rot = True
                elif not has_rot and t == UsdGeom.XformOp.TypeRotateZ and val is not None:
                    self._gizmo_drag_start_rot = Gf.Vec3d(0.0, 0.0, float(val))
                    has_rot = True
                elif not has_sc and t == UsdGeom.XformOp.TypeScale and val is not None:
                    self._gizmo_drag_start_scale = Gf.Vec3d(val)
                    has_sc = True

        if not has_tr:
            xform_api = UsdGeom.XformCommonAPI(prim)
            vecs = xform_api.GetXformVectors(tc) if xform_api else None
            if vecs and vecs[0] is not None:
                self._gizmo_drag_start_pos = Gf.Vec3d(vecs[0])
                if not has_rot:
                    self._gizmo_drag_start_rot = Gf.Vec3d(vecs[1])
                    has_rot = True
                if not has_sc:
                    self._gizmo_drag_start_scale = Gf.Vec3d(vecs[2])
                    has_sc = True

        if not has_rot:
            decomp = world_mat.ExtractRotation().Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
            self._gizmo_drag_start_rot = Gf.Vec3d(decomp[2], decomp[1], decomp[0])

        self._gizmo_current_pos = Gf.Vec3d(self._gizmo_drag_start_pos)
        self._gizmo_current_rot = Gf.Vec3d(self._gizmo_drag_start_rot)
        self._gizmo_current_scale = Gf.Vec3d(self._gizmo_drag_start_scale)
        pivot_world = self._compute_prim_pivot_world_position(prim, world_mat)
        self.gizmo.world_position = pivot_world if pivot_world is not None else Gf.Vec3d(world_pos)
        self.gizmo.set_transform(np.array(world_mat, dtype=np.float32), pivot_world_pos=pivot_world)

    def _compute_dragged_translation(self, axis: str, delta_x: int, delta_y: int) -> Gf.Vec3d:
        p0_world = self._gizmo_drag_start_world_pos
        view_mat = self.camera.get_view_matrix()
        aspect = float(max(1, self.width())) / float(max(1, self.height()))
        proj_mat = self.camera.get_projection_matrix(aspect)

        def to_screen(pt: Gf.Vec3d) -> Gf.Vec2d:
            p_homo = Gf.Vec4d(float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
            pv = p_homo * view_mat * proj_mat
            w = pv[3]
            if abs(w) > 1e-6:
                ndc_x = pv[0] / w
                ndc_y = pv[1] / w
                sx = (ndc_x * 0.5 + 0.5) * float(self.width())
                sy = (1.0 - (ndc_y * 0.5 + 0.5)) * float(self.height())
                return Gf.Vec2d(sx, sy)
            return Gf.Vec2d(0, 0)

        world_delta = Gf.Vec3d(0, 0, 0)

        if axis == "CENTER":
            cam_right = Gf.Vec3d(float(view_mat[0][0]), float(view_mat[1][0]), float(view_mat[2][0])).GetNormalized()
            cam_up = Gf.Vec3d(float(view_mat[0][1]), float(view_mat[1][1]), float(view_mat[2][1])).GetNormalized()
            dist = (self.camera.get_eye_position() - p0_world).GetLength()
            speed = max(0.0015 * float(dist), 0.005)
            world_delta = cam_right * (float(delta_x) * speed) - cam_up * (float(delta_y) * speed)

        elif axis in ("XY", "XZ", "YZ"):
            # Planar translation via ray-plane intersection
            if self.gizmo.coord_space == CoordSpace.LOCAL:
                rot = self.gizmo.world_matrix[:3, :3]
                x_dir = Gf.Vec3d(float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])).GetNormalized()
                y_dir = Gf.Vec3d(float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])).GetNormalized()
                z_dir = Gf.Vec3d(float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])).GetNormalized()
            else:
                x_dir, y_dir, z_dir = Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1)

            if axis == "XY":
                norm_vec, u_dir, v_dir = z_dir, x_dir, y_dir
            elif axis == "XZ":
                norm_vec, u_dir, v_dir = y_dir, x_dir, z_dir
            else:  # YZ
                norm_vec, u_dir, v_dir = x_dir, y_dir, z_dir

            cur_mouse_pt = QPoint(self._gizmo_initial_mouse.x() + delta_x, self._gizmo_initial_mouse.y() + delta_y)
            r_orig, r_dir = self._get_pick_ray(cur_mouse_pt)
            r_start_orig, r_start_dir = self._get_pick_ray(self._gizmo_initial_mouse)

            denom = Gf.Dot(r_dir, norm_vec)
            denom_start = Gf.Dot(r_start_dir, norm_vec)

            if abs(denom) > 1e-4 and abs(denom_start) > 1e-4:
                t = Gf.Dot(p0_world - r_orig, norm_vec) / denom
                t0 = Gf.Dot(p0_world - r_start_orig, norm_vec) / denom_start
                p_hit = r_orig + r_dir * t
                p_hit0 = r_start_orig + r_start_dir * t0
                world_delta = p_hit - p_hit0
            else:
                cam_right = Gf.Vec3d(float(view_mat[0][0]), float(view_mat[1][0]), float(view_mat[2][0])).GetNormalized()
                cam_up = Gf.Vec3d(float(view_mat[0][1]), float(view_mat[1][1]), float(view_mat[2][1])).GetNormalized()
                dist = (self.camera.get_eye_position() - p0_world).GetLength()
                speed = max(0.0015 * float(dist), 0.005)
                screen_delta = cam_right * (float(delta_x) * speed) - cam_up * (float(delta_y) * speed)
                world_delta = u_dir * Gf.Dot(screen_delta, u_dir) + v_dir * Gf.Dot(screen_delta, v_dir)

        else:
            # 1D Axis translation (X, Y, Z)
            axis_map = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
            v3 = axis_map.get(axis, Gf.Vec3d(0, 1, 0))
            if self.gizmo.coord_space == CoordSpace.LOCAL:
                rot_mat = self.gizmo.world_matrix[:3, :3]
                row_idx = 0 if axis == "X" else (1 if axis == "Y" else 2)
                row = rot_mat[row_idx, :]
                v3 = Gf.Vec3d(float(row[0]), float(row[1]), float(row[2])).GetNormalized()

            s0 = to_screen(p0_world)
            s1 = to_screen(p0_world + v3)
            s_dir = s1 - s0
            s_len = s_dir.GetLength()

            if s_len > 2.0:
                s_unit = s_dir / s_len
                mouse_delta = Gf.Vec2d(float(delta_x), float(delta_y))
                proj_dist = Gf.Dot(mouse_delta, s_unit)
                units = proj_dist / s_len
            else:
                units = float(delta_x - delta_y) * 0.02

            world_delta = v3 * units

        # Snapping in world space if enabled
        if self.gizmo.snap_enabled and self.gizmo.snap_translate > 0:
            st = self.gizmo.snap_translate
            world_delta = Gf.Vec3d(
                round(world_delta[0] / st) * st,
                round(world_delta[1] / st) * st,
                round(world_delta[2] / st) * st,
            )

        # Convert world delta into parent coordinate space
        parent_delta = self._gizmo_world_to_parent.TransformDir(world_delta)
        return self._gizmo_drag_start_pos + parent_delta

    def _on_mega_rebake_timeout(self):
        if len(getattr(self.renderer, "_mega_excluded", ())) > 16:
            self.renderer.invalidate_mega_vbo()
            self.update()

    def _propagate_world_transforms_to_renderer(self, target_path: str):
        """Computes true OpenUSD world transforms for target and all descendant batches."""
        if not self.stage:
            return
        tc = Usd.TimeCode(self.current_time)
        prim = self.stage.GetPrimAtPath(Sdf.Path(target_path))
        if prim.IsValid():
            xf = UsdGeom.Xformable(prim)
            if xf:
                world_mat = np.array(xf.ComputeLocalToWorldTransform(tc), dtype=np.float32)
                self.renderer.set_prim_transform_matrix_exact(target_path, world_mat)
                if prim.IsA(UsdLux.DomeLight):
                    self.renderer.set_dome_rotation_matrix_from_world(world_mat)

                if target_path == self.selected_prim_path:
                    gf_world_mat = xf.ComputeLocalToWorldTransform(tc)
                    pivot_world = self._compute_prim_pivot_world_position(prim, gf_world_mat)
                    self.gizmo.world_position = pivot_world if pivot_world is not None else Gf.Vec3d(float(world_mat[3, 0]), float(world_mat[3, 1]), float(world_mat[3, 2]))
                    self.gizmo.set_transform(world_mat, pivot_world_pos=pivot_world)

        # Update all descendant geometry batches with their own true world matrices
        prefix = target_path.rstrip("/") + "/"
        for b in self.renderer.batches:
            if b.prim_path.startswith(prefix):
                b_prim = self.stage.GetPrimAtPath(Sdf.Path(b.prim_path))
                if b_prim.IsValid():
                    b_xf = UsdGeom.Xformable(b_prim)
                    if b_xf:
                        b_mat = np.array(b_xf.ComputeLocalToWorldTransform(tc), dtype=np.float32)
                        self.renderer.set_prim_transform_matrix_exact(b.prim_path, b_mat)

        for lb in self.renderer.light_batches:
            if lb.prim_path.startswith(prefix):
                lb_prim = self.stage.GetPrimAtPath(Sdf.Path(lb.prim_path))
                if lb_prim.IsValid():
                    lb_xf = UsdGeom.Xformable(lb_prim)
                    if lb_xf:
                        lb_mat = np.array(lb_xf.ComputeLocalToWorldTransform(tc), dtype=np.float32)
                        self.renderer.set_prim_transform_matrix_exact(lb.prim_path, lb_mat)

        for sl in self.renderer.scene_lights:
            if sl.prim_path.startswith(prefix):
                sl_prim = self.stage.GetPrimAtPath(Sdf.Path(sl.prim_path))
                if sl_prim.IsValid():
                    sl_xf = UsdGeom.Xformable(sl_prim)
                    if sl_xf:
                        sl_mat = np.array(sl_xf.ComputeLocalToWorldTransform(tc), dtype=np.float32)
                        sl.position = (float(sl_mat[3, 0]), float(sl_mat[3, 1]), float(sl_mat[3, 2]))

    def _apply_interactive_matrix(self, target_prim_path: str, mat: Gf.Matrix4d, op_suffix: Optional[str] = None):
        target = target_prim_path or self.selected_prim_path
        if not self.stage or not target:
            return
        prim = self.stage.GetPrimAtPath(Sdf.Path(target))
        if not prim.IsValid():
            return
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            return

        chosen_op = None
        if op_suffix:
            target_op_name = f"xformOp:transform:{op_suffix}"
            for op in xformable.GetOrderedXformOps():
                if op.GetOpName() == target_op_name:
                    chosen_op = op
                    break
            if not chosen_op:
                existing_ops = list(xformable.GetOrderedXformOps())
                chosen_op = xformable.AddTransformOp(opSuffix=op_suffix)
                if existing_ops:
                    xformable.SetXformOpOrder([chosen_op] + existing_ops)
        else:
            ordered_ops = xformable.GetOrderedXformOps()
            transform_ops = [op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeTransform]
            if transform_ops:
                chosen_op = transform_ops[-1]
            else:
                chosen_op = xformable.AddTransformOp()

        if chosen_op:
            tc = Usd.TimeCode(self.current_time)
            chosen_op.Set(mat, tc)
            chosen_op.Set(mat, Usd.TimeCode.Default())

        self._propagate_world_transforms_to_renderer(target)
        if len(getattr(self.renderer, "_mega_excluded", ())) > 16:
            self._mega_rebake_timer.start(250)
        world_mat = xformable.ComputeLocalToWorldTransform(tc)
        if self.camera.active_camera_path and self.camera.active_camera_path == target:
            self.camera.sync_from_usd_camera(prim, self.current_time)
        if prim.IsA(UsdGeom.Camera) and hasattr(self.renderer, "update_camera_batch"):
            self.renderer.update_camera_batch(target, mat=np.array(world_mat, dtype=np.float32))
        pivot_world = self._compute_prim_pivot_world_position(prim, world_mat)
        self.gizmo.world_position = pivot_world if pivot_world is not None else world_mat.ExtractTranslation()
        self.gizmo.set_transform(np.array(world_mat, dtype=np.float32), pivot_world_pos=pivot_world)

    def _apply_interactive_transform(self, pos: Gf.Vec3d, rot: Gf.Vec3d, scale: Gf.Vec3d, target_prim_path: Optional[str] = None):
        target = target_prim_path or self.selected_prim_path
        if not self.stage or not target:
            return
        prim = self.stage.GetPrimAtPath(Sdf.Path(target))
        if not prim.IsValid():
            return
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            return

        has_tr = False
        has_rot = False
        has_sc = False

        # Identify if an active node is authoring a specific op suffix (e.g. TransformNode -> xformOp:transform:transform1)
        active_node = None
        target_op_suffix = None
        try:
            win = self.window()
            if hasattr(win, "_find_node_for_prim_path"):
                active_node = win._find_node_for_prim_path(target)
                if active_node and hasattr(active_node, "get_gizmo_pivot_and_op"):
                    _piv, target_op_suffix = active_node.get_gizmo_pivot_and_op()
        except Exception:
            pass

        ordered_ops = xformable.GetOrderedXformOps()
        # Find target op: either matching the active node suffix, or the last transform op, or first available
        chosen_transform_op = None
        if target_op_suffix:
            for op in ordered_ops:
                if op.GetOpName() == f"xformOp:{target_op_suffix}":
                    chosen_transform_op = op
                    break

        if not chosen_transform_op:
            transform_ops = [op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeTransform]
            if transform_ops:
                chosen_transform_op = transform_ops[-1]

        tc = Usd.TimeCode(self.current_time)
        if chosen_transform_op:
            mat = None
            if active_node is not None and hasattr(active_node, "build_interactive_matrix"):
                mat = active_node.build_interactive_matrix({"translate": pos, "rotate": rot, "scale": scale})
            if mat is None:
                mat = build_houdini_transform_matrix(translate=pos, rotate=rot, scale=scale)
            chosen_transform_op.Set(mat, tc)
            chosen_transform_op.Set(mat, Usd.TimeCode.Default())
            has_tr = True
            has_rot = True
            has_sc = True
        else:
            for op in ordered_ops:
                t = op.GetOpType()
                if t == UsdGeom.XformOp.TypeTranslate:
                    op.Set(pos, tc)
                    op.Set(pos, Usd.TimeCode.Default())
                    has_tr = True
                elif t == UsdGeom.XformOp.TypeRotateXYZ:
                    r_val = Gf.Vec3f(float(rot[0]), float(rot[1]), float(rot[2]))
                    op.Set(r_val, tc)
                    op.Set(r_val, Usd.TimeCode.Default())
                    has_rot = True
                elif t == UsdGeom.XformOp.TypeRotateY:
                    op.Set(float(rot[1]), tc)
                    op.Set(float(rot[1]), Usd.TimeCode.Default())
                    has_rot = True
                elif t == UsdGeom.XformOp.TypeRotateX:
                    op.Set(float(rot[0]), tc)
                    op.Set(float(rot[0]), Usd.TimeCode.Default())
                    has_rot = True
                elif t == UsdGeom.XformOp.TypeRotateZ:
                    op.Set(float(rot[2]), tc)
                    op.Set(float(rot[2]), Usd.TimeCode.Default())
                    has_rot = True
                elif t == UsdGeom.XformOp.TypeScale:
                    s_val = Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2]))
                    op.Set(s_val, tc)
                    op.Set(s_val, Usd.TimeCode.Default())
                    has_sc = True

        if not has_tr and not has_rot and not has_sc:
            mat = build_houdini_transform_matrix(
                translate=pos,
                rotate=rot,
                scale=scale,
            )
            new_op = xformable.AddTransformOp()
            new_op.Set(mat, tc)
            new_op.Set(mat, Usd.TimeCode.Default())
            has_tr = True
            has_rot = True
            has_sc = True

        if target == self.selected_prim_path:
            self._gizmo_current_pos = pos
            self._gizmo_current_rot = rot
            self._gizmo_current_scale = scale

        self._finalize_interactive_prim_xform(target, prim, tc, rot_hint=rot)

    def _apply_interactive_matrix(self, prim_path: str, mat: Gf.Matrix4d, op_suffix: Optional[str] = None):
        """Interactive 60 FPS fallback for nodes driving a full matrix op (Transform, Camera)."""
        if not self.stage or not prim_path or mat is None:
            return
        prim = self.stage.GetPrimAtPath(Sdf.Path(prim_path))
        if not prim.IsValid():
            return
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            return

        ordered_ops = xformable.GetOrderedXformOps()
        chosen_transform_op = None
        if op_suffix:
            candidate_names = {f"xformOp:{op_suffix}", f"xformOp:transform:{op_suffix}"}
            for op in ordered_ops:
                if op.GetOpName() in candidate_names:
                    chosen_transform_op = op
                    break
        if not chosen_transform_op:
            transform_ops = [op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeTransform]
            if transform_ops:
                chosen_transform_op = transform_ops[-1]

        tc = Usd.TimeCode(self.current_time)
        if chosen_transform_op:
            chosen_transform_op.Set(mat, tc)
            chosen_transform_op.Set(mat, Usd.TimeCode.Default())
        else:
            xformable.ClearXformOpOrder()
            op = xformable.AddTransformOp()
            op.Set(mat, tc)
            op.Set(mat, Usd.TimeCode.Default())

        self._finalize_interactive_prim_xform(prim_path, prim, tc)

    def _finalize_interactive_prim_xform(
        self,
        target: str,
        prim: Usd.Prim,
        tc: Usd.TimeCode,
        rot_hint: Optional[Gf.Vec3d] = None,
    ):
        xformable = UsdGeom.Xformable(prim)
        self._propagate_world_transforms_to_renderer(target)
        if len(getattr(self.renderer, "_mega_excluded", ())) > 16:
            self._mega_rebake_timer.start(250)
        world_mat = xformable.ComputeLocalToWorldTransform(tc)
        if self.camera.active_camera_path and self.camera.active_camera_path == target:
            self.camera.sync_from_usd_camera(prim, self.current_time)
        if prim.IsA(UsdGeom.Camera) and hasattr(self.renderer, "update_camera_batch"):
            self.renderer.update_camera_batch(target, mat=np.array(world_mat, dtype=np.float32))
        pivot_world = self._compute_prim_pivot_world_position(prim, world_mat)
        self.gizmo.world_position = pivot_world if pivot_world is not None else world_mat.ExtractTranslation()
        self.gizmo.set_transform(np.array(world_mat, dtype=np.float32), pivot_world_pos=pivot_world)

        if prim.IsA(UsdLux.DomeLight):
            if rot_hint is not None:
                self.renderer.set_dome_rotation_euler((float(rot_hint[0]), float(rot_hint[1]), float(rot_hint[2])))
            else:
                self.renderer.set_dome_rotation_matrix_from_world(np.array(world_mat, dtype=np.float32))

        affects_mesh = any(
            (getattr(b, "prim_path", "") == target or getattr(b, "prim_path", "").startswith(target + "/"))
            for b in getattr(self.renderer, "batches", ())
        )
        is_light_or_cam = (
            prim.IsA(UsdLux.DomeLight)
            or prim.IsA(UsdGeom.Camera)
            or (hasattr(UsdLux, "LightAPI") and prim.HasAPI(UsdLux.LightAPI))
            or ("Light" in prim.GetTypeName())
            or (not affects_mesh)
            or any(getattr(sl, "prim_path", None) == target for sl in getattr(self.renderer, "scene_lights", ()))
        )
        if hasattr(self, "notify_pathtracer_interactive"):
            self.notify_pathtracer_interactive(
                geometry_changed=not is_light_or_cam,
                transform_target_path=target if not is_light_or_cam else None,
                transform_world_mat=np.array(world_mat, dtype=np.float32) if not is_light_or_cam else None,
            )

    def _select_prims_in_box(
        self,
        box_rect: QRect,
        modifiers: Qt.KeyboardModifiers = Qt.NoModifier,
        commit: bool = True,
    ):
        """Selects all prims whose visible geometry or drawn wire curves intersect the marquee box."""
        if not self.stage:
            return

        w_log = max(self.width(), 1)
        h_log = max(self.height(), 1)
        aspect = float(w_log) / float(h_log)
        view_mat = self.camera.get_view_matrix()
        proj_mat = self.camera.get_projection_matrix(aspect)
        draw_mode = self.draw_mode_combo.currentText() if hasattr(self, "draw_mode_combo") else "Smooth Shaded"

        matched_paths = set()
        if self.context() and self.context().isValid():
            self.makeCurrent()
            dpr = self.devicePixelRatioF()
            pw = max(1, int(w_log * dpr))
            ph = max(1, int(h_log * dpr))
            hits = self.renderer.pick_prims_in_rect(
                int(box_rect.left() * dpr),
                int(box_rect.top() * dpr),
                int(box_rect.right() * dpr),
                int(box_rect.bottom() * dpr),
                view_mat,
                proj_mat,
                pw,
                ph,
                draw_mode=draw_mode,
                default_fbo=self.defaultFramebufferObject(),
            )
            matched_paths.update(hits)
        else:
            # Headless fallback: test visible mesh vertices (when shaded) or wire vertices (lights / visible bboxes)
            vp_mat = view_mat * proj_mat
            box_rect_f = QRectF(box_rect)

            def _pts_hit_box(pts_world: np.ndarray) -> bool:
                if pts_world is None or len(pts_world) == 0:
                    return False
                stride = max(1, len(pts_world) // 256)
                for p in pts_world[::stride]:
                    clip = Gf.Vec4d(float(p[0]), float(p[1]), float(p[2]), 1.0) * vp_mat
                    if not self.camera.is_orthographic and clip[3] <= 0:
                        continue
                    inv_w = 1.0 / (clip[3] if abs(clip[3]) > 1e-6 else 1.0)
                    sx = ((clip[0] * inv_w) * 0.5 + 0.5) * float(w_log)
                    sy = (1.0 - ((clip[1] * inv_w) * 0.5 + 0.5)) * float(h_log)
                    if box_rect_f.contains(QPointF(sx, sy)):
                        return True
                return False

            bboxes_vis = bool(getattr(self.renderer, "show_bboxes", False) or draw_mode == "Bounding Box")
            if getattr(self.renderer, "show_meshes", True):
                for batch in self.renderer.batches:
                    if batch.purpose not in self.renderer.active_purposes or self.renderer._is_batch_locally_muted(batch):
                        continue
                    if draw_mode != "Bounding Box" and len(batch.vertices) > 0:
                        pts_h = np.hstack([batch.vertices, np.ones((len(batch.vertices), 1), dtype=np.float32)])
                        pts_w = (pts_h @ batch.transform_matrix.astype(np.float32))[:, :3]
                        if _pts_hit_box(pts_w):
                            matched_paths.add(batch.prim_path)
                            continue
                    if bboxes_vis and hasattr(batch, "world_bbox_min") and batch.world_bbox_min is not None:
                        mn, mx = batch.world_bbox_min, batch.world_bbox_max
                        bpts = np.array([
                            [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]],
                            [mn[0], mx[1], mn[2]], [mx[0], mx[1], mn[2]],
                            [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]],
                            [mn[0], mx[1], mx[2]], [mx[0], mx[1], mx[2]],
                        ], dtype=np.float32)
                        if _pts_hit_box(bpts):
                            matched_paths.add(batch.prim_path)

            if getattr(self.renderer, "show_lights", True):
                for lb in self.renderer.light_batches:
                    if self.renderer._is_prim_locally_muted(lb.prim_path):
                        continue
                    if lb.wire_lines is not None and len(lb.wire_lines) > 0:
                        pts_h = np.hstack([lb.wire_lines, np.ones((len(lb.wire_lines), 1), dtype=np.float32)])
                        pts_w = (pts_h @ lb.transform_matrix.astype(np.float32))[:, :3]
                        if _pts_hit_box(pts_w):
                            matched_paths.add(lb.prim_path)

        # 3. Resolve selection by kind
        resolved = set()
        for p_str in matched_paths:
            prim = self.stage.GetPrimAtPath(Sdf.Path(p_str))
            if prim.IsValid() and (prim.IsA(UsdLux.LightAPI) or "Light" in prim.GetTypeName()):
                resolved.add(p_str)
            else:
                res = resolve_selection_by_kind(self.stage, Sdf.Path(p_str), self.selection_kind_mode)
                resolved.add(res.pathString)

        # 4. Handle modifiers relative to initial selection at start of drag
        base_selection = getattr(self, "_box_initial_selection", set())
        is_shift = bool(modifiers & Qt.ShiftModifier)
        is_ctrl = bool(modifiers & Qt.ControlModifier)
        if is_shift:
            new_selection = base_selection.union(resolved)
        elif is_ctrl:
            new_selection = base_selection.difference(resolved)
        else:
            new_selection = resolved

        paths_list = list(new_selection)
        self.set_selected_prims(paths_list)
        if commit:
            self.prims_selected.emit(paths_list)
            primary = paths_list[-1] if paths_list else ""
            self.prim_selected.emit(primary)

    def _pick_primitive(self, click_pos: QPoint, modifiers=Qt.NoModifier):
        if not self.stage:
            return
        ray_orig, ray_dir = self._get_pick_ray(click_pos)
        ray = Gf.Ray(ray_orig, ray_dir)
        hit_path_str = None
        if self.context() and self.context().isValid():
            self.makeCurrent()
            dpr = self.devicePixelRatioF()
            w = max(1, int(self.width() * dpr))
            h = max(1, int(self.height() * dpr))
            px = int(click_pos.x() * dpr)
            py = int(click_pos.y() * dpr)
            aspect = float(w) / float(h)
            view_mat = self.camera.get_view_matrix()
            proj_mat = self.camera.get_projection_matrix(aspect)
            hit_path_str = self.renderer.pick_prim_at_pixel(
                px, py, view_mat, proj_mat, w, h,
                ray=ray,
                draw_mode=self.draw_mode_combo.currentText(),
                default_fbo=self.defaultFramebufferObject(),
            )
        else:
            hit_path_str = self.renderer.pick_prim(ray)
        is_multi = bool(modifiers & (Qt.ShiftModifier | Qt.ControlModifier))

        if hit_path_str:
            prim = self.stage.GetPrimAtPath(Sdf.Path(hit_path_str))
            if prim.IsValid() and (prim.IsA(UsdLux.LightAPI) or "Light" in prim.GetTypeName()):
                path_str = hit_path_str
            else:
                resolved_path = resolve_selection_by_kind(self.stage, Sdf.Path(hit_path_str), self.selection_kind_mode)
                path_str = resolved_path.pathString

            if is_multi:
                new_set = set(self.selected_prim_paths)
                if path_str in new_set:
                    new_set.remove(path_str)
                else:
                    new_set.add(path_str)
                paths_list = list(new_set)
                self.set_selected_prims(paths_list)
                self.prims_selected.emit(paths_list)
                primary = path_str if path_str in new_set else (paths_list[-1] if paths_list else "")
                self.prim_selected.emit(primary)
            else:
                self.set_selected_prim(path_str)
                self.prims_selected.emit([path_str])
                self.prim_selected.emit(path_str)
            return

        if not is_multi:
            self.set_selected_prim(None)
            self.prims_selected.emit([])
            self.prim_selected.emit("")
