"""
3D Camera controller for Orbit, Pan, Zoom, and Framing in USD Composer.
Features adaptive near/far clipping planes, gimbal-safe pitch clamping,
true Orthographic & Perspective frustums, and USD Camera synchronization.
"""

import math
from typing import Optional, Tuple
from pxr import Gf, Usd, UsdGeom


class CameraController:
    """Manages view and projection matrices with Maya/Houdini-style viewport navigation."""

    def __init__(self):
        self.target = Gf.Vec3d(0.0, 0.0, 0.0)
        self.distance: float = 10.0
        self.yaw: float = 45.0      # Horizontal angle in degrees
        self.pitch: float = 30.0    # Vertical angle in degrees
        self.near_clip: float = 0.05
        self.far_clip: float = 10000.0

        # Physical camera optics
        self.focal_length: float = 50.0
        self.horizontal_aperture: float = 20.955
        self.vertical_aperture: float = 11.787
        self.fov: float = math.degrees(2.0 * math.atan(self.vertical_aperture / (2.0 * self.focal_length)))
        self.focus_distance: float = 5.0
        self._last_synced_cam_xform: Optional[Gf.Matrix4d] = None
        self._last_synced_focus_dist: Optional[float] = None

        # Stored default and user perspective camera state
        self.persp_target = Gf.Vec3d(0.0, 0.0, 0.0)
        self.persp_distance: float = 10.0
        self.persp_yaw: float = 45.0
        self.persp_pitch: float = 30.0
        self.persp_focal_length: float = 50.0
        self.persp_horizontal_aperture: float = 20.955
        self.persp_vertical_aperture: float = 11.787
        self.persp_fov: float = math.degrees(2.0 * math.atan(self.persp_vertical_aperture / (2.0 * self.persp_focal_length)))
        self.persp_near_clip: float = 0.05
        self.persp_far_clip: float = 10000.0

        # Camera view tracking
        self.is_orthographic: bool = False
        self.active_view_name: str = "Perspective"
        self.active_camera_path: Optional[str] = None
        self.lock_to_view: bool = False
        self.resolution: Tuple[int, int] = (1920, 1080)
        self.aspect_ratio: float = 16.0 / 9.0
        self.gate_fit: str = "best"  # "best" | "horizontal" | "vertical"

    def get_eye_position(self) -> Gf.Vec3d:
        rad_yaw = math.radians(self.yaw)
        rad_pitch = math.radians(self.pitch)

        x = self.target[0] + self.distance * math.cos(rad_pitch) * math.sin(rad_yaw)
        y = self.target[1] + self.distance * math.sin(rad_pitch)
        z = self.target[2] + self.distance * math.cos(rad_pitch) * math.cos(rad_yaw)
        return Gf.Vec3d(x, y, z)

    def orbit(self, delta_x: float, delta_y: float):
        """Orbit camera around target point (locked in orthographic views)."""
        if self.is_orthographic:
            return
        sensitivity = 0.4
        self.yaw -= delta_x * sensitivity
        self.pitch += delta_y * sensitivity
        # Clamp pitch to prevent camera flips
        self.pitch = max(-89.5, min(89.5, self.pitch))
        if self.active_camera_path is None and not self.is_orthographic:
            self._record_perspective_transform()

    def get_camera_axes(self) -> Tuple[Gf.Vec3d, Gf.Vec3d, Gf.Vec3d]:
        """Returns (right, up, forward) unit vectors of the camera in world coordinates."""
        rad_yaw = math.radians(self.yaw)
        eye = self.get_eye_position()
        fwd = (self.target - eye).GetNormalized()
        right = Gf.Vec3d(math.cos(rad_yaw), 0.0, -math.sin(rad_yaw)).GetNormalized()
        cam_up = Gf.Cross(right, fwd).GetNormalized()
        return right, cam_up, fwd

    def pan(self, delta_x: float, delta_y: float):
        """Pan target point in camera view plane."""
        sensitivity = 0.002 * self.distance
        cam_right, cam_up, _ = self.get_camera_axes()
        delta = -cam_right * (float(delta_x) * sensitivity) + cam_up * (float(delta_y) * sensitivity)
        self.target += delta
        if self.active_camera_path is None and not self.is_orthographic:
            self._record_perspective_transform()

    def zoom(self, delta: float):
        """
        Dolly / zoom towards target.
        Positive delta zooms IN (distance decreases), negative delta zooms OUT (distance increases).
        """
        if abs(delta) <= 1.0:
            factor = 0.9 if delta > 0 else 1.111
        else:
            factor = math.pow(0.98, delta)
        min_dist = 0.005 if self.is_orthographic else 0.2
        self.distance = max(min_dist, min(100000000.0, self.distance * factor))
        if self.active_camera_path is None and not self.is_orthographic:
            self._record_perspective_transform()

    def zoom_towards_cursor(self, delta_drag: float, cursor_ndc: Optional[Tuple[float, float]] = None, aspect: float = 1.0):
        """
        Smooth dolly zoom towards cursor position.
        delta_drag: positive zooms in (distance decreases or dollies forward), negative zooms out (distance increases).
        cursor_ndc: (nx, ny) in [-1, 1] range from viewport center.
        """
        rate = 0.0035
        factor = 1.0 - float(delta_drag) * rate
        factor = max(0.85, min(1.15, factor))

        old_dist = float(self.distance)
        min_orbit_dist = 0.005 if self.is_orthographic else 0.2
        max_orbit_dist = 100000000.0

        # Dolly forward along view ray when at or below minimum orbit distance in perspective mode:
        # Prevents getting stuck/locked at 0.005 distance when zooming in.
        if delta_drag > 0 and old_dist <= min_orbit_dist and not self.is_orthographic:
            forward_step = float(delta_drag) * rate * max(min_orbit_dist, 0.5)
            cam_right, cam_up, cam_fwd = self.get_camera_axes()
            tan_half_fov = math.tan(math.radians(max(1.0, self.fov) * 0.5))
            if cursor_ndc is not None:
                nx, ny = cursor_ndc
                ray_dir = (cam_fwd + cam_right * (nx * tan_half_fov * aspect) + cam_up * (ny * tan_half_fov)).GetNormalized()
            else:
                ray_dir = cam_fwd
            self.target += ray_dir * forward_step
            self.distance = min_orbit_dist
            if self.active_camera_path is None and not self.is_orthographic:
                self._record_perspective_transform()
            return

        new_dist = max(min_orbit_dist, min(max_orbit_dist, old_dist * factor))
        actual_factor = new_dist / old_dist
        self.distance = new_dist

        if cursor_ndc is not None:
            nx, ny = cursor_ndc
            cam_right, cam_up, _ = self.get_camera_axes()
            tan_half_fov = math.tan(math.radians(max(1.0, self.fov) * 0.5))
            if self.is_orthographic:
                half_h = old_dist * tan_half_fov
                half_w = half_h * aspect
                offset_world = cam_right * (nx * half_w) + cam_up * (ny * half_h)
                self.target += offset_world * (1.0 - actual_factor)
            else:
                # In perspective, only shift target towards cursor when zooming IN.
                # When zooming OUT, the camera simply backs away, keeping target stable so it never flies underground!
                if delta_drag > 0:
                    offset_world = cam_right * (nx * tan_half_fov * aspect * old_dist) + cam_up * (ny * tan_half_fov * old_dist)
                    self.target += offset_world * (1.0 - actual_factor)

        if self.active_camera_path is None and not self.is_orthographic:
            self._record_perspective_transform()

    def _record_perspective_transform(self):
        """Records current active transform coordinates into the perspective state."""
        self.persp_target = Gf.Vec3d(self.target)
        self.persp_distance = float(self.distance)
        self.persp_yaw = float(self.yaw)
        self.persp_pitch = float(self.pitch)

    def save_perspective_state(self):
        """Saves current perspective camera transform and optics."""
        self.persp_target = Gf.Vec3d(self.target)
        self.persp_distance = float(self.distance)
        self.persp_yaw = float(self.yaw)
        self.persp_pitch = float(self.pitch)
        self.persp_fov = float(self.fov)
        self.persp_near_clip = float(self.near_clip)
        self.persp_far_clip = float(self.far_clip)

    def restore_perspective_state(self):
        """Restores previously saved perspective camera position, angle, and optics."""
        self.target = Gf.Vec3d(self.persp_target)
        self.distance = float(self.persp_distance)
        self.yaw = float(self.persp_yaw)
        self.pitch = float(self.persp_pitch)
        self.fov = float(self.persp_fov)
        self.near_clip = float(self.persp_near_clip)
        self.far_clip = float(self.persp_far_clip)
        self.resolution = (1920, 1080)
        self.aspect_ratio = float(self.persp_horizontal_aperture) / float(self.persp_vertical_aperture)
        self.is_orthographic = False
        self.active_view_name = "Perspective"
        self.active_camera_path = None

    def pop_out_to_perspective(self):
        """
        Seamlessly pops out of an authored camera into perspective:
        Maintains current 3D position and viewing direction, but restores standard perspective optics.
        """
        self.active_camera_path = None
        self.active_view_name = "Perspective"
        self.is_orthographic = False
        # Restore perspective optics so authored camera focal length doesn't leak into perspective
        self.fov = float(self.persp_fov)
        self.near_clip = float(self.persp_near_clip)
        self.far_clip = float(self.persp_far_clip)
        self.resolution = (1920, 1080)
        self.aspect_ratio = float(self.persp_horizontal_aperture) / float(self.persp_vertical_aperture)
        # Record this new position into perspective state
        self._record_perspective_transform()

    def focus(self, target: Gf.Vec3d, distance: float = 5.0):
        """Frames the camera on a specific 3D point."""
        self.target = Gf.Vec3d(target)
        self.distance = max(0.5, distance)

    def get_adaptive_clips(self) -> Tuple[float, float]:
        """Calculates adaptive near/far clipping planes based on current camera distance."""
        cam_dist = max(float(self.distance), 10.0)
        far_calc = max(self.far_clip, max(25000.0, cam_dist * 50.0))
        if self.active_camera_path:
            return self.near_clip, far_calc
        near = max(0.005, min(2.0, self.distance * 0.002))
        return near, far_calc

    def get_view_matrix(self) -> Gf.Matrix4d:
        eye = self.get_eye_position()
        rad_yaw = math.radians(self.yaw)
        # Compute orthonormal camera frame to prevent gimbal lock at top/bottom view (pitch ~ 90 deg)
        fwd = (self.target - eye).GetNormalized()
        right = Gf.Vec3d(math.cos(rad_yaw), 0.0, -math.sin(rad_yaw))
        cam_up = Gf.Cross(right, fwd).GetNormalized()
        view_mat = Gf.Matrix4d()
        view_mat.SetLookAt(eye, self.target, cam_up)
        return view_mat

    def build_frustum(self, aspect_ratio: float) -> Gf.Frustum:
        """Builds perspective or orthographic frustum with exact filmgate letterbox/pillarbox matching."""
        near, far = self.get_adaptive_clips()
        frustum = Gf.Frustum()

        if self.is_orthographic:
            if self.active_camera_path:
                gate_ar = max(1e-4, getattr(self, "aspect_ratio", 16.0 / 9.0))
                # OpenUSD horizontalAperture is in mm / tenths of world units
                # Match zoom scale to distance
                ortho_scale = max(0.01, self.distance * 0.1)
                gate_half_w = max(0.01, (self.horizontal_aperture * 0.5 * ortho_scale))
                gate_half_h = max(0.01, (self.vertical_aperture * 0.5 * ortho_scale))

                if aspect_ratio >= gate_ar:
                    # Pillarbox: viewport height matches filmgate height
                    vp_half_h = gate_half_h
                    vp_half_w = vp_half_h * aspect_ratio
                else:
                    # Letterbox: viewport width matches filmgate width
                    vp_half_w = gate_half_w
                    vp_half_h = vp_half_w / max(1e-4, aspect_ratio)
                frustum.SetOrthographic(-vp_half_w, vp_half_w, -vp_half_h, vp_half_h, near, far)
            else:
                ortho_half_h = max(0.01, self.distance * math.tan(math.radians(max(1.0, self.fov) * 0.5)))
                ortho_half_w = ortho_half_h * aspect_ratio
                frustum.SetOrthographic(-ortho_half_w, ortho_half_w, -ortho_half_h, ortho_half_h, near, far)
        else:
            if self.active_camera_path:
                gate_ar = max(1e-4, getattr(self, "aspect_ratio", 16.0 / 9.0))
                fl = max(0.1, float(getattr(self, "focal_length", 50.0)))
                vap = max(0.01, float(getattr(self, "vertical_aperture", 11.787)))
                hap = max(0.01, float(getattr(self, "horizontal_aperture", 20.955)))

                # Filmgate aperture fitting ("best" / "horizontal" / "vertical")
                g_fit = str(getattr(self, "gate_fit", "best") or "best").lower()
                if g_fit == "horizontal":
                    tan_half_fov_v = hap / (2.0 * fl * max(1e-4, aspect_ratio))
                elif g_fit == "vertical":
                    tan_half_fov_v = vap / (2.0 * fl)
                elif aspect_ratio >= gate_ar:
                    # Pillarbox: vertical FOV matches filmgate exactly
                    tan_half_fov_v = vap / (2.0 * fl)
                else:
                    # Letterbox: horizontal FOV matches filmgate, vertical FOV expands to fill taller viewport
                    tan_half_fov_v = hap / (2.0 * fl * aspect_ratio)

                effective_fov_deg = math.degrees(2.0 * math.atan(tan_half_fov_v))
                frustum.SetPerspective(effective_fov_deg, aspect_ratio, near, far)
            else:
                # Free perspective: identical 50mm filmgate fitting
                fl = max(0.1, float(getattr(self, "persp_focal_length", 50.0)))
                hap = max(0.01, float(getattr(self, "persp_horizontal_aperture", 20.955)))
                vap = max(0.01, float(getattr(self, "persp_vertical_aperture", 11.787)))
                gate_ar = hap / vap

                if aspect_ratio >= gate_ar:
                    tan_half_fov_v = vap / (2.0 * fl)
                else:
                    tan_half_fov_v = hap / (2.0 * fl * aspect_ratio)

                effective_fov_deg = math.degrees(2.0 * math.atan(tan_half_fov_v))
                frustum.SetPerspective(effective_fov_deg, aspect_ratio, near, far)

        return frustum

    def get_projection_matrix(self, aspect_ratio: float) -> Gf.Matrix4d:
        frustum = self.build_frustum(aspect_ratio)
        return frustum.ComputeProjectionMatrix()

    def set_view_perspective(self):
        """Standard 3D perspective view, restoring previously saved perspective position."""
        self.restore_perspective_state()

    def set_view_top(self):
        """Top-down orthographic view aligned with world axes."""
        self.yaw = 0.0
        self.pitch = 89.5
        self.is_orthographic = True
        self.active_view_name = "Top"
        self.active_camera_path = None

    def set_view_front(self):
        """Front orthographic view facing towards -Z."""
        self.yaw = 0.0
        self.pitch = 0.0
        self.is_orthographic = True
        self.active_view_name = "Front"
        self.active_camera_path = None

    def set_view_right(self):
        """Right-side orthographic view facing towards -X."""
        self.yaw = 90.0
        self.pitch = 0.0
        self.is_orthographic = True
        self.active_view_name = "Right"
        self.active_camera_path = None

    def sync_from_usd_camera(self, cam_prim: Usd.Prim, time_code: float = 0.0) -> bool:
        """Synchronizes camera controller orientation and optics from a UsdGeom.Camera prim."""
        if not cam_prim or not cam_prim.IsValid():
            return False
        cam = UsdGeom.Camera(cam_prim)
        if not cam:
            return False

        tc = Usd.TimeCode(time_code)
        # Projection type
        proj_val = cam.GetProjectionAttr().Get(tc)
        self.is_orthographic = (proj_val == UsdGeom.Tokens.orthographic)

        # Optics (focal length & apertures)
        fl = cam.GetFocalLengthAttr().Get(tc)
        if fl is not None:
            self.focal_length = float(fl)
        hap = cam.GetHorizontalApertureAttr().Get(tc)
        if hap is not None:
            self.horizontal_aperture = float(hap)
        vap = cam.GetVerticalApertureAttr().Get(tc)
        if vap is not None:
            self.vertical_aperture = float(vap)

        if self.focal_length > 0 and self.vertical_aperture > 0:
            self.fov = max(1.0, min(160.0, 2.0 * math.degrees(math.atan((self.vertical_aperture * 0.5) / self.focal_length))))

        # Resolution & Aspect ratio
        res_attr = cam_prim.GetAttribute("resolution")
        if res_attr and res_attr.HasValue():
            r = res_attr.Get(tc)
            if r:
                self.resolution = (int(r[0]), int(r[1]))
            else:
                self.resolution = (1920, 1080)
        else:
            self.resolution = (1920, 1080)

        if self.vertical_aperture > 1e-4:
            self.aspect_ratio = float(self.horizontal_aperture) / float(self.vertical_aperture)
        else:
            self.aspect_ratio = 16.0 / 9.0

        # Clipping range
        clip_range = cam.GetClippingRangeAttr().Get(tc)
        if clip_range:
            self.near_clip = max(0.001, float(clip_range[0]))
            self.far_clip = max(self.near_clip + 1.0, float(clip_range[1]))

        # World transform
        world_mat = cam.ComputeLocalToWorldTransform(tc)
        eye = world_mat.ExtractTranslation()
        fwd = world_mat.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()

        # Compute pitch & yaw matching get_eye_position math
        fwd_y = max(-1.0, min(1.0, float(fwd[1])))
        pitch_deg = math.degrees(math.asin(-fwd_y))
        yaw_deg = math.degrees(math.atan2(-float(fwd[0]), -float(fwd[2])))

        self.yaw = yaw_deg
        self.pitch = max(-89.5, min(89.5, pitch_deg))
        focus_dist = cam.GetFocusDistanceAttr().Get(tc)
        if focus_dist is not None:
            self.focus_distance = float(focus_dist)

        # Only overwrite user's interactive distance if the USD camera transform or focus distance actually changed
        xform_changed = (self._last_synced_cam_xform is None or not Gf.IsClose(self._last_synced_cam_xform, world_mat, 1e-4))
        focus_changed = (self._last_synced_focus_dist is None or abs((self._last_synced_focus_dist or 0.0) - float(self.focus_distance)) > 1e-3)
        if xform_changed or focus_changed or (self.active_camera_path != cam_prim.GetPath().pathString):
            self._last_synced_cam_xform = Gf.Matrix4d(world_mat)
            self._last_synced_focus_dist = float(self.focus_distance)

            eye_y = abs(float(eye[1]))
            sin_p = abs(float(fwd[1]))
            if (abs(self.focus_distance - 5.0) < 1e-3) and eye_y > 0.5 and sin_p > 0.04:
                geo_ground_dist = eye_y / sin_p
                self.distance = max(0.5, float(geo_ground_dist))
            else:
                self.distance = max(0.5, float(self.focus_distance))

        self.target = eye + fwd * self.distance
        self.active_camera_path = cam_prim.GetPath().pathString
        self.active_view_name = cam_prim.GetName()
        return True

    def compute_camera_trs(self) -> Tuple[Gf.Vec3d, Gf.Vec3d, Gf.Vec3d]:
        """Computes translate, rotate, and scale (TRS) for camera prim in world space."""
        eye = self.get_eye_position()
        fwd = (self.target - eye).GetNormalized()
        rad_yaw = math.radians(self.yaw)
        right = Gf.Vec3d(math.cos(rad_yaw), 0.0, -math.sin(rad_yaw)).GetNormalized()
        up = Gf.Cross(right, fwd).GetNormalized()
        right = Gf.Cross(fwd, up).GetNormalized()

        # In OpenUSD, camera looks down -Z with +Y up
        rot_mat = Gf.Matrix4d()
        rot_mat.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
        rot_mat.SetRow(1, Gf.Vec4d(up[0], up[1], up[2], 0.0))
        rot_mat.SetRow(2, Gf.Vec4d(-fwd[0], -fwd[1], -fwd[2], 0.0))
        rot_mat.SetRow(3, Gf.Vec4d(0.0, 0.0, 0.0, 1.0))

        decomp = rot_mat.ExtractRotation().Decompose(Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis())
        euler_deg = Gf.Vec3d(decomp[2], decomp[1], decomp[0])
        return eye, euler_deg, Gf.Vec3d(1.0, 1.0, 1.0)
