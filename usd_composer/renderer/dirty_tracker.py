"""Incremental USD Stage Dirty Tracking using Usd.Notice.ObjectsChanged."""

from __future__ import annotations

from enum import IntFlag
from typing import Dict, Optional, Tuple
from pxr import Usd, UsdLux, UsdGeom, Sdf, Tf


class DirtyBits(IntFlag):
    NONE = 0
    XFORM = 1 << 0
    POINTS = 1 << 1
    TOPOLOGY = 1 << 2
    LIGHT = 1 << 3
    MATERIAL = 1 << 4
    VISIBILITY = 1 << 5
    CAMERA = 1 << 6
    RESYNC = 1 << 7


_POINT_PROPS = frozenset({
    "points",
    "velocities",
    "normals",
    "primvars:normals",
    "jointTransforms",
    "skel:jointTransforms",
    "blendShapeWeights",
    "skel:blendShapeWeights",
})

_TOPO_PROPS = frozenset({
    "faceVertexCounts",
    "faceVertexIndices",
    "subdivisionScheme",
    "orientation",
    "doubleSided",
    "interpolateBoundary",
    "faceVaryingLinearInterpolation",
    "creaseIndices",
    "creaseLengths",
    "creaseSharpnesses",
    "cornerIndices",
    "cornerSharpnesses",
    "size",
    "radius",
    "height",
    "extent",
})

_LIGHT_PROPS = frozenset({
    "intensity",
    "exposure",
    "color",
    "enableColorTemperature",
    "colorTemperature",
    "normalize",
    "texture:file",
    "texture:format",
    "width",
    "height",
    "radius",
    "length",
    "angle",
    "shaping:cone:angle",
    "shaping:cone:softness",
    "inputs:intensity",
    "inputs:exposure",
    "inputs:color",
    "inputs:enableColorTemperature",
    "inputs:colorTemperature",
    "inputs:normalize",
    "inputs:texture:file",
    "inputs:width",
    "inputs:height",
    "inputs:radius",
    "inputs:length",
    "inputs:angle",
    "inputs:shaping:cone:angle",
    "inputs:shaping:cone:softness",
    "shadow:enable",
    "inputs:shadow:enable",
})

_VIS_PROPS = frozenset({
    "visibility",
    "purpose",
})


class StageDeltaTracker:
    """Listens to Usd.Notice.ObjectsChanged on the active stage and classifies prim deltas."""

    def __init__(self):
        self._stage: Optional[Usd.Stage] = None
        self._listener = None
        self.dirty_bits: DirtyBits = DirtyBits.NONE
        self.dirty_prims: Dict[str, DirtyBits] = {}

    @property
    def attached_stage(self) -> Optional[Usd.Stage]:
        return self._stage

    def attach(self, stage: Optional[Usd.Stage]):
        if stage is self._stage:
            return
        self.detach()
        if stage is None:
            return
        self._stage = stage
        self.dirty_bits = DirtyBits.NONE
        self.dirty_prims.clear()
        self._listener = Tf.Notice.Register(
            Usd.Notice.ObjectsChanged,
            self._on_objects_changed,
            stage,
        )

    def detach(self):
        if self._listener is not None:
            try:
                self._listener.Revoke()
            except Exception:
                pass
            self._listener = None
        self._stage = None
        self.dirty_bits = DirtyBits.NONE
        self.dirty_prims.clear()

    def clear(self):
        self.dirty_bits = DirtyBits.NONE
        self.dirty_prims.clear()

    def has_pending(self) -> bool:
        return self.dirty_bits != DirtyBits.NONE

    def consume(self) -> Tuple[DirtyBits, Dict[str, DirtyBits]]:
        bits = self.dirty_bits
        prims = dict(self.dirty_prims)
        self.dirty_bits = DirtyBits.NONE
        self.dirty_prims.clear()
        return bits, prims

    def _add_dirty(self, prim_path: str, bits: DirtyBits):
        self.dirty_bits |= bits
        self.dirty_prims[prim_path] = self.dirty_prims.get(prim_path, DirtyBits.NONE) | bits

    def _classify_prim_property(self, prim_path: str, prop_name: str) -> DirtyBits:
        if prop_name in _VIS_PROPS or prop_name.startswith("visibility:"):
            return DirtyBits.VISIBILITY

        is_xform = (prop_name == "xformOpOrder" or prop_name.startswith("xformOp:"))
        prim = self._stage.GetPrimAtPath(Sdf.Path(prim_path)) if self._stage else None
        is_light = False
        is_camera = False
        if prim and prim.IsValid():
            is_light = prim.IsA(UsdLux.DomeLight) or prim.HasAPI(UsdLux.LightAPI) or "Light" in prim.GetTypeName()
            is_camera = prim.IsA(UsdGeom.Camera)

        if is_xform:
            if is_light:
                return DirtyBits.LIGHT
            if is_camera:
                return DirtyBits.CAMERA
            return DirtyBits.XFORM

        if is_light:
            return DirtyBits.LIGHT

        if prop_name in _LIGHT_PROPS and prop_name not in _TOPO_PROPS:
            return DirtyBits.LIGHT

        if prop_name in _POINT_PROPS:
            return DirtyBits.POINTS

        if prop_name in _TOPO_PROPS:
            return DirtyBits.TOPOLOGY

        if prop_name.startswith("material:binding") or prop_name.startswith("inputs:") or prop_name.startswith("outputs:"):
            return DirtyBits.MATERIAL

        if is_camera:
            return DirtyBits.CAMERA

        return DirtyBits.RESYNC

    def _on_objects_changed(self, notice: Usd.Notice.ObjectsChanged, sender: Usd.Stage):
        if sender is not self._stage:
            return

        for p in notice.GetResyncedPaths():
            if p.IsPropertyPath():
                bits = self._classify_prim_property(p.GetPrimPath().pathString, p.name)
                self._add_dirty(p.GetPrimPath().pathString, bits)
            else:
                self._add_dirty(p.pathString, DirtyBits.RESYNC)

        for p in notice.GetChangedInfoOnlyPaths():
            if p.IsPropertyPath():
                prim_str = p.GetPrimPath().pathString
                bits = self._classify_prim_property(prim_str, p.name)
                self._add_dirty(prim_str, bits)
            else:
                self._add_dirty(p.pathString, DirtyBits.RESYNC)
