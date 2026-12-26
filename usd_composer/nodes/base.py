"""
BaseNode abstract definition and NodeRegistry for USD Composer.
"""

from __future__ import annotations
import logging
import uuid
from typing import Dict, List, Optional, Tuple, Type, Any
from pxr import Usd, Sdf
from usd_composer.core.parameters import Parameter


class SocketDef:
    def __init__(self, name: str, socket_type: str = "stage", multi_input: bool = False, label: str = ""):
        self.name = name
        self.socket_type = socket_type
        self.multi_input = multi_input
        self.label = label or name.title()


class NodeAction:
    """Declarative action button exposed in ParameterPanel for a node."""
    def __init__(self, name: str, label: str, style: str = ""):
        self.name = name
        self.label = label
        self.style = style


class BaseNode:
    """Base class for all USD Composer nodes."""

    node_type: str = "base"
    nice_name: str = "Base Node"
    category: str = "General"
    description: str = "Base node"
    icon_name: Optional[str] = None
    supports_transform_gizmo: bool = False

    def __init__(self, name: Optional[str] = None, node_id: Optional[str] = None):
        self.id: str = node_id or str(uuid.uuid4())
        self.name: str = name or self.node_type
        self.inputs: List[SocketDef] = []
        self.outputs: List[SocketDef] = []
        self.parameters: Dict[str, Parameter] = {}
        
        self.pos_x: float = 0.0
        self.pos_y: float = 0.0
        
        # Flags (Houdini Solaris style)
        self.display_flag: bool = False
        self.bypass_flag: bool = False
        self.is_dirty: bool = True
        self.last_error: Optional[str] = None
        self.graph = None

        self._init_sockets()
        self._init_parameters()

    def _init_sockets(self):
        """Override to define node inputs and outputs."""
        self.inputs.append(SocketDef(name="input", socket_type="stage", multi_input=False))
        self.outputs.append(SocketDef(name="output", socket_type="stage"))

    def _init_parameters(self):
        """Override to define parameters."""
        pass

    def add_parameter(self, param: Parameter) -> Parameter:
        self.parameters[param.name] = param
        param.add_callback(self._on_parameter_changed)
        return param

    def get_parameter(self, name: str) -> Optional[Parameter]:
        return self.parameters.get(name)

    def get_param_value(self, name: str, default: Any = None, evaluate: bool = True) -> Any:
        param = self.parameters.get(name)
        val = param.value if param is not None else default
        if evaluate and isinstance(val, str) and "$" in val:
            from usd_composer.core.expressions import ExpressionEngine
            return ExpressionEngine.resolve(val, self, getattr(self, "graph", None))
        return val

    def get_evaluated_param_value(self, name: str, default: Any = None) -> Any:
        return self.get_param_value(name, default, evaluate=True)

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True):
        param = self.parameters.get(name)
        if param is not None:
            if not mark_dirty:
                param.set_value_silent(value)
            else:
                param.value = value

    def set_parameter(self, name: str, value: Any, mark_dirty: bool = True):
        return self.set_param_value(name, value, mark_dirty=mark_dirty)

    def _on_parameter_changed(self, value: Any):
        self.mark_dirty()

    def mark_dirty(self):
        self.is_dirty = True

    # ------------------------------------------------------------------
    # Declarative Capability Hooks (prevent UI/Core node_type hardcoding)
    # ------------------------------------------------------------------
    def get_actions(self) -> List[NodeAction]:
        """Return declarative action buttons to display in ParameterPanel."""
        return []

    def execute_action(self, action_name: str, context: Dict[str, Any]) -> Tuple[bool, str]:
        """Execute a declarative action triggered from ParameterPanel."""
        return False, f"Unknown action '{action_name}' on node '{self.name}'."

    def get_target_prim_paths(self, evaluate: bool = True) -> List[str]:
        """Return USD prim paths targeted/authored by this node ($LASTPRIM, gizmo sync)."""
        for pname in ("prim_paths", "prim_path", "primitive_path"):
            if pname in self.parameters:
                raw = self.get_param_value(pname, "", evaluate=evaluate) if evaluate else self.parameters[pname].value
                if raw:
                    paths = [p.strip() for p in str(raw).split() if p.strip()]
                    if paths:
                        return paths
        return []

    def get_source_asset_path(self, evaluate: bool = True) -> str:
        """Return external USD file path if this node references/sublayers one ($DEFAULTPRIMITIVE)."""
        for pname in ("file_path", "asset_path", "file", "usd_file"):
            if pname in self.parameters:
                raw = self.get_param_value(pname, "", evaluate=evaluate) if evaluate else self.parameters[pname].value
                if raw:
                    return str(raw).strip()
        return ""

    def is_transform_only_param(self, param_name: str) -> bool:
        """Return True if changing param_name only updates transforms (no full stage rebuild)."""
        return False

    def get_transform_values(self) -> Optional[Tuple[Any, Any, Any]]:
        """Return (translate, rotate, scale) for gizmo/undo synchronization, if applicable."""
        t_key = "position" if "position" in self.parameters else ("translate" if "translate" in self.parameters else None)
        r_key = "rotation" if "rotation" in self.parameters else ("rotate" if "rotate" in self.parameters else None)
        s_key = "scale" if "scale" in self.parameters else None
        if not (t_key or r_key or s_key):
            return None
        pos = self.get_param_value(t_key, (0.0, 0.0, 0.0)) if t_key else (0.0, 0.0, 0.0)
        rot = self.get_param_value(r_key, (0.0, 0.0, 0.0)) if r_key else (0.0, 0.0, 0.0)
        scl = self.get_param_value(s_key, (1.0, 1.0, 1.0)) if s_key else (1.0, 1.0, 1.0)
        return pos, rot, scl

    def apply_transform_values(self, pos: Any, rot: Any, scale: Any, mark_dirty: bool = True) -> None:
        """Write (translate, rotate, scale) back to this node's parameters."""
        p_val = (float(pos[0]), float(pos[1]), float(pos[2]))
        r_val = (float(rot[0]), float(rot[1]), float(rot[2]))
        s_val = (float(scale[0]), float(scale[1]), float(scale[2]))
        if "position" in self.parameters:
            self.set_param_value("position", p_val, mark_dirty=mark_dirty)
        elif "translate" in self.parameters:
            self.set_param_value("translate", p_val, mark_dirty=mark_dirty)
        if "rotation" in self.parameters:
            self.set_param_value("rotation", r_val, mark_dirty=mark_dirty)
        elif "rotate" in self.parameters:
            self.set_param_value("rotate", r_val, mark_dirty=mark_dirty)
        if "scale" in self.parameters:
            self.set_param_value("scale", s_val, mark_dirty=mark_dirty)

    def build_interactive_matrix(self, overrides: Optional[Dict[str, Any]] = None) -> Optional[Any]:
        """Compute local 4x4 transform matrix for interactive gizmo/parameter updates."""
        return None

    def get_gizmo_pivot_and_op(self) -> Tuple[Optional[Tuple[float, float, float]], str]:
        """Return (local_pivot_xyz_or_None, xform_op_suffix) for gizmo interaction."""
        return None, ""

    def sync_coupled_parameters(self, changed_param_name: str, new_value: Any) -> Dict[str, Any]:
        """Return any dependent parameter updates triggered by changing changed_param_name."""
        return {}

    def apply_interactive_viewport_sync(
        self,
        param_name: str,
        value: Any,
        viewports: List[Any],
        param_panels: List[Any],
    ) -> bool:
        """Fast-path in-place viewport update during interactive parameter scrubbing.
        Return True if handled in-place without needing a full graph cook."""
        if param_name not in ("position", "rotation", "scale", "translate", "rotate", "rotation_y"):
            return False
        paths = self.get_target_prim_paths(evaluate=True)
        if not paths:
            return False
        xf = self.get_transform_values()
        if not xf:
            return False
        from pxr import Gf
        p_val, r_val, s_val = xf
        if param_name in ("position", "translate") and isinstance(value, (list, tuple)) and len(value) >= 3:
            p_val = value
        elif param_name == "rotation_y":
            r_val = (r_val[0], float(value), r_val[2])
        elif param_name in ("rotation", "rotate") and isinstance(value, (list, tuple)) and len(value) >= 3:
            r_val = value
        elif param_name == "scale" and isinstance(value, (list, tuple)) and len(value) >= 3:
            s_val = value
        pos = Gf.Vec3d(float(p_val[0]), float(p_val[1]), float(p_val[2]))
        rot = Gf.Vec3d(float(r_val[0]), float(r_val[1]), float(r_val[2]))
        scale = Gf.Vec3d(float(s_val[0]), float(s_val[1]), float(s_val[2]))
        for vp in viewports:
            if vp.stage:
                vp._apply_interactive_transform(pos, rot, scale, target_prim_path=paths[0])
            vp.update()
        return True

    def execute(
        self,
        inputs: Dict[str, Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        """
        Executes the node logic.
        inputs: dict mapping socket_name -> (composed_incoming_stage, upstream_layer)
        Returns: (output_composed_stage, authored_layer)
        """
        primary_input = inputs.get("input", (None, None))
        in_stage, in_layer = primary_input

        # If bypass is enabled, passthrough input directly
        self.last_error = None
        if self.bypass_flag:
            return in_stage, in_layer

        out_stage, out_layer = self.cook(in_stage, in_layer, time_code)
        if out_stage is not None and not out_stage.HasDefaultPrim():
            self.ensure_default_prim(out_stage)
        return out_stage, out_layer

    @staticmethod
    def ensure_default_prim(stage: Optional[Usd.Stage]) -> None:
        """Assigns a deterministic valid defaultPrim if missing without overriding explicit authoring."""
        if stage is None or stage.HasDefaultPrim():
            return
        world = stage.GetPrimAtPath("/World")
        if world and world.IsValid():
            stage.SetDefaultPrim(world)
            return
        children = [p for p in stage.GetPseudoRoot().GetChildren() if p.IsValid()]
        if children:
            stage.SetDefaultPrim(children[0])

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        """
        Subclasses implement this method to author their USD layer and stage.
        """
        return in_stage, in_layer

    @staticmethod
    @staticmethod
    def copy_stage_metadata(src_stage: Optional[Usd.Stage], dst_stage: Optional[Usd.Stage]) -> None:
        """Copies stage-level root metadata (upAxis, metersPerUnit, defaultPrim, timing) without overriding root layers."""
        if src_stage is None or dst_stage is None:
            return
        from pxr import UsdGeom
        src_root = src_stage.GetRootLayer()
        dst_root = dst_stage.GetRootLayer()
        try:
            UsdGeom.SetStageUpAxis(dst_stage, UsdGeom.GetStageUpAxis(src_stage))
        except Exception as _exc:
            logging.getLogger(__name__).warning("copy_stage_metadata upAxis failed: %s", _exc)
        try:
            mpu = UsdGeom.GetStageMetersPerUnit(src_stage)
            if mpu > 0:
                UsdGeom.SetStageMetersPerUnit(dst_stage, mpu)
        except Exception as _exc:
            logging.getLogger(__name__).warning("copy_stage_metadata metersPerUnit failed: %s", _exc)
        try:
            dp_name = src_root.defaultPrim
            if not dp_name:
                dp_prim = src_stage.GetDefaultPrim()
                if dp_prim and dp_prim.IsValid():
                    dp_name = dp_prim.GetName()
            if dp_name and not dst_root.defaultPrim:
                dst_root.defaultPrim = dp_name
        except Exception as _exc:
            logging.getLogger(__name__).debug("copy_stage_metadata defaultPrim failed: %s", _exc)
        try:
            if src_stage.HasAuthoredTimeCodeRange():
                dst_root.startTimeCode = src_stage.GetStartTimeCode()
                dst_root.endTimeCode = src_stage.GetEndTimeCode()
            if src_root.HasTimeCodesPerSecond() or src_stage.GetTimeCodesPerSecond() != 24.0:
                dst_root.timeCodesPerSecond = src_stage.GetTimeCodesPerSecond()
            if src_root.HasFramesPerSecond() or src_stage.GetFramesPerSecond() != 24.0:
                dst_root.framesPerSecond = src_stage.GetFramesPerSecond()
        except Exception as exc:
            logging.getLogger(__name__).warning("copy_stage_metadata timing copy failed: %s", exc)

    @staticmethod
    def copy_stage_session_state(src_stage: Optional[Usd.Stage], dst_stage: Optional[Usd.Stage]) -> None:
        """Preserves Usd.StageLoadRules and muted layer identifiers from src_stage onto dst_stage."""
        if src_stage is None or dst_stage is None:
            return
        try:
            dst_stage.SetLoadRules(src_stage.GetLoadRules())
        except Exception as _exc:
            logging.getLogger(__name__).warning("copy_stage_session_state loadRules failed: %s", _exc)
        try:
            for ml in src_stage.GetMutedLayers():
                dst_stage.MuteLayer(ml)
        except Exception as _exc:
            logging.getLogger(__name__).warning("copy_stage_session_state muteLayer failed: %s", _exc)

    @staticmethod
    def apply_default_stage_metrics(stage: Usd.Stage) -> None:
        """Apply user-preferred upAxis and metersPerUnit onto a newly created root stage."""
        from pxr import UsdGeom
        up_axis = "Y"
        mpu = 1.0
        try:
            from usd_composer.core.preferences import PreferencesManager
            prefs = PreferencesManager.get_instance()
            up_axis = str(prefs.get("usd.default_up_axis", "Y") or "Y").upper()
            mpu = float(prefs.get("usd.default_meters_per_unit", 1.0) or 1.0)
        except Exception as _exc:
            logging.getLogger(__name__).debug("apply_default_stage_metrics prefs skipped: %s", _exc)
        UsdGeom.SetStageUpAxis(
            stage,
            UsdGeom.Tokens.z if up_axis == "Z" else UsdGeom.Tokens.y,
        )
        UsdGeom.SetStageMetersPerUnit(stage, mpu if mpu > 0 else 1.0)

    def create_layer_and_stage(
        self, in_stage: Optional[Usd.Stage], start_new_layer: bool = False
    ) -> Tuple[Usd.Stage, Sdf.Layer]:
        """
        Solaris LOP layer architecture:
        - If in_stage is None: creates the Root layer and the active LOP Layer (e.g. /stage/<name>).
        - If start_new_layer is False (default for modifier nodes like ConfigurePrimitive, Material, etc.):
          continues the incoming active layer by cloning the active layer and root stack (copy-on-write
          for DAG immutability), maintaining exactly 1 active LOP Layer under Root layer!
        - If start_new_layer is True (or for Sublayer / Reference / LayerBreak nodes):
          pushes a new anonymous LOP Layer to the sublayer stack.
        """
        layer_tag = f"/stage/{self.name}"

        if in_stage is None:
            # First node in chain: create Root layer + single active LOP layer
            root_layer = Sdf.Layer.CreateAnonymous("Root_layer")
            active_layer = Sdf.Layer.CreateAnonymous(layer_tag)
            root_layer.subLayerPaths.append(active_layer.identifier)
            out_stage = Usd.Stage.Open(root_layer)
            self.apply_default_stage_metrics(out_stage)
            out_stage.SetEditTarget(Usd.EditTarget(active_layer))
            return out_stage, active_layer

        in_root = in_stage.GetRootLayer()
        # Find the active incoming layer (first sublayer of in_root, or edit target)
        in_active_target = in_stage.GetEditTarget().GetLayer()

        if not start_new_layer and in_active_target is not None and in_active_target != in_root:
            # Continue editing the existing active LOP layer (preserving its original tag/name)
            # while cloning into a fresh anonymous layer for DAG cache immutability.
            root_layer = Sdf.Layer.CreateAnonymous("Root_layer")
            root_layer.TransferContent(in_root)
            root_layer.subLayerPaths.clear()

            inherited_tag = in_active_target.GetDisplayName() or layer_tag
            if not inherited_tag or inherited_tag == "Root_layer":
                inherited_tag = layer_tag
            active_layer = Sdf.Layer.CreateAnonymous(inherited_tag)
            active_layer.TransferContent(in_active_target)

            for sp in in_root.subLayerPaths:
                if sp == in_active_target.identifier:
                    root_layer.subLayerPaths.append(active_layer.identifier)
                else:
                    root_layer.subLayerPaths.append(sp)
            if active_layer.identifier not in root_layer.subLayerPaths:
                root_layer.subLayerPaths.insert(0, active_layer.identifier)

            out_stage = Usd.Stage.Open(root_layer)
            self.copy_stage_session_state(in_stage, out_stage)
            out_stage.SetEditTarget(Usd.EditTarget(active_layer))
            return out_stage, active_layer
        elif not start_new_layer:
            # Incoming stage has no active LOP layer yet (e.g. preceded only by Sublayer nodes):
            # prepend the first active LOP layer for this node.
            root_layer = Sdf.Layer.CreateAnonymous("Root_layer")
            root_layer.TransferContent(in_root)
            active_layer = Sdf.Layer.CreateAnonymous(layer_tag)
            root_layer.subLayerPaths.insert(0, active_layer.identifier)
            out_stage = Usd.Stage.Open(root_layer)
            self.copy_stage_session_state(in_stage, out_stage)
            out_stage.SetEditTarget(Usd.EditTarget(active_layer))
            return out_stage, active_layer
        else:
            # Start a new sublayer in the stack (Layer Break or Explicit Sublayer)
            root_layer = Sdf.Layer.CreateAnonymous("Root_layer")
            root_layer.TransferContent(in_root)
            root_layer.subLayerPaths.clear()

            new_layer = Sdf.Layer.CreateAnonymous(layer_tag)
            # Prepend newest layer at the top of sublayer paths (strongest)
            root_layer.subLayerPaths.append(new_layer.identifier)
            for sp in in_root.subLayerPaths:
                root_layer.subLayerPaths.append(sp)

            out_stage = Usd.Stage.Open(root_layer)
            self.copy_stage_session_state(in_stage, out_stage)
            out_stage.SetEditTarget(Usd.EditTarget(new_layer))
            return out_stage, new_layer

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.node_type,
            "name": self.name,
            "pos": [self.pos_x, self.pos_y],
            "display": self.display_flag,
            "bypass": self.bypass_flag,
            "parameters": {k: p.value for k, p in self.parameters.items()},
        }

    def from_dict(self, data: dict):
        self.id = data.get("id", self.id)
        self.name = data.get("name", self.name)
        pos = data.get("pos", [0, 0])
        self.pos_x, self.pos_y = float(pos[0]), float(pos[1])
        self.display_flag = data.get("display", False)
        self.bypass_flag = data.get("bypass", False)
        params_data = data.get("parameters", {})
        for k, val in params_data.items():
            if k in self.parameters:
                self.parameters[k].set_value_silent(val)
        self.mark_dirty()


class NodeRegistry:
    """Registry holding all available node types."""
    _registry: Dict[str, Type[BaseNode]] = {}

    @classmethod
    def register(cls, node_cls: Type[BaseNode]):
        cls._registry[node_cls.node_type] = node_cls
        return node_cls

    @classmethod
    def get(cls, node_type: str) -> Optional[Type[BaseNode]]:
        return cls._registry.get(node_type)

    @classmethod
    def get_all(cls) -> Dict[str, Type[BaseNode]]:
        return dict(cls._registry)

    @classmethod
    def create(cls, node_type: str, name: Optional[str] = None, node_id: Optional[str] = None) -> Optional[BaseNode]:
        node_cls = cls.get(node_type)
        if node_cls:
            return node_cls(name=name, node_id=node_id)
        return None


def register_node(cls: Type[BaseNode]):
    """Decorator to register a node class."""
    return NodeRegistry.register(cls)


def validate_prim_path(path_str: str) -> Optional[Sdf.Path]:
    """Validate that path_str is a valid, absolute USD prim path.
    
    If path_str is empty, relative (e.g. 'cube1' without a leading '/'),
    root ('/'), or malformed, returns None.
    """
    if not path_str or not isinstance(path_str, str):
        return None
    cleaned = path_str.strip()
    if not cleaned or not cleaned.startswith("/") or cleaned == "/":
        return None
    if not Sdf.Path.IsValidPathString(cleaned):
        return None
    sdf_path = Sdf.Path(cleaned)
    if not sdf_path.IsAbsolutePath() or not sdf_path.IsPrimPath():
        return None
    return sdf_path


def ensure_parent_hierarchy(stage: Usd.Stage, prim_path: Sdf.Path) -> None:
    """Safely ensure that all parent prims exist up to the stage root with default Xform type."""
    if not prim_path.IsAbsolutePath():
        return
    parent = prim_path.GetParentPath()
    while parent and parent.IsAbsolutePath() and parent != Sdf.Path.absoluteRootPath:
        prim = stage.GetPrimAtPath(parent)
        if not prim or not prim.IsValid():
            stage.DefinePrim(parent, "Xform")
        elif not prim.GetTypeName():
            prim.SetTypeName("Xform")
        parent = parent.GetParentPath()

