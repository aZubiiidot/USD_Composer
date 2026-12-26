"""
Python Script (Inline LOP) node for USD Composer.
Allows executing custom Python code to manipulate the stage and layer directly.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
import hashlib
import warnings
from pxr import Usd, Sdf, UsdGeom, UsdShade, Gf, Vt
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, NodeAction, register_node


DEFAULT_SCRIPT = """# Custom USD Python Script
# Available variables:
#   stage: active composed Usd.Stage
#   layer: node's active anonymous Sdf.Layer
#   time_code: current evaluation frame
#   Usd, Sdf, UsdGeom, UsdShade, Gf, Vt

# Example: create an Xform
# xform = UsdGeom.Xform.Define(stage, '/World/my_custom_xform')
"""


@register_node
class PythonScriptNode(BaseNode):
    node_type = "python_script"
    nice_name = "Python Script"
    category = "Scripting"
    description = "Executes custom Python pxr code to manipulate the stage and layer."

    def __init__(self, name: Optional[str] = None, node_id: Optional[str] = None):
        self._trusted: bool = True
        self._loaded_from_dict: bool = False
        self._trusted_hashes: Set[str] = set()
        super().__init__(name=name, node_id=node_id)

    @staticmethod
    def _hash_code(code: Any) -> str:
        return hashlib.sha256(str(code or "").encode("utf-8")).hexdigest()

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="script",
                label="Python Script",
                param_type=ParamType.TEXT,
                default=DEFAULT_SCRIPT,
            )
        )

    def get_actions(self) -> List[NodeAction]:
        return [NodeAction(name="trust_script", label="Trust & Run Script")]

    def set_trusted(self, trusted: bool = True):
        """Marks this script node as trusted (or untrusted) for its current script SHA-256 hash."""
        self._trusted = bool(trusted)
        if self._trusted:
            code = self.get_param_value("script", "", evaluate=False)
            self._trusted_hashes.add(self._hash_code(code))
            self.mark_dirty()
        else:
            self._trusted_hashes.clear()

    def execute_action(self, action_name: str, context: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        if action_name == "trust_script":
            self.set_trusted(True)
            ctx = context or {}
            graph = ctx.get("graph") or getattr(self, "graph", None)
            if graph is None and ctx.get("main_window") is not None:
                graph = getattr(ctx.get("main_window"), "graph", None)
            if graph is not None and hasattr(graph, "_mark_node_and_downstream_dirty"):
                graph._mark_node_and_downstream_dirty(self.id)
            return True, f"Trusted script on '{self.name}'."
        return super().execute_action(action_name, context or {})

    def set_param_value(self, name: str, value: Any, mark_dirty: bool = True):
        if name == "script":
            self._trusted = True
            self._loaded_from_dict = False
            self._trusted_hashes.add(self._hash_code(value))
        super().set_param_value(name, value, mark_dirty=mark_dirty)

    def from_dict(self, data: dict):
        super().from_dict(data)
        # Never honor '_trusted' or any trust state serialized inside external .aZusd JSON.
        self._trusted = False
        self._loaded_from_dict = True
        self._trusted_hashes.clear()

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        stage, layer = self.create_layer_and_stage(in_stage)

        code = self.get_param_value("script", "", evaluate=False)
        code_str = str(code or "")
        if not code_str.strip():
            return stage, layer

        code_hash = self._hash_code(code_str)
        is_trusted = bool(getattr(self, "_trusted", False))
        if getattr(self, "_loaded_from_dict", False) and code_hash not in self._trusted_hashes:
            is_trusted = False

        if not is_trusted:
            self._trusted = False
            warnings.warn(
                f"PythonScriptNode '{self.name}' skipped untrusted script execution after project load.",
                RuntimeWarning,
                stacklevel=2,
            )
            return stage, layer

        exec_globals = {
            "__builtins__": __builtins__,
            "__name__": "__usd_composer_script__",
            "stage": stage,
            "layer": layer,
            "time_code": time_code,
            "Usd": Usd,
            "Sdf": Sdf,
            "UsdGeom": UsdGeom,
            "UsdShade": UsdShade,
            "Gf": Gf,
            "Vt": Vt,
        }

        exec(code_str, exec_globals, exec_globals)
        return stage, layer
