"""
ROP USD output / export node for USD Composer.
Flattens or exports the incoming USD stage to disk.
"""

import logging
import os
from typing import Optional, Tuple, List, Dict, Any
from pxr import Usd, Sdf
from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, NodeAction, register_node


@register_node
class RopUsdNode(BaseNode):
    node_type = "rop_usd"
    nice_name = "USD ROP"
    category = "Export"
    description = "Exports or flattens the composed USD stage to a file on disk."

    def get_actions(self) -> List[NodeAction]:
        return [
            NodeAction(
                name="export_to_disk",
                label="Render / Export to Disk (ROP USD)",
                style="background-color: #d90429; color: white; font-weight: bold; padding: 8px;",
            )
        ]

    def execute_action(self, action_name: str, context: Dict[str, Any]) -> Tuple[bool, str]:
        if action_name == "export_to_disk":
            return self.export_to_disk(context.get("stage"))
        return super().execute_action(action_name, context)

    def _init_parameters(self):
        self.add_parameter(
            Parameter(
                name="output_file",
                label="Output File",
                param_type=ParamType.FILE_SAVE,
                default="./output_scene.usda",
                help_text="Target file path (.usd, .usda, .usdc).",
            )
        )
        self.add_parameter(
            Parameter(
                name="mode",
                label="Export Mode",
                param_type=ParamType.CHOICE,
                default="Flattened Stage",
                options=["Flattened Stage", "Root Layer Only"],
            )
        )

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        # ROP node acts as a passthrough in the cooking graph
        return in_stage, in_layer

    def export_to_disk(self, in_stage: Usd.Stage) -> Tuple[bool, str]:
        """Performs atomic export to file, rejecting anonymous-sublayer Root Layer exports."""
        if not in_stage:
            return False, "No valid incoming stage to export."

        out_path = self.get_param_value("output_file", "./output_scene.usda")
        if not out_path:
            return False, "No output path specified."

        abs_path = os.path.abspath(out_path)
        mode = self.get_param_value("mode", "Flattened Stage")
        if mode != "Flattened Stage":
            root_layer = in_stage.GetRootLayer()
            anon_subs = [sp for sp in (root_layer.subLayerPaths or ()) if str(sp).startswith("anon:") or str(sp).startswith("@anon:")]
            if anon_subs:
                return (
                    False,
                    f"Root Layer Only export cannot preserve anonymous in-memory sublayers ({anon_subs[0]}); "
                    "switch Export Mode to 'Flattened Stage' or configure explicit sublayer save paths.",
                )

        from usd_composer.core.busy_progress import busy_scope

        stem, ext = os.path.splitext(abs_path)
        tmp_path = f"{stem}.__uc_tmp_{os.getpid()}{ext or '.usda'}"
        try:
            with busy_scope(f"Exporting USD: {os.path.basename(abs_path)}"):
                parent_dir = os.path.dirname(abs_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                BaseNode.ensure_default_prim(in_stage)
                if mode == "Flattened Stage":
                    in_stage.Export(tmp_path)
                else:
                    in_stage.GetRootLayer().Export(tmp_path)
                os.replace(tmp_path, abs_path)
                return True, f"Successfully exported to {abs_path}"
        except Exception as e:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError as rm_exc:
                logging.getLogger(__name__).debug("Failed removing temp USD file %s: %s", tmp_path, rm_exc)
            return False, f"Export error: {e}"
