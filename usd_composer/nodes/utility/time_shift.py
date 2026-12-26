"""
TimeShift LOP Node for USD Composer.
Shifts, scales, or freezes USD TimeSamples using Sdf.LayerOffset or frame baking.
"""

from typing import Optional, Tuple
from pxr import Usd, Sdf

from usd_composer.core.parameters import Parameter, ParamType
from usd_composer.nodes.base import BaseNode, register_node


@register_node
class TimeShiftNode(BaseNode):
    node_type = "time_shift"
    nice_name = "Time Shift"
    category = "Utility"
    description = "Offsets, scales, or freezes animated USD TimeSamples."

    def _init_parameters(self):
        self.add_parameter(Parameter(
            name="mode",
            label="Mode",
            param_type=ParamType.CHOICE,
            default="Offset",
            options=["Offset", "Scale", "Freeze"],
            help_text="Offset shifts animation by frames, Scale stretches time, Freeze locks to a single frame.",
        ))
        self.add_parameter(Parameter(
            name="offset",
            label="Frame Offset",
            param_type=ParamType.FLOAT,
            default=0.0,
            help_text="Number of frames to shift animation forward (+) or backward (-).",
        ))
        self.add_parameter(Parameter(
            name="scale",
            label="Time Scale",
            param_type=ParamType.FLOAT,
            default=1.0,
            min_value=0.001,
            max_value=100.0,
            help_text="Playback speed multiplier when Mode is Scale.",
        ))
        self.add_parameter(Parameter(
            name="frame",
            label="Freeze Frame",
            param_type=ParamType.FLOAT,
            default=1.0,
            help_text="Frame number to sample and freeze when Mode is Freeze.",
        ))

    def cook(
        self,
        in_stage: Optional[Usd.Stage],
        in_layer: Optional[Sdf.Layer],
        time_code: float = 0.0,
    ) -> Tuple[Optional[Usd.Stage], Optional[Sdf.Layer]]:
        if in_stage is None:
            return None, None

        mode = str(self.get_param_value("mode") or "Offset")
        raw_off = self.get_param_value("offset")
        raw_scl = self.get_param_value("scale")
        raw_frm = self.get_param_value("frame")
        offset_val = 0.0 if raw_off is None else float(raw_off)
        scale_val = 1.0 if raw_scl is None else float(raw_scl)
        freeze_frame = 1.0 if raw_frm is None else float(raw_frm)

        if mode == "Freeze":
            flat_layer = in_stage.Flatten()
            frozen_layer = Sdf.Layer.CreateAnonymous(f"/stage/{self.name}_frozen.usda")
            frozen_layer.TransferContent(flat_layer)
            out_stage = Usd.Stage.Open(frozen_layer)
            self.copy_stage_metadata(in_stage, out_stage)
            self.copy_stage_session_state(in_stage, out_stage)
            tc = Usd.TimeCode(freeze_frame)
            for prim in out_stage.TraverseAll():
                if prim.IsInstanceProxy():
                    continue
                for attr in prim.GetAttributes():
                    if attr.GetNumTimeSamples() > 0:
                        val = attr.Get(tc)
                        attr.Clear()
                        if val is not None:
                            attr.Set(val)
            return out_stage, frozen_layer

        # Offset or Scale mode via Sdf.LayerOffset on a new root layer
        new_root = Sdf.Layer.CreateAnonymous(f"/stage/{self.name}_root.usda")
        in_root = in_stage.GetRootLayer()
        new_root.subLayerPaths.append(in_root.identifier)
        eff_offset = 0.0 if mode == "Scale" else offset_val
        eff_scale = scale_val if mode == "Scale" else 1.0
        new_root.subLayerOffsets[0] = Sdf.LayerOffset(offset=eff_offset, scale=eff_scale)

        out_stage = Usd.Stage.Open(new_root)
        self.copy_stage_metadata(in_stage, out_stage)
        self.copy_stage_session_state(in_stage, out_stage)
        return out_stage, new_root
